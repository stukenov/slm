#!/usr/bin/env python3
"""
Staged, resumable site crawler for Kazakh-corpus collection.

Each stage is a subcommand. Every stage is RESUMABLE: cancel it (Ctrl-C / kill)
and re-run the exact same command — already-finished work is skipped, so you
only ever pay for what is left. Everything for a site lives under one --out
folder.

Stages
  build-urls    Expand a sitemap index (recursively) into a deduped urls.txt
  fetch-pages   Download every URL's HTML into  <out>/pages/  (path mirror)
  discover      Parse saved HTML -> list of content assets  <out>/asset_urls.txt
  fetch-assets  Download the discovered assets into  <out>/assets/
  stats         Print a progress summary for the folder

Folder layout (per site)
  <out>/
    urls.txt                 master URL list (stage build-urls)
    pages/...                mirrored HTML (stage fetch-pages)
    pages_manifest.jsonl     one line per fetched page {url,status,path,bytes,ts}
    asset_urls.txt           deduped content-asset URLs (stage discover)
    assets/<host>/...        downloaded images + attachments (stage fetch-assets)
    assets_manifest.jsonl    one line per fetched asset
    crawl.log                human log (append)
"""
import argparse
import hashlib
import html
import json
import os
import queue as _queue
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from html.parser import HTMLParser
from urllib.parse import (parse_qsl, unquote, urlencode, urljoin, urlsplit,
                          urlunsplit)
from urllib.robotparser import RobotFileParser

import requests
from requests.adapters import HTTPAdapter

UA = ("Mozilla/5.0 (compatible; TilCorpusBot/1.0; "
      "+Kazakh NLP research corpus collection)")

IMAGE_EXT = {"jpg", "jpeg", "png", "gif", "webp", "bmp", "tif", "tiff"}
FILE_EXT = {
    "pdf", "doc", "docx", "xls", "xlsx", "ppt", "pptx", "odt", "ods", "odp",
    "rtf", "txt", "csv", "zip", "rar", "7z", "tar", "gz", "tgz", "bz2",
    "mp3", "m4a", "wav", "ogg", "flac", "opus", "mp4", "m4v", "mov", "avi",
    "mkv", "webm", "epub", "djvu", "fb2", "mobi",
}
# obvious site-chrome image fragments we never want in a corpus
CHROME_IMG = ("logo", "sprite", "favicon", "/icons/", "icon-", "-icon",
              "placeholder", "/flags/", "spinner", "loader",
              "/plugins/", "/smiley", "user.png", "/widgets/")

# recursive spider: query params that are real navigation (keep), everything
# else (sort/filter/session/tracking) is dropped to avoid faceted-nav explosion
PAGINATION_KEYS = {"page", "p", "pg", "start", "offset", "pagen_1", "pagen_2",
                   "pagen_3", "from", "limitstart"}
# link extensions that are NOT html pages (handled by the asset stage, or junk)
SKIP_LINK_EXT = IMAGE_EXT | FILE_EXT | {
    "css", "js", "mjs", "svg", "ico", "woff", "woff2", "ttf", "eot", "otf",
    "json", "rss", "xml", "map", "wasm",
}

_tls = threading.local()
_log_lock = threading.Lock()
_LOGFH = None


def session():
    s = getattr(_tls, "s", None)
    if s is None:
        s = requests.Session()
        s.headers["User-Agent"] = UA
        ad = HTTPAdapter(pool_connections=4, pool_maxsize=8, max_retries=0)
        s.mount("http://", ad)
        s.mount("https://", ad)
        _tls.s = s
    return s


def log(msg):
    line = time.strftime("%H:%M:%S ") + msg
    with _log_lock:
        print(line, flush=True)
        if _LOGFH:
            _LOGFH.write(line + "\n")
            _LOGFH.flush()


def fetch(url, timeout=30, tries=4, stream=False):
    last = None
    for i in range(tries):
        try:
            r = session().get(url, timeout=timeout, stream=stream,
                              allow_redirects=True)
            if r.status_code in (429, 500, 502, 503, 504):
                last = "HTTP %s" % r.status_code
                time.sleep((2 ** i) + random.random())
                continue
            return r
        except requests.RequestException as e:
            last = repr(e)
            time.sleep((2 ** i) + random.random())
    raise RuntimeError("failed after %d tries: %s (%s)" % (tries, url, last))


# ----------------------------------------------------------------- build-urls
def _locs(xml_text):
    out = []
    for m in re.finditer(r"<loc>(.*?)</loc>", xml_text, re.S):
        v = m.group(1).strip()
        cm = re.match(r"<!\[CDATA\[(.*?)\]\]>\s*$", v, re.S)   # AIOSEO/WP wrap
        if cm:
            v = cm.group(1).strip()
        out.append(html.unescape(v))
    return out


def cmd_build_urls(args):
    seen, out = set(), []
    queue, visited = [args.sitemap], set()
    while queue:
        sm = queue.pop()
        if sm in visited:
            continue
        visited.add(sm)
        try:
            txt = fetch(sm).text
        except Exception as e:
            log("[build-urls] FAIL sitemap %s: %s" % (sm, e))
            continue
        locs = _locs(txt)
        if "<sitemapindex" in txt:
            log("[build-urls] index %s -> %d sub-sitemaps" % (sm, len(locs)))
            queue.extend(locs)
        else:
            n = 0
            for u in locs:
                if u not in seen:
                    seen.add(u)
                    out.append(u)
                    n += 1
            log("[build-urls] urlset %s: +%d (total %d)" % (sm, n, len(out)))
    out.sort()
    path = os.path.join(args.out, "urls.txt")
    with open(path, "w") as f:
        f.write("\n".join(out) + "\n")
    log("[build-urls] WROTE %d urls -> %s" % (len(out), path))


# ---------------------------------------------------------------- fetch-pages
def url_to_relpath(url):
    sp = urlsplit(url)
    path = unquote(sp.path)
    if path in ("", "/"):
        path = "/index"
    if path.endswith("/"):
        path = path + "index"
    base = path.lstrip("/")
    last = base.rsplit("/", 1)[-1]
    if "." not in last:
        base = base + ".html"
    if sp.query:
        h = hashlib.sha1(sp.query.encode()).hexdigest()[:8]
        if "." in base.rsplit("/", 1)[-1]:
            root, _, ext = base.rpartition(".")
            base = "%s__%s.%s" % (root, h, ext)
        else:
            base = "%s__%s" % (base, h)
    # guard against absurdly long segments
    return base


def _load_done(manifest):
    done = set()
    if os.path.exists(manifest):
        with open(manifest) as f:
            for line in f:
                try:
                    o = json.loads(line)
                    if o.get("status") == 200:
                        done.add(o["url"])
                except Exception:
                    pass
    return done


def cmd_fetch_pages(args):
    urls = [u.strip() for u in open(os.path.join(args.out, "urls.txt"))
            if u.strip()]
    pages_dir = os.path.join(args.out, "pages")
    manifest = os.path.join(args.out, "pages_manifest.jsonl")
    done = _load_done(manifest)
    todo = [u for u in urls if u not in done]
    log("[fetch-pages] total=%d done=%d todo=%d workers=%d"
        % (len(urls), len(done), len(todo), args.workers))
    mf = open(manifest, "a")
    mlock = threading.Lock()
    counters = {"ok": 0, "skip": 0, "err": 0, "bytes": 0}

    def work(url):
        rel = url_to_relpath(url)
        dest = os.path.join(pages_dir, rel)
        if os.path.exists(dest) and os.path.getsize(dest) > 0:
            return ("skip", url, dest, 0)
        if args.jitter:
            time.sleep(random.uniform(0, args.jitter))
        try:
            r = fetch(url)
        except Exception as e:
            return ("err", url, str(e), 0)
        if r.status_code != 200:
            return ("err", url, "HTTP %s" % r.status_code, r.status_code)
        data = r.content
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        with open(dest, "wb") as f:
            f.write(data)
        rec = {"url": url, "status": 200, "path": rel,
               "bytes": len(data), "ts": int(time.time())}
        with mlock:
            mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            mf.flush()
        return ("ok", url, dest, len(data))

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(work, u) for u in todo]
        for i, fut in enumerate(as_completed(futs), 1):
            kind, url, info, nb = fut.result()
            if kind == "ok":
                counters["ok"] += 1
                counters["bytes"] += nb
            elif kind == "skip":
                counters["skip"] += 1
            else:
                counters["err"] += 1
                log("[fetch-pages] ERR %s -> %s" % (url, info))
            if i % 1000 == 0:
                dt = time.time() - t0
                rate = i / dt if dt else 0
                eta = (len(todo) - i) / rate / 60 if rate else 0
                log("[fetch-pages] %d/%d ok=%d skip=%d err=%d %.1f/s "
                    "%.1fGB eta=%.0fmin"
                    % (i, len(todo), counters["ok"], counters["skip"],
                       counters["err"], rate, counters["bytes"] / 1e9, eta))
    mf.close()
    log("[fetch-pages] DONE ok=%d skip=%d err=%d %.2fGB"
        % (counters["ok"], counters["skip"], counters["err"],
           counters["bytes"] / 1e9))


# ------------------------------------------------------------------- discover
ATTR_RE = re.compile(
    r'(href|src|data-src|data-original|data-lazy-src|data-srcset|srcset)'
    r'\s*=\s*["\']([^"\']+)["\']', re.I)


def refs_from_html(text):
    """Fast regex extraction of href/src-family attribute values."""
    out = []
    for m in ATTR_RE.finditer(text):
        attr = m.group(1).lower()
        val = m.group(2).strip()
        if not val:
            continue
        if attr in ("srcset", "data-srcset"):     # "url 1x, url2 2x"
            for part in val.split(","):
                u = part.strip().split(" ")[0].strip()
                if u:
                    out.append(u)
        else:
            out.append(val)
    return out


def _ext(u):
    try:
        last = urlsplit(u).path.rsplit("/", 1)[-1].lower()
    except ValueError:
        return ""
    return last.rpartition(".")[2] if "." in last else ""


def classify(asset_url, site_host):
    try:
        sp = urlsplit(asset_url)
    except ValueError:          # e.g. malformed "Invalid IPv6 URL"
        return None
    if sp.scheme not in ("http", "https"):
        return None
    ext = _ext(asset_url)
    if ext in FILE_EXT:
        return "file"          # attachments allowed from any host
    if ext in IMAGE_EXT:
        if sp.netloc != site_host:
            return None         # only same-host images (skip 3rd-party embeds)
        low = asset_url.lower()
        if any(p in low for p in CHROME_IMG):
            return None
        return "image"
    return None


def _pages_manifest(out):
    """fetch-pages writes pages_manifest.jsonl; the recursive spider writes
    crawl_manifest.jsonl. Use whichever exists."""
    p = os.path.join(out, "pages_manifest.jsonl")
    if os.path.exists(p):
        return p
    c = os.path.join(out, "crawl_manifest.jsonl")
    return c if os.path.exists(c) else p


def cmd_discover(args):
    manifest = _pages_manifest(args.out)
    site_host = urlsplit(args.site).netloc or args.site
    pages_dir = os.path.join(args.out, "pages")
    # map url -> path (dedupe, keep last)
    url2path = {}
    with open(manifest) as f:
        for line in f:
            try:
                o = json.loads(line)
                if o.get("status") == 200:
                    url2path[o["url"]] = o["path"]
            except Exception:
                pass
    log("[discover] scanning %d saved pages for host=%s"
        % (len(url2path), site_host))
    assets = {}  # asset_url -> kind
    n = 0
    for url, rel in url2path.items():
        n += 1
        fp = os.path.join(pages_dir, rel)
        try:
            with open(fp, "rb") as fh:
                htmltext = fh.read().decode("utf-8", "ignore")
        except Exception:
            continue
        for ref in refs_from_html(htmltext):
            ref = ref.strip()
            if not ref or ref.startswith(("data:", "javascript:", "mailto:",
                                          "tel:", "#")):
                continue
            try:
                absu = urljoin(url, html.unescape(ref)).split("#")[0]
            except Exception:
                continue
            if absu in assets:
                continue
            try:
                kind = classify(absu, site_host)
            except Exception:
                kind = None
            if kind:
                assets[absu] = kind
        if n % 5000 == 0:
            log("[discover] %d/%d pages, %d assets so far"
                % (n, len(url2path), len(assets)))
    out = os.path.join(args.out, "asset_urls.txt")
    files = sum(1 for k in assets.values() if k == "file")
    imgs = sum(1 for k in assets.values() if k == "image")
    with open(out, "w") as f:
        for u, k in sorted(assets.items()):
            f.write("%s\t%s\n" % (k, u))
    log("[discover] WROTE %d assets (%d files, %d images) -> %s"
        % (len(assets), files, imgs, out))


# ---------------------------------------------------------------- fetch-assets
def asset_relpath(url):
    sp = urlsplit(url)
    path = unquote(sp.path).lstrip("/")
    if not path or path.endswith("/"):
        path = path + "index"
    base = os.path.join(sp.netloc, path)
    if sp.query:
        h = hashlib.sha1(sp.query.encode()).hexdigest()[:8]
        base = base + "__" + h
    return base


def cmd_fetch_assets(args):
    listing = os.path.join(args.out, "asset_urls.txt")
    assets_dir = os.path.join(args.out, "assets")
    manifest = os.path.join(args.out, "assets_manifest.jsonl")
    items = []
    for line in open(listing):
        line = line.rstrip("\n")
        if not line:
            continue
        kind, _, u = line.partition("\t")
        items.append((kind, u))
    done = _load_done(manifest)
    todo = [(k, u) for k, u in items if u not in done]
    log("[fetch-assets] total=%d done=%d todo=%d workers=%d"
        % (len(items), len(done), len(todo), args.workers))
    mf = open(manifest, "a")
    mlock = threading.Lock()
    counters = {"ok": 0, "skip": 0, "err": 0, "bytes": 0}

    def work(kind, url):
        rel = asset_relpath(url)
        dest = os.path.join(assets_dir, rel)
        if os.path.exists(dest) and os.path.getsize(dest) > 0:
            return ("skip", url, 0)
        if args.jitter:
            time.sleep(random.uniform(0, args.jitter))
        try:
            r = fetch(url, stream=True, timeout=60)
        except Exception as e:
            return ("err", url, 0, str(e))
        if r.status_code != 200:
            return ("err", url, r.status_code, "HTTP %s" % r.status_code)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        nb = 0
        try:
            with open(dest, "wb") as f:
                for chunk in r.iter_content(65536):
                    if chunk:
                        f.write(chunk)
                        nb += len(chunk)
        except Exception as e:
            return ("err", url, 0, "stream:%s" % e)
        rec = {"url": url, "status": 200, "kind": kind,
               "path": rel, "bytes": nb, "ts": int(time.time())}
        with mlock:
            mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            mf.flush()
        return ("ok", url, nb, "")

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(work, k, u) for k, u in todo]
        for i, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            kind = res[0]
            if kind == "ok":
                counters["ok"] += 1
                counters["bytes"] += res[2]
            elif kind == "skip":
                counters["skip"] += 1
            else:
                counters["err"] += 1
            if i % 500 == 0:
                dt = time.time() - t0
                rate = i / dt if dt else 0
                log("[fetch-assets] %d/%d ok=%d skip=%d err=%d %.1f/s %.2fGB"
                    % (i, len(todo), counters["ok"], counters["skip"],
                       counters["err"], rate, counters["bytes"] / 1e9))
    mf.close()
    log("[fetch-assets] DONE ok=%d skip=%d err=%d %.2fGB"
        % (counters["ok"], counters["skip"], counters["err"],
           counters["bytes"] / 1e9))


# ------------------------------------------------------------------- crawl (recursive spider)
def cmd_crawl(args):
    out = args.out
    pages_dir = os.path.join(out, "pages")
    manifest = os.path.join(out, "crawl_manifest.jsonl")
    base = args.site.rstrip("/")
    sp0 = urlsplit(base)
    host = sp0.netloc
    hosts = {host}
    hosts.add(host[4:] if host.startswith("www.") else "www." + host)
    cap = args.max_pages

    # robots.txt
    rp = None
    try:
        rtxt = fetch(base + "/robots.txt").text
        rp = RobotFileParser()
        rp.parse(rtxt.splitlines())
        log("[crawl] loaded robots.txt for %s" % host)
    except Exception as e:
        log("[crawl] no robots.txt (%s) -> allowing all" % e)

    def allowed(u):
        if rp is None:
            return True
        try:
            return rp.can_fetch(UA, u)
        except Exception:
            return True

    def norm(u):
        if not u:
            return None
        u = html.unescape(u).split("#")[0].strip()
        try:
            sp = urlsplit(urljoin(base + "/", u))
        except Exception:
            return None
        if sp.scheme not in ("http", "https") or sp.netloc not in hosts:
            return None
        q = ""
        if sp.query:
            kept = [(k, v) for k, v in parse_qsl(sp.query, keep_blank_values=True)
                    if k.lower() in PAGINATION_KEYS]
            q = urlencode(kept)
        return urlunsplit((sp.scheme, sp.netloc, sp.path or "/", q, ""))

    visited = set()
    if os.path.exists(manifest):
        with open(manifest) as f:
            for line in f:
                try:
                    visited.add(json.loads(line)["url"])
                except Exception:
                    pass

    q = _queue.Queue()
    queued = set()
    qlock = threading.Lock()
    vlock = threading.Lock()
    mf = open(manifest, "a")
    mlock = threading.Lock()
    c = {"ok": 0, "err": 0, "skip": 0, "bytes": 0, "qskip": 0}
    t0 = time.time()

    def enqueue(u):
        if u is None:
            return
        if _ext(u) in SKIP_LINK_EXT:
            return
        if not allowed(u):
            return
        if cap and len(queued) >= cap:
            return
        with qlock:
            if u in queued:
                return
            queued.add(u)
        q.put(u)

    for s in (args.seeds.split(",") if args.seeds else [base]):
        n = norm(s)
        if n:
            with qlock:
                queued.add(n)
            q.put(n)

    if visited:                       # resume: rebuild frontier from saved pages
        log("[crawl] resume from %d visited; re-deriving frontier" % len(visited))
        with qlock:
            queued |= visited
        for url in list(visited):
            fp = os.path.join(pages_dir, url_to_relpath(url))
            try:
                h = open(fp, encoding="utf-8", errors="ignore").read()
            except Exception:
                continue
            for ref in refs_from_html(h):
                enqueue(norm(ref if "://" in ref else urljoin(url, ref)))

    def worker():
        while True:
            try:
                url = q.get(timeout=2)
            except _queue.Empty:
                if stop.is_set():
                    return
                continue
            try:
                with vlock:
                    if url in visited:
                        continue
                    visited.add(url)
                if cap and len(visited) > cap:
                    c["qskip"] += 1
                    continue
                rel = url_to_relpath(url)
                dest = os.path.join(pages_dir, rel)
                if os.path.exists(dest) and os.path.getsize(dest) > 0:
                    data = open(dest, "rb").read()
                else:
                    if args.jitter:
                        time.sleep(random.uniform(0, args.jitter))
                    try:
                        r = fetch(url)
                    except Exception as e:
                        with mlock:
                            mf.write(json.dumps({"url": url, "status": 0,
                                     "err": str(e)[:120]}) + "\n")
                            mf.flush()
                        c["err"] += 1
                        continue
                    ct = r.headers.get("Content-Type", "").lower()
                    if r.status_code != 200 or "html" not in ct:
                        with mlock:
                            mf.write(json.dumps({"url": url,
                                     "status": r.status_code,
                                     "ctype": ct[:40]}) + "\n")
                            mf.flush()
                        c["skip" if r.status_code == 200 else "err"] += 1
                        continue
                    data = r.content
                    os.makedirs(os.path.dirname(dest), exist_ok=True)
                    with open(dest, "wb") as fh:
                        fh.write(data)
                    with mlock:
                        mf.write(json.dumps({"url": url, "status": 200,
                                 "path": rel, "bytes": len(data),
                                 "ts": int(time.time())}, ensure_ascii=False) + "\n")
                        mf.flush()
                    c["ok"] += 1
                    c["bytes"] += len(data)
                    if c["ok"] % 500 == 0:
                        dt = time.time() - t0
                        log("[crawl] saved=%d frontier=%d visited=%d err=%d "
                            "%.1f/s %.2fGB"
                            % (c["ok"], q.qsize(), len(visited), c["err"],
                               c["ok"] / dt if dt else 0, c["bytes"] / 1e9))
                try:
                    htmltext = data.decode("utf-8", "ignore")
                except Exception:
                    htmltext = ""
                for ref in refs_from_html(htmltext):
                    enqueue(norm(ref if "://" in ref else urljoin(url, ref)))
            finally:
                q.task_done()

    stop = threading.Event()
    threads = [threading.Thread(target=worker, daemon=True)
               for _ in range(args.workers)]
    log("[crawl] start host=%s hosts=%s cap=%s workers=%d"
        % (host, hosts, cap, args.workers))
    for t in threads:
        t.start()
    q.join()
    stop.set()
    for t in threads:
        t.join(timeout=5)
    mf.close()

    # write urls.txt (successful html pages) for downstream stages
    urls, seen = [], set()
    with open(manifest) as f:
        for line in f:
            try:
                o = json.loads(line)
            except Exception:
                continue
            if o.get("status") == 200 and o.get("path") and o["url"] not in seen:
                seen.add(o["url"])
                urls.append(o["url"])
    urls.sort()
    with open(os.path.join(out, "urls.txt"), "w") as f:
        f.write("\n".join(urls) + "\n")
    log("[crawl] DONE saved=%d err=%d skip=%d urls.txt=%d %.2fGB%s"
        % (c["ok"], c["err"], c["skip"], len(urls), c["bytes"] / 1e9,
           "  [CAP HIT]" if cap and len(visited) >= cap else ""))


# ----------------------------------------------------------------------- stats
def cmd_stats(args):
    def count_lines(p):
        return sum(1 for _ in open(p)) if os.path.exists(p) else 0

    def du(p):
        tot = 0
        for root, _, files in os.walk(p):
            for fn in files:
                try:
                    tot += os.path.getsize(os.path.join(root, fn))
                except OSError:
                    pass
        return tot

    urls = count_lines(os.path.join(args.out, "urls.txt"))
    pages = count_lines(os.path.join(args.out, "pages_manifest.jsonl"))
    assets_listed = count_lines(os.path.join(args.out, "asset_urls.txt"))
    assets_got = count_lines(os.path.join(args.out, "assets_manifest.jsonl"))
    pdir = os.path.join(args.out, "pages")
    adir = os.path.join(args.out, "assets")
    log("[stats] out=%s" % args.out)
    log("  urls.txt          : %d" % urls)
    log("  pages fetched     : %d  (%.2f GB)" % (pages, du(pdir) / 1e9))
    log("  assets discovered : %d" % assets_listed)
    log("  assets fetched    : %d  (%.2f GB)" % (assets_got, du(adir) / 1e9))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="per-site output folder")
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build-urls")
    b.add_argument("--sitemap", required=True)
    b.set_defaults(fn=cmd_build_urls)

    p = sub.add_parser("fetch-pages")
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--jitter", type=float, default=0.05)
    p.set_defaults(fn=cmd_fetch_pages)

    d = sub.add_parser("discover")
    d.add_argument("--site", required=True, help="site base, e.g. https://surak.baribar.kz")
    d.set_defaults(fn=cmd_discover)

    a = sub.add_parser("fetch-assets")
    a.add_argument("--workers", type=int, default=8)
    a.add_argument("--jitter", type=float, default=0.05)
    a.set_defaults(fn=cmd_fetch_assets)

    cr = sub.add_parser("crawl", help="recursive whole-domain spider (no sitemap)")
    cr.add_argument("--site", required=True, help="base url, e.g. https://mektep.kz")
    cr.add_argument("--seeds", default="", help="comma-separated extra seed URLs")
    cr.add_argument("--workers", type=int, default=8)
    cr.add_argument("--jitter", type=float, default=0.1)
    cr.add_argument("--max-pages", type=int, default=300000,
                    help="safety cap on pages (default 300k)")
    cr.set_defaults(fn=cmd_crawl)

    s = sub.add_parser("stats")
    s.set_defaults(fn=cmd_stats)

    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    global _LOGFH
    _LOGFH = open(os.path.join(args.out, "crawl.log"), "a")
    log("=== %s %s ===" % (args.cmd, " ".join(sys.argv[1:])))
    args.fn(args)


if __name__ == "__main__":
    main()
