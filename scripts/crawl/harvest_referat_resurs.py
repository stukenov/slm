#!/usr/bin/env python3
"""
Harvest the real referat files from referat.resurs.kz.

The site hides downloads behind obfuscated JS:
  page  ->  <span class="locref r{ID}_inform">скачать работу</span>
  JS    ->  GET /ref/download/r{ID}_inform   (needs a browser UA)
  landing page contains:  onclick="window.location='/uploads/referats/inform/{hash}.doc'"
  ->  download that file.

This script reads the already-crawled pages, extracts the token from each,
walks that chain, and saves the .doc/.rar/etc into assets/referat_files/.
Resumable: re-run to pick up new pages / retry failures.

Usage: harvest_referat_resurs.py <site_dir> [workers] [limit]
"""
import json
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import urljoin

import requests

OUT = sys.argv[1]
WORKERS = int(sys.argv[2]) if len(sys.argv) > 2 else 6
LIMIT = int(sys.argv[3]) if len(sys.argv) > 3 else 0

BASE = "http://referat.resurs.kz"
PAGES = os.path.join(OUT, "pages")
FILES_DIR = os.path.join(OUT, "assets", "referat_files")
MANIFEST = os.path.join(OUT, "referat_files_manifest.jsonl")
BUA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
       "(KHTML, like Gecko) Chrome/120.0 Safari/537.36")

# JS: $(".locref").click -> /ref/download/<class minus "locref ">.
# token = the 2nd class word, e.g. "r12572_kzeconom" (suffix varies!).
TOKEN_RE = re.compile(r'class=["\']locref\s+(r\d+_\w+)["\']', re.I)
FILE_RE = re.compile(
    r"window\.location=['\"]([^'\"]+\.(?:docx?|rtf|rar|zip|pdf|txt|ppt|pptx))['\"]",
    re.I)
WARMUP = BASE + "/ref/"   # visiting a /ref/ page seeds the session cookie

_tls = threading.local()


def sess():
    s = getattr(_tls, "s", None)
    if s is None:
        s = requests.Session()
        s.headers["User-Agent"] = BUA
        try:                       # one-time warm-up to seed the download cookie
            s.get(BASE + "/", timeout=30)
            s.get(WARMUP, timeout=30)
        except Exception:
            pass
        _tls.s = s
    return s


def log(m):
    print(time.strftime("%H:%M:%S ") + m, flush=True)


def url_for(rel):
    p = rel.replace(os.sep, "/")
    if p.endswith(".html"):
        p = p[:-5]
    return BASE + "/" + p


def collect():
    """(rel_path, token) for every saved page that has a download token."""
    out = []
    for root, _, files in os.walk(PAGES):
        for fn in files:
            if not fn.endswith(".html"):
                continue
            fp = os.path.join(root, fn)
            try:
                h = open(fp, encoding="utf-8", errors="ignore").read()
            except Exception:
                continue
            m = TOKEN_RE.search(h)
            if m:
                out.append((os.path.relpath(fp, PAGES), m.group(1)))
    return out


def main():
    items = collect()
    log("found %d pages with download tokens" % len(items))
    done = set()
    if os.path.exists(MANIFEST):
        for line in open(MANIFEST):
            try:
                done.add(json.loads(line)["token"])
            except Exception:
                pass
    todo = [it for it in items if it[1] not in done]
    if LIMIT:
        todo = todo[:LIMIT]
    log("todo=%d (done=%d) workers=%d" % (len(todo), len(done), WORKERS))

    mf = open(MANIFEST, "a")
    mlock = threading.Lock()
    c = {"ok": 0, "err": 0, "skip": 0, "bytes": 0}
    errs = {}

    def work(rel, token):
        landing = "%s/ref/download/%s" % (BASE, token)
        referer = url_for(rel)
        # The site only serves the download button if this session "viewed" the
        # referat page first. Visit page -> landing, retry on flaky failures.
        m = None
        last = "?"
        for attempt in range(3):
            time.sleep(random.uniform(0.1, 0.4))
            try:
                sess().get(referer, timeout=30)      # establish view-state
                r = sess().get(landing, headers={"Referer": referer}, timeout=45)
            except Exception as e:
                last = "exc:" + str(e)[:40]
                continue
            last = "http%d" % r.status_code
            if r.status_code == 200:
                m = FILE_RE.search(r.text)
                if m:
                    break
                last = "nofileurl"
        if not m:
            return ("err", token, last)
        fileurl = urljoin(BASE, m.group(1))
        ext = fileurl.rsplit(".", 1)[-1].lower()
        dest = os.path.join(FILES_DIR, "%s.%s" % (token, ext))
        if os.path.exists(dest) and os.path.getsize(dest) > 0:
            return ("skip",)
        try:
            fr = sess().get(fileurl, headers={"Referer": landing}, timeout=90,
                            stream=True)
        except Exception as e:
            return ("err", token, "file:" + str(e)[:50])
        if fr.status_code != 200:
            return ("err", token, "file%d" % fr.status_code)
        os.makedirs(FILES_DIR, exist_ok=True)
        nb = 0
        with open(dest, "wb") as f:
            for ch in fr.iter_content(65536):
                if ch:
                    f.write(ch)
                    nb += len(ch)
        rec = {"token": token, "url": fileurl,
               "path": os.path.relpath(dest, OUT), "bytes": nb,
               "ts": int(time.time())}
        with mlock:
            mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            mf.flush()
        return ("ok", nb)

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = [ex.submit(work, *it) for it in todo]
        for i, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            k = res[0]
            if k == "ok":
                c["ok"] += 1
                c["bytes"] += res[1]
            elif k == "skip":
                c["skip"] += 1
            else:
                c["err"] += 1
                errs[res[2]] = errs.get(res[2], 0) + 1
            if i % 500 == 0:
                dt = time.time() - t0
                log("%d/%d ok=%d skip=%d err=%d %.1f/s %.2fGB"
                    % (i, len(todo), c["ok"], c["skip"], c["err"],
                       i / dt if dt else 0, c["bytes"] / 1e9))
    mf.close()
    log("DONE ok=%d skip=%d err=%d %.2fGB  err-kinds=%s"
        % (c["ok"], c["skip"], c["err"], c["bytes"] / 1e9,
           dict(sorted(errs.items(), key=lambda x: -x[1])[:6])))


if __name__ == "__main__":
    main()
