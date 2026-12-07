#!/usr/bin/env python3
"""Recursive downloader for a public Yandex Disk folder.

Uses only the Python stdlib (urllib) so it runs on a bare server.
Walks the public resource tree via the Yandex public API, mirrors the
folder structure locally, and is resume-safe (skips files whose local
size already matches the remote size).

Usage:
    yadl.py enumerate                 # count files + total bytes, no download
    yadl.py download /dest/dir        # download whole tree into /dest/dir
"""
import sys
import os
import json
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

PUBLIC_URL = "https://disk.yandex.ru/d/s--pBcbU28UG3Q"
API = "https://cloud-api.yandex.net/v1/disk/public/resources"
DL_API = "https://cloud-api.yandex.net/v1/disk/public/resources/download"
PAGE = 200
WORKERS = 12
UA = "Mozilla/5.0 yadl/1.0"


def api_get(url):
    for attempt in range(6):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except Exception as e:  # noqa: BLE001
            wait = 2 * (attempt + 1)
            sys.stderr.write(f"[retry {attempt+1}] {e} -> sleep {wait}s\n")
            time.sleep(wait)
    raise RuntimeError(f"GET failed after retries: {url}")


def list_dir(path):
    """Yield items in one public-disk folder, handling pagination."""
    offset = 0
    while True:
        q = urllib.parse.urlencode(
            {"public_key": PUBLIC_URL, "path": path, "limit": PAGE, "offset": offset}
        )
        data = api_get(f"{API}?{q}")
        emb = data.get("_embedded", {})
        items = emb.get("items", [])
        for it in items:
            yield it
        total = emb.get("total", 0)
        offset += PAGE
        if offset >= total or not items:
            break


def walk():
    """Walk the whole tree, yielding file items (BFS)."""
    stack = ["/"]
    while stack:
        path = stack.pop()
        for it in list_dir(path):
            if it["type"] == "dir":
                stack.append(it["path"])
            else:
                yield it


def direct_href(path):
    q = urllib.parse.urlencode({"public_key": PUBLIC_URL, "path": path})
    return api_get(f"{DL_API}?{q}")["href"]


def local_path(dest, remote_path):
    # remote_path like "/курсы/x/y.pdf" -> dest/курсы/x/y.pdf
    rel = remote_path.lstrip("/")
    return os.path.join(dest, rel)


def download_one(dest, it):
    rpath = it["path"]
    size = it.get("size", 0)
    lp = local_path(dest, rpath)
    if os.path.exists(lp) and os.path.getsize(lp) == size and size > 0:
        return ("skip", rpath, size)
    os.makedirs(os.path.dirname(lp), exist_ok=True)
    href = it.get("file") or direct_href(rpath)
    tmp = lp + ".part"
    for attempt in range(6):
        try:
            req = urllib.request.Request(href, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
            os.replace(tmp, lp)
            return ("ok", rpath, os.path.getsize(lp))
        except Exception as e:  # noqa: BLE001
            wait = 2 * (attempt + 1)
            sys.stderr.write(f"[dl retry {attempt+1}] {rpath}: {e} -> {wait}s\n")
            time.sleep(wait)
            # refresh href in case it expired
            try:
                href = direct_href(rpath)
            except Exception:
                pass
    return ("fail", rpath, size)


def cmd_enumerate():
    n = 0
    total = 0
    for it in walk():
        n += 1
        total += it.get("size", 0)
        if n % 200 == 0:
            sys.stderr.write(f"... {n} files, {total/1e9:.2f} GB so far\n")
    print(json.dumps({"files": n, "bytes": total, "gb": round(total / 1e9, 3)}))


def cmd_download(dest):
    os.makedirs(dest, exist_ok=True)
    files = list(walk())
    grand = sum(f.get("size", 0) for f in files)
    sys.stderr.write(f"[plan] {len(files)} files, {grand/1e9:.2f} GB total\n")
    ok = skip = fail = 0
    done_bytes = 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = {ex.submit(download_one, dest, it): it for it in files}
        for i, fut in enumerate(as_completed(futs), 1):
            status, rpath, size = fut.result()
            if status == "ok":
                ok += 1
                done_bytes += size
            elif status == "skip":
                skip += 1
                done_bytes += size
            else:
                fail += 1
                sys.stderr.write(f"[FAIL] {rpath}\n")
            if i % 50 == 0 or status == "fail":
                el = time.time() - t0
                sys.stderr.write(
                    f"[{i}/{len(files)}] ok={ok} skip={skip} fail={fail} "
                    f"{done_bytes/1e9:.2f}/{grand/1e9:.2f} GB {el:.0f}s\n"
                )
    print(json.dumps({"ok": ok, "skip": skip, "fail": fail, "files": len(files)}))
    if fail:
        sys.exit(2)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: yadl.py enumerate | download /dest")
    if sys.argv[1] == "enumerate":
        cmd_enumerate()
    elif sys.argv[1] == "download":
        cmd_download(sys.argv[2])
    else:
        sys.exit("unknown command")
