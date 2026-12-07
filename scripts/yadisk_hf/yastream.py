#!/usr/bin/env python3
"""Stream a public Yandex Disk folder straight into a HF dataset repo.

Disk-frugal pipeline: walk the public tree, download files into a small
staging dir in batches, push each batch to the Hub with upload_folder,
then delete the staged files and continue. Peak disk = one batch.

Resume-safe: on start it reads the repo's existing file list and skips
anything already uploaded; re-running after a crash continues where it
stopped. Per-file download retries; per-batch upload retries.

Run on kaznu (token in ~/.cache/huggingface/token):
    python3 yastream.py 2>&1 | tee -a /root/yastream.log
"""
import os
import sys
import time
import json
import shutil
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

from huggingface_hub import HfApi
from huggingface_hub.utils import HfHubHTTPError

PUBLIC_URL = "https://disk.yandex.ru/d/s--pBcbU28UG3Q"
API = "https://cloud-api.yandex.net/v1/disk/public/resources"
DL_API = "https://cloud-api.yandex.net/v1/disk/public/resources/download"
REPO_ID = "stukenov/yadisk-kk-books600-courses"
REPO_TYPE = "dataset"
STAGE = "/root/yadisk_stage"
PAGE = 200
WORKERS = 12
BATCH_BYTES = 40 * 1024**3   # ~40 GB per commit
BATCH_FILES = 400            # or this many files, whichever first
UA = "Mozilla/5.0 yastream/1.0"

api = HfApi()


def api_get(url):
    for attempt in range(6):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except Exception as e:  # noqa: BLE001
            wait = 2 * (attempt + 1)
            sys.stderr.write(f"[api retry {attempt+1}] {e} -> {wait}s\n")
            time.sleep(wait)
    raise RuntimeError(f"GET failed: {url}")


def list_dir(path):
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


def repo_rel(remote_path):
    return remote_path.lstrip("/")


def download_one(it):
    rpath = it["path"]
    rel = repo_rel(rpath)
    size = it.get("size", 0)
    dest = os.path.join(STAGE, rel)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    href = it.get("file") or direct_href(rpath)
    tmp = dest + ".part"
    for attempt in range(6):
        try:
            req = urllib.request.Request(href, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=180) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
            os.replace(tmp, dest)
            return ("ok", rel, os.path.getsize(dest))
        except Exception as e:  # noqa: BLE001
            wait = 2 * (attempt + 1)
            sys.stderr.write(f"[dl retry {attempt+1}] {rel}: {e} -> {wait}s\n")
            time.sleep(wait)
            try:
                href = direct_href(rpath)
            except Exception:
                pass
    return ("fail", rel, size)


def upload_batch(n):
    for attempt in range(5):
        try:
            api.upload_folder(
                folder_path=STAGE,
                repo_id=REPO_ID,
                repo_type=REPO_TYPE,
                commit_message=f"add batch {n}",
            )
            return True
        except HfHubHTTPError as e:
            wait = 10 * (attempt + 1)
            sys.stderr.write(f"[upload retry {attempt+1}] {e} -> {wait}s\n")
            time.sleep(wait)
        except Exception as e:  # noqa: BLE001
            wait = 10 * (attempt + 1)
            sys.stderr.write(f"[upload retry {attempt+1}] {e} -> {wait}s\n")
            time.sleep(wait)
    return False


XET_CACHE = os.path.expanduser("~/.cache/huggingface/xet")


def clear_stage():
    shutil.rmtree(STAGE, ignore_errors=True)
    os.makedirs(STAGE, exist_ok=True)
    # xet chunk cache grows ~unbounded across a 1 TB upload; wipe between
    # batches so peak disk stays ~= one batch. Safe: only needed mid-commit.
    shutil.rmtree(XET_CACHE, ignore_errors=True)


def main():
    clear_stage()
    print(f"[init] reading existing repo files for {REPO_ID} ...", flush=True)
    try:
        existing = set(api.list_repo_files(REPO_ID, repo_type=REPO_TYPE))
    except Exception as e:  # noqa: BLE001
        print(f"[init] list_repo_files failed ({e}); assume empty", flush=True)
        existing = set()
    print(f"[init] {len(existing)} files already in repo", flush=True)

    batch = []          # list of items to download for this batch
    batch_bytes = 0
    n_batch = 0
    cum_files = 0
    cum_bytes = 0
    fails = []
    t0 = time.time()

    def flush_batch():
        nonlocal batch, batch_bytes, n_batch, cum_files, cum_bytes
        if not batch:
            return
        n_batch += 1
        # download this batch concurrently
        got = 0
        got_bytes = 0
        with ThreadPoolExecutor(max_workers=WORKERS) as ex:
            futs = [ex.submit(download_one, it) for it in batch]
            for fut in as_completed(futs):
                status, rel, size = fut.result()
                if status == "ok":
                    got += 1
                    got_bytes += size
                else:
                    fails.append(rel)
        # upload
        if got:
            ok = upload_batch(n_batch)
            if not ok:
                print(f"[batch {n_batch}] UPLOAD FAILED, staged kept at {STAGE}", flush=True)
                sys.exit(3)
            for it in batch:
                existing.add(repo_rel(it["path"]))
            cum_files += got
            cum_bytes += got_bytes
        clear_stage()
        el = time.time() - t0
        print(
            f"[batch {n_batch}] up={got} files {got_bytes/1e9:.2f}GB | "
            f"cum {cum_files} files {cum_bytes/1e9:.2f}GB | "
            f"fails={len(fails)} | {el/60:.1f}min",
            flush=True,
        )
        batch = []
        batch_bytes = 0

    for it in walk():
        rel = repo_rel(it["path"])
        if rel in existing:
            continue
        batch.append(it)
        batch_bytes += it.get("size", 0)
        if len(batch) >= BATCH_FILES or batch_bytes >= BATCH_BYTES:
            flush_batch()
    flush_batch()

    print(
        json.dumps(
            {
                "done": True,
                "uploaded_files": cum_files,
                "uploaded_gb": round(cum_bytes / 1e9, 2),
                "failed": len(fails),
            }
        ),
        flush=True,
    )
    if fails:
        with open("/root/yastream_fails.txt", "w") as f:
            f.write("\n".join(fails))
        print(f"[warn] {len(fails)} files failed; list at /root/yastream_fails.txt", flush=True)


if __name__ == "__main__":
    main()
