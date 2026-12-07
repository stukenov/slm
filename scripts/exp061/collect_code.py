#!/usr/bin/env python3
"""exp061 — collect permissive code from codeparrot/github-code-clean.

Streams the repo's parquet files DIRECTLY (bypasses the custom loader script, which
hangs like MADLAD), filters to permissive licenses only, writes jsonl.gz shards in the
same format as collect_kk.py (one {"text":...} per line). Resumable via shard index.

  python3 collect_code.py --out /root/til/exp061_raw --max-docs 26000000
"""
import argparse, gzip, json, os, sys, time
from pathlib import Path
from huggingface_hub import HfApi
from datasets import load_dataset

PERMISSIVE = {"mit", "apache-2.0", "bsd-3-clause", "bsd-2-clause", "isc",
              "unlicense", "cc0-1.0", "0bsd", "bsd"}
REPO = "codeparrot/github-code-clean"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/root/til/exp061_raw")
    ap.add_argument("--max-docs", type=int, default=26_000_000)
    ap.add_argument("--shard-docs", type=int, default=200_000)
    ap.add_argument("--min-chars", type=int, default=80)
    a = ap.parse_args()

    tok = os.environ.get("HF_TOKEN")
    api = HfApi()
    files = [f for f in api.list_repo_files(REPO, repo_type="dataset", token=tok)
             if f.endswith(".parquet")]
    urls = [f"hf://datasets/{REPO}/{f}" for f in sorted(files)]
    print(f"[code] {len(urls)} parquet files", flush=True)

    odir = Path(a.out) / "code"
    odir.mkdir(parents=True, exist_ok=True)
    ds = load_dataset("parquet", data_files=urls, split="train", streaming=True)

    docs = kept = shard = 0
    chars = 0
    w = gzip.open(odir / f"github_code_clean.{shard:04d}.jsonl.gz", "wt", encoding="utf-8")
    t0 = time.time()
    for ex in ds:
        docs += 1
        lic = (ex.get("license") or "").lower()
        if lic not in PERMISSIVE:
            continue
        code = ex.get("code") or ex.get("content") or ""
        if not isinstance(code, str) or len(code) < a.min_chars:
            continue
        w.write(json.dumps({"text": code, "lang": "code", "license": lic,
                            "source": "github-code-clean",
                            "plang": ex.get("language", "")}, ensure_ascii=False) + "\n")
        kept += 1
        chars += len(code)
        if kept % a.shard_docs == 0:
            w.close()
            shard += 1
            w = gzip.open(odir / f"github_code_clean.{shard:04d}.jsonl.gz", "wt", encoding="utf-8")
        if kept % 50_000 == 0:
            r = kept / max(time.time() - t0, 1)
            print(f"  code: seen={docs:,} kept={kept:,} {chars/1e9:.2f} Gchar "
                  f"(~{chars/3.6/1e9:.2f}B tok) {r:.0f} kept/s", flush=True)
        if kept >= a.max_docs:
            break
    w.close()
    print(f"[done] code: seen={docs:,} kept={kept:,} {chars/1e9:.2f} Gchar "
          f"(~{chars/3.6/1e9:.2f}B tok est)", flush=True)


if __name__ == "__main__":
    main()
