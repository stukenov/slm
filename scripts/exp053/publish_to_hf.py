#!/usr/bin/env python3
"""Publish a local shard dir (jsonl.gz) to a HF dataset repo under TilQazyna/.

This is the HANDOFF: kaznu prepares data → publishes here → pretrain/eval happen
elsewhere by downloading from HF. Resumable (upload_large_folder).

  python3 publish_to_hf.py --local /root/til/exp053_kk_raw --repo TilQazyna/Til-corpus-raw-kk-multi-v1
"""
import argparse, sys
try:
    from huggingface_hub import HfApi
except ImportError:
    sys.exit("pip install huggingface_hub")

ap = argparse.ArgumentParser()
ap.add_argument("--local", required=True, help="local folder of shards to upload")
ap.add_argument("--repo", required=True, help="HF dataset repo id, e.g. TilQazyna/Til-corpus-raw-kk-multi-v1")
ap.add_argument("--private", action="store_true")
ap.add_argument("--allow", default="*.jsonl.gz,*.json,*.md,*.yaml,*.txt")
args = ap.parse_args()

api = HfApi()
api.create_repo(args.repo, repo_type="dataset", exist_ok=True, private=args.private)
api.upload_large_folder(
    folder_path=args.local, repo_id=args.repo, repo_type="dataset",
    allow_patterns=[p.strip() for p in args.allow.split(",")])
print("published →", "https://huggingface.co/datasets/" + args.repo)
