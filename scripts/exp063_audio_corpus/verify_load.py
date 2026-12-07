#!/usr/bin/env python3
"""exp063 — smoke-test that the staged release loads as an HF audiofolder dataset.

Builds a tiny 5-row copy and loads it with `datasets` to confirm the
metadata.jsonl + data/ layout is valid before the full upload.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", required=True)
    ap.add_argument("--n", type=int, default=5)
    args = ap.parse_args()
    rel = Path(args.release)
    rows = [json.loads(l) for l in (rel / "metadata.jsonl").read_text("utf-8").splitlines() if l.strip()][: args.n]
    if not rows:
        print("no rows", file=sys.stderr)
        return 1

    tmp = Path(tempfile.mkdtemp(prefix="exp063_verify_"))
    with (tmp / "metadata.jsonl").open("w", encoding="utf-8") as fh:
        for r in rows:
            src = rel / r["file_name"]
            dst = tmp / r["file_name"]
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    from datasets import load_dataset
    ds = load_dataset("audiofolder", data_dir=str(tmp))
    cols = ds["train"].column_names
    assert "audio" in cols, f"no audio column; cols={cols}"
    assert "transcription" in cols, f"no transcription column; cols={cols}"
    n_rows = len(ds["train"])
    # transcription text via metadata (no audio decode needed -> backend-agnostic)
    txt = rows[0].get("transcription", "")
    sr = None
    try:  # decode is best-effort; missing audio backend on kaznu must not fail the run
        a = ds["train"][0]["audio"]
        sr = a.get("sampling_rate") if isinstance(a, dict) else None
    except Exception as e:
        print(f"    (audio decode skipped: {type(e).__name__})")
    print(f"OK: loaded {n_rows} rows; cols={cols}; sr={sr}")
    print(f"    sample transcription[:80]: {txt[:80]!r}")
    shutil.rmtree(tmp, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
