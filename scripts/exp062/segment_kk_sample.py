#!/usr/bin/env python3
"""exp062 variant C — pre-segment the kk sample into morphemes (qazcorpora BiLSTM).

Inserts MORPH_SEP (\x1F) between morphemes so a Split pre-tokenizer can forbid BPE merges
across morpheme boundaries. Cached + batched (CachedSegmenter). Reuses the proven exp_017/018
BiLSTM (morpho_lemma_suf.pth) trained on QazCorpora.

  python3 segment_kk_sample.py --in /root/til/exp062/sample/kk.txt \
      --out /root/til/exp062/sample_c/kk_seg.txt --max-gb 0.6
"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, "/root/til/exp062")
from morpheme_segmenter import MorphemeSegmenter, MORPH_SEP


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-gb", type=float, default=0.6)
    ap.add_argument("--model", default="/root/til/exp062/morpho_lemma_suf.pth")
    a = ap.parse_args()
    seg = MorphemeSegmenter(backend="qazcorpora", qazcorpora_model=a.model)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    budget = a.max_gb * 1e9
    nc = nlines = 0
    with open(a.inp, encoding="utf-8") as r, open(a.out, "w", encoding="utf-8") as w:
        for line in r:
            line = line.rstrip("\n")
            if not line:
                continue
            try:
                segd = seg.segment(line)
            except Exception:
                segd = line
            w.write(segd + "\n")
            nc += len(line)
            nlines += 1
            if nlines % 20000 == 0:
                print(f"  segmented {nlines:,} lines, {nc/1e9:.2f} GB", flush=True)
            if nc >= budget:
                break
    print(f"[seg] done {nlines:,} lines, {nc/1e9:.2f} GB → {a.out}", flush=True)


if __name__ == "__main__":
    main()
