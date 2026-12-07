#!/usr/bin/env python3
"""exp062 — make a trained tokenizer morpheme-capable: inject Split(\\x1F) as the first
pre-tokenizer step (so a \\x1F-segmented input never merges across morpheme boundaries),
then save. Deploy = run the qazcorpora segmenter, then this tokenizer.

  python3 finalize_morph.py --in tok_A2/tokenizer.json --out tok_final/tokenizer.json
"""
import argparse, json
from pathlib import Path
from tokenizers import Tokenizer, pre_tokenizers, Regex

MORPH_SEP = "\x1F"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tok = Tokenizer.from_file(a.inp)
    # prepend Split on MORPH_SEP to whatever the trained pre-tokenizer was
    cur = tok.pre_tokenizer
    split = pre_tokenizers.Split(Regex(MORPH_SEP), behavior="removed")
    tok.pre_tokenizer = pre_tokenizers.Sequence([split, cur]) if cur else split
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    tok.save(a.out)
    print(f"morpheme-capable tokenizer (Split on \\x1F prepended) → {a.out}")
    print("deploy: text → qazcorpora segmenter (inserts \\x1F) → this tokenizer")


if __name__ == "__main__":
    main()
