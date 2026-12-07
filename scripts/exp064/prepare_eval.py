#!/usr/bin/env python3
"""exp064 — freeze the eval set: FLORES-200 devtest per language + stress set + code sample.

  python3 prepare_eval.py --tar outputs/exp064/raw/flores200.tar.gz --out outputs/exp064/eval

Writes <out>/<lang>.txt and records sha256 of every file in scripts/exp064/eval_manifest.json,
so later runs can prove they measured the same text.
"""
import argparse, hashlib, json, tarfile
from pathlib import Path

from langs import ALL

HERE = Path(__file__).parent
# held-out code: repo scripts that never go into the tokenizer training sample
CODE_FILES = ["scripts/exp062/train_tok_v2.py", "scripts/exp062/eval_tok.py",
              "scripts/exp062/build_tok_sample.py", "scripts/exp056/build_tokenizer.py"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tar", default="outputs/exp064/raw/flores200.tar.gz")
    ap.add_argument("--out", default="outputs/exp064/eval")
    ap.add_argument("--root", default=str(HERE.parent.parent), help="repo root holding CODE_FILES")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    with tarfile.open(a.tar) as tar:
        for lang in ALL:
            data = tar.extractfile(f"./flores200_dataset/devtest/{lang}.devtest").read()
            (out / f"{lang}.txt").write_bytes(data)
    (out / "stress.txt").write_bytes((HERE / "stress.txt").read_bytes())
    root = Path(a.root)
    (out / "code.txt").write_text("\n".join((root / f).read_text() for f in CODE_FILES))

    manifest = {p.name: {"sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                         "lines": p.read_text().count("\n")}
                for p in sorted(out.glob("*.txt"))}
    (HERE / "eval_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{len(manifest)} files → {out}")


if __name__ == "__main__":
    main()
