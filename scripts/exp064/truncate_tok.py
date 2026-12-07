#!/usr/bin/env python3
"""exp064 — cut a trained BPE down to a smaller vocab by keeping the first merges.

HF BPE ids go: specials, byte alphabet, then one id per merge in training order. So the first
N ids + the merges that produce them are exactly what training to N would have learned.

  python3 truncate_tok.py /work/outputs/tok/bpe128k_f1.0 /work/outputs/tok/bpe64k_f1.0 65536
"""
import json, sys
from pathlib import Path

src, dst, size = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
cfg = json.loads((src / "tokenizer.json").read_text())
model = cfg["model"]
model["vocab"] = {t: i for t, i in model["vocab"].items() if i < size}
model["merges"] = [m for m in model["merges"]
                   if "".join(m if isinstance(m, list) else m.split(" ")) in model["vocab"]]
assert all(t["id"] < size for t in cfg["added_tokens"])
dst.mkdir(parents=True, exist_ok=True)
(dst / "tokenizer.json").write_text(json.dumps(cfg, ensure_ascii=False))
print(f"{src.name} → {dst.name}: vocab {len(model['vocab'])}, merges {len(model['merges'])}")
