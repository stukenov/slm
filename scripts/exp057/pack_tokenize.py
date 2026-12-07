#!/usr/bin/env python3
"""exp057 — tokenize cleaned corpus with the 96K tokenizer + pack into fixed sequences.

Reads {in}/{block}/*.jsonl.gz (uses `text_clean`), tokenizes with the exp056 tokenizer,
concatenates docs with EOS, packs into block_size (8192) sequences, writes uint32 .npy
shards per block. Final mix to target token budgets (kk45/ru18/en15/code15/math7) is a
selection over these shards; output dir is then published to HF (handoff for pretrain
elsewhere) via scripts/exp053/publish_to_hf.py.

  python3 pack_tokenize.py --in /root/til/exp055_clean --tokenizer /root/til/exp056_tok/tokenizer.json \
      --out /root/til/exp057_tokenized
"""
import argparse, gzip, json, sys
from pathlib import Path

try:
    import numpy as np
    from tokenizers import Tokenizer
except ImportError:
    sys.exit("pip install numpy tokenizers")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--block-size", type=int, default=8192)
    ap.add_argument("--eos-id", type=int, default=2)
    ap.add_argument("--flush-seqs", type=int, default=20000)  # ~650MB/chunk at 8192 uint32; bounds RAM
    args = ap.parse_args()

    tok = Tokenizer.from_file(args.tokenizer)
    dtype = np.uint16 if tok.get_vocab_size() < 65536 else np.uint32   # 96K → uint32
    B = args.block_size
    inp, out = Path(args.inp), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    grand = {}

    for shard in sorted(inp.glob("*/*.jsonl.gz")):
        block = shard.parent.name
        odir = out / block
        odir.mkdir(parents=True, exist_ok=True)
        buf, seqs, toks, nseqs, chunk = [], [], 0, 0, 0
        stem = shard.name.replace(".jsonl.gz", "")
        FLUSH = args.flush_seqs                 # bound memory: flush every N seqs to a numbered .npy

        def flush():
            nonlocal seqs, chunk
            if seqs:
                np.save(odir / f"{stem}.{chunk:04d}.npy", np.array(seqs, dtype=dtype))
                chunk += 1
                seqs = []

        try:                                   # tolerate truncated/partial shards (live or killed runs)
            with gzip.open(shard, "rt", encoding="utf-8") as r:
                for line in r:
                    try:
                        d = json.loads(line)
                    except Exception:
                        continue
                    ids = tok.encode(d.get("text_clean") or d.get("text", "")).ids
                    buf.extend(ids)
                    buf.append(args.eos_id)
                    while len(buf) >= B:
                        seqs.append(buf[:B])
                        del buf[:B]
                        toks += B
                        nseqs += 1
                        if len(seqs) >= FLUSH:
                            flush()
        except Exception as e:
            print(f"[{block}] {shard.name} truncated/err ({type(e).__name__}) — partial kept", flush=True)
        flush()
        grand[block] = grand.get(block, 0) + toks
        print(f"[{block}] {shard.name}: seqs={nseqs:,} tokens={toks/1e6:.1f}M chunks={chunk}", flush=True)

    print("\n=== exp057 packed tokens per block (target kk45/ru18/en15/code15/math7 of 100B) ===")
    tot = sum(grand.values())
    for b, t in grand.items():
        print(f"  {b:<10} {t/1e9:.2f}B  ({t/max(tot,1):.0%})")
    print(f"  TOTAL {tot/1e9:.2f}B packed tokens")


if __name__ == "__main__":
    main()
