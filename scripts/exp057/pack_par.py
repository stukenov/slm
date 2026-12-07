#!/usr/bin/env python3
"""exp057 — PARALLEL tokenize+pack (multiprocessing per shard, chunked .npy output).

One worker per cleaned shard → big kk shards pack concurrently. Each worker flushes every
--flush-seqs sequences to a numbered uint32 .npy (bounded RAM). Tolerant of truncated shards.

  python3 pack_par.py --in /root/til/exp055_clean_kk_v1 --tokenizer /root/til/exp056_tok/tokenizer.json \
      --out /root/til/exp057_tok_kk_v1 --procs 8
"""
import argparse, glob, gzip, json, os
from pathlib import Path
from multiprocessing import Pool

import numpy as np
from tokenizers import Tokenizer

_TOK = None
_CFG = {}


def init(tok_path, block_size, eos_id, flush_seqs, dtype_u32):
    global _TOK, _CFG
    _TOK = Tokenizer.from_file(tok_path)
    _CFG = {"B": block_size, "eos": eos_id, "flush": flush_seqs, "u32": dtype_u32}


def work(arg):
    shard, outdir = arg
    B, eos, flush, u32 = _CFG["B"], _CFG["eos"], _CFG["flush"], _CFG["u32"]
    dtype = np.uint32 if u32 else np.uint16
    block = Path(shard).parent.name
    odir = Path(outdir) / block
    odir.mkdir(parents=True, exist_ok=True)
    stem = Path(shard).name.replace(".jsonl.gz", "")
    buf, seqs, toks, nseqs, chunk = [], [], 0, 0, 0
    try:
        with gzip.open(shard, "rt", encoding="utf-8") as r:
            for line in r:
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                ids = _TOK.encode(d.get("text_clean") or d.get("text", "")).ids
                buf.extend(ids)
                buf.append(eos)
                while len(buf) >= B:
                    seqs.append(buf[:B])
                    del buf[:B]
                    toks += B
                    nseqs += 1
                    if len(seqs) >= flush:
                        np.save(odir / f"{stem}.{chunk:04d}.npy", np.array(seqs, dtype=dtype))
                        chunk += 1
                        seqs = []
    except Exception as e:
        return block, Path(shard).name, nseqs, toks, f"{type(e).__name__}"
    if seqs:
        np.save(odir / f"{stem}.{chunk:04d}.npy", np.array(seqs, dtype=dtype))
    return block, Path(shard).name, nseqs, toks, "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--block-size", type=int, default=8192)
    ap.add_argument("--eos-id", type=int, default=2)
    ap.add_argument("--flush-seqs", type=int, default=20000)
    a = ap.parse_args()

    tok = Tokenizer.from_file(a.tokenizer)
    u32 = tok.get_vocab_size() >= 65536
    shards = sorted(s for s in glob.glob(a.inp + "/**/*.jsonl.gz", recursive=True) if "_state" not in s)
    print(f"pack {len(shards)} shards on {a.procs} procs (uint32={u32}) → {a.out}", flush=True)
    tasks = [(s, a.out) for s in shards]
    grand = 0
    with Pool(a.procs, initializer=init,
              initargs=(a.tokenizer, a.block_size, a.eos_id, a.flush_seqs, u32)) as p:
        for block, name, nseqs, toks, status in p.imap_unordered(work, tasks):
            grand += toks
            print(f"[{block}] {name}: seqs={nseqs:,} tokens={toks/1e6:.1f}M {status}", flush=True)
    print(f"\n=== exp057 packed tokens: {grand/1e9:.2f}B ===")


if __name__ == "__main__":
    main()
