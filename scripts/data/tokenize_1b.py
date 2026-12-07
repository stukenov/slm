#!/usr/bin/env python3
"""exp054 — tokenize the deduped corpus with morphbpe-256k into 2048-blocks.

Parallel per-shard workers (fast tokenizer). Packs token streams into fixed
block_size sequences (EOS-separated). Writes train/ parquet + a small
validation/ split. Output is the Til Core 1B pretraining dataset.
"""
import argparse, glob, os, json, time
from multiprocessing import Pool
import pyarrow as pa, pyarrow.parquet as pq

MORPHBPE = "stukenov/sozkz-morphbpe-256k-kk-v1"
BLOCK = 2048
_tok = None

def get_tok():
    global _tok
    if _tok is None:
        from transformers import AutoTokenizer
        _tok = AutoTokenizer.from_pretrained(MORPHBPE)
    return _tok

def worker(args):
    out_dir, sidx, f = args
    tok = get_tok(); eos = tok.eos_token_id if tok.eos_token_id is not None else 0
    texts = pq.read_table(f, columns=["text"]).column("text").to_pylist()
    buf = []; blocks = []
    for t in texts:
        if not t: continue
        buf.extend(tok(t, add_special_tokens=False)["input_ids"]); buf.append(eos)
        while len(buf) >= BLOCK:
            blocks.append(buf[:BLOCK]); del buf[:BLOCK]
    if blocks:
        pq.write_table(pa.table({"input_ids": blocks}), os.path.join(out_dir, "train", f"tok-{sidx:05d}.parquet"))
    return sidx, len(blocks)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--val_blocks", type=int, default=5000)
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "train"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "validation"), exist_ok=True)
    shards = sorted(glob.glob(os.path.join(a.inp, "*.parquet")))
    print(f"tokenizing {len(shards)} shards -> {a.out}", flush=True)
    t0 = time.time()
    with Pool(a.workers) as p:
        res = p.map(worker, [(a.out, i, f) for i, f in enumerate(shards)])
    total = sum(n for _, n in res)
    # carve validation from first train shard
    f0 = os.path.join(a.out, "train", "tok-00000.parquet")
    if os.path.exists(f0):
        t = pq.read_table(f0)
        if t.num_rows > a.val_blocks * 2:
            pq.write_table(t.slice(0, a.val_blocks), os.path.join(a.out, "validation", "val-00000.parquet"))
            pq.write_table(t.slice(a.val_blocks), f0)
            total -= a.val_blocks
    stats = {"shards": len(shards), "train_blocks": total, "val_blocks": a.val_blocks,
             "block_size": BLOCK, "tokens": total * BLOCK, "seconds": round(time.time()-t0, 1)}
    json.dump(stats, open(os.path.join(a.out, "_tok_stats.json"), "w"), indent=2)
    print("TOKENIZE_DONE " + json.dumps(stats), flush=True)

if __name__ == "__main__":
    main()
