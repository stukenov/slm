#!/usr/bin/env python3
"""exp054 — MinHash near-dedup of the cleaned corpus.

Reads clean text parquet shards, computes MinHash signatures in parallel
(per-shard workers), builds MinHashLSH, removes near-duplicates (Jaccard >=
THRESHOLD over word 5-gram shingles, keep first), writes deduped shards.
Deterministic (stable iteration order). Reproducible.
"""
import os, glob, json, time, argparse
from multiprocessing import Pool
import pyarrow.parquet as pq, pyarrow as pa
from datasketch import MinHash, MinHashLSH

NUM_PERM = 128; THRESHOLD = 0.8; NGRAM = 5

def shingles(text):
    w = text.split()
    if len(w) < NGRAM: return {text}
    return {" ".join(w[i:i+NGRAM]) for i in range(len(w) - NGRAM + 1)}

def shard_sigs(args):
    start_idx, f = args
    texts = pq.read_table(f, columns=["text"]).column("text").to_pylist()
    out = []
    for j, t in enumerate(texts):
        m = MinHash(num_perm=NUM_PERM)
        for s in shingles(t or ""): m.update(s.encode("utf-8"))
        out.append((start_idx + j, m.hashvalues))
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=96)
    ap.add_argument("--shard", type=int, default=200000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    shards = sorted(glob.glob(os.path.join(a.inp, "*.parquet")))
    sizes = [pq.read_metadata(f).num_rows for f in shards]
    offs = [sum(sizes[:i]) for i in range(len(shards))]
    total = sum(sizes)
    print(f"shards={len(shards)} rows={total:,}", flush=True)

    t0 = time.time()
    with Pool(a.workers) as p:
        chunks = p.map(shard_sigs, list(zip(offs, shards)))
    print(f"signatures done {time.time()-t0:.0f}s", flush=True)

    lsh = MinHashLSH(threshold=THRESHOLD, num_perm=NUM_PERM)
    keep = set()
    t1 = time.time(); cnt = 0
    for ch in chunks:
        for idx, hv in ch:
            m = MinHash(num_perm=NUM_PERM, hashvalues=hv)
            if not lsh.query(m):
                lsh.insert(str(idx), m); keep.add(idx)
            cnt += 1
            if cnt % 1000000 == 0:
                print(f"  lsh {cnt:,}/{total:,} kept={len(keep):,} {time.time()-t1:.0f}s", flush=True)
    del lsh, chunks
    print(f"dedup done: kept {len(keep):,}/{total:,} ({100*len(keep)/total:.1f}%) {time.time()-t1:.0f}s", flush=True)

    # write kept rows
    gidx = 0; buf = []; sh = 0
    def flush():
        nonlocal buf, sh
        if not buf: return
        pq.write_table(pa.table({"text": buf}), os.path.join(a.out, f"dedup-{sh:05d}.parquet")); sh += 1; buf = []
    for off, f in zip(offs, shards):
        texts = pq.read_table(f, columns=["text"]).column("text").to_pylist()
        for j, t in enumerate(texts):
            if (off + j) in keep:
                buf.append(t)
                if len(buf) >= a.shard: flush()
    flush()
    stats = {"in": total, "kept": len(keep), "removed": total - len(keep),
             "keep_pct": round(100*len(keep)/total, 2), "shards": sh,
             "threshold": THRESHOLD, "num_perm": NUM_PERM, "seconds": round(time.time()-t0, 1)}
    json.dump(stats, open(os.path.join(a.out, "_dedup_stats.json"), "w"), indent=2)
    print("DEDUP_DONE " + json.dumps(stats), flush=True)

if __name__ == "__main__":
    main()
