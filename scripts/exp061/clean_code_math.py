#!/usr/bin/env python3
"""exp061 — clean code/math WITHOUT sentence-splitting (sentence-salvage breaks code & formulas).

Per-shard parallel: read jsonl.gz, exact-hash dedup on normalized text, min-length filter,
keep the document text AS-IS (no splitting). Writes text_clean = text.

  python3 clean_code_math.py --in /root/til/exp061_raw/code --out /root/til/exp061_clean/code --min-len 80 --procs 12
"""
import argparse, glob, gzip, hashlib, json, re
from pathlib import Path
from multiprocessing import Pool

_WS = re.compile(r"\s+")


def norm_key(t):
    return hashlib.sha1(_WS.sub(" ", t.strip()).encode("utf-8")).hexdigest()[:16]


def textof(d):
    return d.get("text") or d.get("content") or d.get("code") or ""


def do_shard(args):
    shard, outdir, min_len = args
    seen = set()
    kept = total = dup = short = 0
    name = Path(shard).name
    block = Path(shard).parent.name
    odir = Path(outdir)
    odir.mkdir(parents=True, exist_ok=True)
    try:
        with gzip.open(shard, "rt", encoding="utf-8") as r, \
             gzip.open(odir / name, "wt", encoding="utf-8") as w:
            for line in r:
                total += 1
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                t = textof(d)
                if len(t) < min_len:
                    short += 1
                    continue
                k = norm_key(t)
                if k in seen:
                    dup += 1
                    continue
                seen.add(k)
                w.write(json.dumps({"text_clean": t, "source": d.get("source", ""),
                                    "lang": d.get("lang", block)}, ensure_ascii=False) + "\n")
                kept += 1
    except Exception as e:
        print(f"  [{name}] err {type(e).__name__}", flush=True)
    print(f"[{block}] {name}: in={total:,} kept={kept:,} dup={dup:,} short={short:,}", flush=True)
    return kept, total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-len", type=int, default=80)
    ap.add_argument("--procs", type=int, default=12)
    a = ap.parse_args()
    shards = [s for s in glob.glob(a.inp + "/**/*.jsonl.gz", recursive=True) if "_state" not in s]
    print(f"clean(no-split) {len(shards)} shards on {a.procs} procs → {a.out}", flush=True)
    with Pool(a.procs) as p:
        res = p.map(do_shard, [(s, a.out, a.min_len) for s in shards])
    kept = sum(r[0] for r in res); total = sum(r[1] for r in res)
    print(f"=== clean_code_math done: in={total:,} kept={kept:,} ===")


if __name__ == "__main__":
    main()
