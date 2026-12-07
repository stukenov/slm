#!/usr/bin/env python3
"""exp055 — PARALLEL clean + sentence-salvage + per-shard dedup (multiprocessing).

One worker per shard → the big kk shards (hplt2/culturax/mc4/multidomain) clean concurrently,
so wall-clock ≈ slowest single shard instead of the sum. Dedup is per-shard (exact-hash);
cross-shard near-dup is left to a later minhash pass. Stores only `text_clean` (half the I/O).
Tolerant of truncated/live shards.

  python3 clean_par.py --in /root/til/exp053_kk_raw --out /root/til/exp055_clean_kk_v1 --procs 12
"""
import argparse, glob, gzip, hashlib, json, os, re
from pathlib import Path
from multiprocessing import Pool

SENT_SPLIT = re.compile(r"(?<=[\.\!\?…\n])\s+")
LETTER = re.compile(r"[а-яёa-zәғқңөұүһі]", re.IGNORECASE)


def sentences(t):
    return [s.strip() for s in SENT_SPLIT.split(t.replace("\r", " ")) if s.strip()]


def good(s, mc, msr):
    n = len(s)
    if n < mc or not LETTER.search(s):
        return False
    if sum(c.isalpha() for c in s) / n < (1.0 - msr):
        return False
    w = s.split()
    if len(w) < 2:
        return False
    if len(w) > 6 and len(set(w)) / len(w) < 0.4:
        return False
    return True


def salvage(t, mc, msr, mg):
    k = [s for s in sentences(t) if good(s, mc, msr)]
    return " ".join(k) if len(k) >= mg else None


def key(t):
    return hashlib.sha1(re.sub(r"\s+", " ", t.lower()).strip().encode("utf-8")).hexdigest()


def work(arg):
    shard, outdir, mc, msr, mg = arg
    block = Path(shard).parent.name
    odir = Path(outdir) / block
    odir.mkdir(parents=True, exist_ok=True)
    seen = set()
    st = {"in": 0, "kept": 0, "dup": 0, "empty": 0, "err": ""}
    try:
        with gzip.open(shard, "rt", encoding="utf-8") as r, \
             gzip.open(odir / Path(shard).name, "wt", encoding="utf-8") as w:
            for line in r:
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                st["in"] += 1
                c = salvage(d.get("text", ""), mc, msr, mg)
                if not c:
                    st["empty"] += 1
                    continue
                h = key(c)
                if h in seen:
                    st["dup"] += 1
                    continue
                seen.add(h)
                w.write(json.dumps({"text_clean": c, "source": d.get("source"), "block": block},
                                   ensure_ascii=False) + "\n")
                st["kept"] += 1
    except Exception as e:
        st["err"] = f"{type(e).__name__}: {e}"[:80]
    return block, Path(shard).name, st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=0)
    ap.add_argument("--min-sent-chars", type=int, default=15)
    ap.add_argument("--max-symbol-ratio", type=float, default=0.5)
    ap.add_argument("--min-good-sents", type=int, default=1)
    a = ap.parse_args()

    shards = sorted(s for s in glob.glob(a.inp + "/**/*.jsonl.gz", recursive=True) if "_state" not in s)
    n = a.procs or max(1, (os.cpu_count() or 4) - 2)
    tasks = [(s, a.out, a.min_sent_chars, a.max_symbol_ratio, a.min_good_sents) for s in shards]
    print(f"clean {len(shards)} shards on {n} procs → {a.out}", flush=True)
    tot = {"in": 0, "kept": 0, "dup": 0, "empty": 0}
    with Pool(n) as p:
        for block, name, st in p.imap_unordered(work, tasks):
            for k in tot:
                tot[k] += st[k]
            print(f"[{block}] {name}: in={st['in']:,} kept={st['kept']:,} "
                  f"dup={st['dup']:,} empty={st['empty']:,} {st['err']}", flush=True)
    print(f"\n=== exp055 parallel clean done: in={tot['in']:,} kept={tot['kept']:,} "
          f"dup={tot['dup']:,} empty={tot['empty']:,} ===")


if __name__ == "__main__":
    main()
