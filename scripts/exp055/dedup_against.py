#!/usr/bin/env python3
"""exp055 — cross-dedup NEW cleaned shards against an existing reference corpus.

Removes docs whose normalized-text hash already appears in --ref (the existing 8.4B kk).
Keeps only genuinely NEW unique docs. Reports kept/dropped per shard + net-new tokens est.

  python3 dedup_against.py --ref /root/til/exp055_clean_kk_v1 --in /root/til/exp055_clean_extra \
      --out /root/til/exp055_clean_extra_dedup
"""
import argparse, glob, gzip, hashlib, json, re
from pathlib import Path

_WS = re.compile(r"\s+")


def key(t):
    # 8-byte int from sha1 → compact set (RAM-friendly for tens of millions of docs)
    return int(hashlib.sha1(_WS.sub(" ", t.lower()).strip().encode("utf-8")).hexdigest()[:16], 16)


def textof(d):
    return d.get("text_clean") or d.get("text") or ""


def load_ref(ref):
    seen = set()
    n = 0
    for shard in glob.glob(ref + "/**/*.jsonl.gz", recursive=True):
        if "_state" in shard:
            continue
        try:
            with gzip.open(shard, "rt", encoding="utf-8") as r:
                for line in r:
                    try:
                        d = json.loads(line)
                    except Exception:
                        continue
                    t = textof(d)
                    if t:
                        seen.add(key(t))
                        n += 1
        except Exception as e:
            print(f"[ref] {shard} err {type(e).__name__}", flush=True)
    print(f"[ref] loaded {n:,} docs → {len(seen):,} unique hashes", flush=True)
    return seen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True, help="existing cleaned corpus dir (dedup against)")
    ap.add_argument("--in", dest="inp", required=True, help="new cleaned shards dir")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    seen = load_ref(a.ref)
    out = Path(a.out)
    tot = {"in": 0, "kept": 0, "dropped": 0, "chars": 0}
    for shard in sorted(glob.glob(a.inp + "/**/*.jsonl.gz", recursive=True)):
        if "_state" in shard:
            continue
        block = Path(shard).parent.name
        odir = out / block
        odir.mkdir(parents=True, exist_ok=True)
        st = {"in": 0, "kept": 0, "dropped": 0}
        with gzip.open(shard, "rt", encoding="utf-8") as r, \
             gzip.open(odir / Path(shard).name, "wt", encoding="utf-8") as w:
            for line in r:
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                st["in"] += 1
                t = textof(d)
                k = key(t)
                if not t or k in seen:
                    st["dropped"] += 1
                    continue
                seen.add(k)            # also dedup within new set
                w.write(line if line.endswith("\n") else line + "\n")
                st["kept"] += 1
                tot["chars"] += len(t)
        for kk in ("in", "kept", "dropped"):
            tot[kk] += st[kk]
        print(f"[{block}] {Path(shard).name}: in={st['in']:,} kept={st['kept']:,} "
              f"dropped(dup vs ref)={st['dropped']:,}", flush=True)
    print(f"\n=== cross-dedup done: in={tot['in']:,} NEW-unique={tot['kept']:,} "
          f"dropped={tot['dropped']:,} | {tot['chars']/1e9:.2f} Gchar new (~{tot['chars']/3.7/1e9:.2f}B tok) ===")


if __name__ == "__main__":
    main()
