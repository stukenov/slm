#!/usr/bin/env python3
"""exp054 Til Core 1B — data clean Stage 1 (filter + exact-dedup).

Deterministic (no RNG) -> reproducible. Streams a source dataset, applies
language/quality filters + exact dedup, writes cleaned parquet shards.

Usage:
  python clean_stage1.py --source stukenov/sozkz-corpus-clean-v3 --col text \
      --out /data/slm/til_core_1b/data/clean_v3 --shard 200000
"""
import argparse, hashlib, re, os, json, time
import pyarrow as pa, pyarrow.parquet as pq
from datasets import load_dataset

URL = re.compile(r"https?://\S+|www\.\S+")
WS  = re.compile(r"\s+")
KK_CYR = set("әғқңөұүһіАаБбВвГгДдЕеЁёЖжЗзИиЙйКкЛлМмНнОоПпРрСсТтУуФфХхЦцЧчШшЩщЪъЫыЬьЭэЮюЯяӘәҒғҚқҢңӨөҰұҮүҺһІі")

def kk_ratio(s):
    if not s: return 0.0
    c=sum(1 for ch in s if ch in KK_CYR)
    return c/len(s)

def scrub(t):
    t=URL.sub(" ", t)
    t=WS.sub(" ", t).strip()
    return t

def keep(t):
    # returns (ok, reason)
    if not t: return False,"empty"
    n=len(t)
    if n<50 or n>100000: return False,"len"
    w=t.count(" ")+1
    if w<10: return False,"words"
    if kk_ratio(t)<0.65: return False,"lang"
    alpha=sum(ch.isalpha() for ch in t)/n
    if alpha<0.50: return False,"alpha"
    digit=sum(ch.isdigit() for ch in t)/n
    if digit>0.30: return False,"digit"
    return True,"ok"

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--source",required=True)
    ap.add_argument("--col",default="text")
    ap.add_argument("--out",required=True)
    ap.add_argument("--shard",type=int,default=200000)
    ap.add_argument("--config",default=None)
    a=ap.parse_args()
    os.makedirs(a.out,exist_ok=True)
    ds=load_dataset(a.source, a.config, split="train", streaming=True) if a.config else load_dataset(a.source, split="train", streaming=True)
    seen=set(); kept=[]; stats={"in":0,"kept":0,"dup":0}; reasons={}
    shard=0; t0=time.time()
    def flush():
        nonlocal shard,kept
        if not kept: return
        tbl=pa.table({"text":kept})
        pq.write_table(tbl, os.path.join(a.out,f"clean-{shard:05d}.parquet"))
        shard+=1; kept=[]
    for r in ds:
        stats["in"]+=1
        t=scrub(r.get(a.col) or "")
        ok,why=keep(t)
        if not ok:
            reasons[why]=reasons.get(why,0)+1; continue
        h=hashlib.blake2b(t.encode("utf-8"),digest_size=16).digest()
        if h in seen:
            stats["dup"]+=1; continue
        seen.add(h); kept.append(t); stats["kept"]+=1
        if len(kept)>=a.shard: flush()
        if stats["in"]%500000==0:
            print(f"  in={stats['in']:,} kept={stats['kept']:,} dup={stats['dup']:,} "
                  f"reasons={reasons} {stats['in']/(time.time()-t0):.0f} rows/s", flush=True)
    flush()
    out={"source":a.source,"stats":stats,"dropped":reasons,
         "shards":shard,"seconds":round(time.time()-t0,1)}
    with open(os.path.join(a.out,"_clean_stats.json"),"w") as f: json.dump(out,f,ensure_ascii=False,indent=2)
    print("DONE", json.dumps(out,ensure_ascii=False))

if __name__=="__main__":
    main()
