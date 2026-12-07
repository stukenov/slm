#!/usr/bin/env python3
"""exp064 — unique text per language across FineWeb2, HPLT 3.0 and MADLAD-400 clean.

Streams every file of every source (nothing stored on disk). A document is a repeat if the 64-bit
hash of its normalized first 1000 chars, or of its normalized URL, was seen in an earlier source
(the URL catches the same page extracted differently by two corpora). Order: FineWeb2 → HPLT (new vs FineWeb2, per quality bucket)
→ MADLAD (new vs both). Counts only the text itself, never the JSON metadata around it.
Tokens = text bytes × tokens-per-byte measured on FineWeb2 (results/data_count.json).

  python3 dedup_study.py kaz_Cyrl --out /work/outputs/dedup
"""
import argparse, gzip, hashlib, io, json, re, time, urllib.request
from array import array
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import zstandard
from huggingface_hub import HfFileSystem

from count_data import LANGS

fs = HfFileSystem()
WS = re.compile(r"\s+")
HPLT_SAMPLE = 40 << 20
HPLT_SIZES = {}  # bucket -> [full compressed bytes, sampled compressed bytes]


def h64(s):
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "little")


def key(text):
    return h64(WS.sub(" ", text[:1000]).strip().lower())


def url_key(url):
    # 0 = no url (MADLAD); never matches a real hash in practice
    if not url:
        return 0
    u = re.sub(r"^https?://(www\.)?", "", url.strip().lower()).rstrip("/")
    return h64(u)


def fineweb2(code):
    files = sorted(f for f in fs.glob(f"datasets/HuggingFaceFW/fineweb-2/data/{code}/train/*.parquet"))
    for name in files:
        pf = pq.ParquetFile(fs.open(name, block_size=8 << 20))
        for g in range(pf.num_row_groups):
            for row in pf.read_row_group(g, columns=["text", "url"]).to_pylist():
                if row["text"]:
                    yield row["text"], None, row["url"]


def hplt(code):
    urls = urllib.request.urlopen(f"https://data.hplt-project.org/three/sorted/{code}.map",
                                  timeout=60).read().decode().split()
    # the HPLT server gives ~0.3 MB/s, so only the first `HPLT_SAMPLE` bytes of each file are read;
    # main() scales each bucket by full size / sampled size
    for url in urls:
        bucket = url.rsplit("/", 1)[1].split("_")[0]  # 10_1.jsonl.zst → "10"
        size = int(urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60)
                   .headers["Content-Length"])
        part = min(size, HPLT_SAMPLE)
        HPLT_SIZES.setdefault(bucket, [0, 0])
        HPLT_SIZES[bucket][0] += size
        HPLT_SIZES[bucket][1] += part
        req = urllib.request.Request(url, headers={"Range": f"bytes=0-{part - 1}"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            reader = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(resp), encoding="utf-8")
            try:
                for line in reader:
                    doc = json.loads(line)
                    if doc.get("text"):
                        yield doc["text"], bucket, doc.get("u")
            except (zstandard.ZstdError, json.JSONDecodeError, UnicodeDecodeError):
                pass  # cut-off tail of a partial read


def madlad(code):
    if not code:
        return
    files = sorted(f for f in fs.glob(f"datasets/allenai/MADLAD-400/data/{code}/{code}_clean_*.jsonl.gz"))
    for name in files:
        url = "https://huggingface.co/datasets/allenai/MADLAD-400/resolve/main/" + name.split("MADLAD-400/", 1)[1]
        with urllib.request.urlopen(url, timeout=120) as resp:
            for line in io.TextIOWrapper(gzip.GzipFile(fileobj=resp), encoding="utf-8"):
                text = json.loads(line).get("text")
                if text:
                    yield text, None, None


def scan(docs, seen, seen_urls):
    """Per-bucket stats and new bytes/docs. A document is old if its text key OR its url key was
    seen in an earlier source; duplicates inside the source are dropped too."""
    keys, ukeys, sizes, bucket_ids, names = array("Q"), array("Q"), array("q"), array("b"), {}
    for text, bucket, url in docs:
        keys.append(key(text))
        ukeys.append(url_key(url))
        sizes.append(len(text.encode()))
        bucket_ids.append(names.setdefault(bucket or "all", len(names)))
    keys = np.frombuffer(keys, dtype=np.uint64)
    ukeys = np.frombuffer(ukeys, dtype=np.uint64)
    sizes = np.frombuffer(sizes, dtype=np.int64)
    bucket_ids = np.frombuffer(bucket_ids, dtype=np.int8)
    old_text = np.isin(keys, seen)
    old_url = np.isin(ukeys, seen_urls) & (ukeys != 0)
    new = ~(old_text | old_url)
    uniq, first = np.unique(keys[new], return_index=True)
    new_idx = np.flatnonzero(new)[first]
    overlap = {"by_text": int(old_text.sum()), "by_url_only": int((old_url & ~old_text).sum())}
    stats = {}
    for name, i in names.items():
        mask = bucket_ids == i
        new_mask = bucket_ids[new_idx] == i
        stats[name] = {"docs": int(mask.sum()), "bytes": int(sizes[mask].sum()),
                       "new_docs": int(new_mask.sum()), "new_bytes": int(sizes[new_idx][new_mask].sum())}
    new_urls = np.unique(ukeys[new_idx][ukeys[new_idx] != 0])
    return stats, overlap, uniq, new_urls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lang")
    ap.add_argument("--out", default="/work/outputs/dedup")
    ap.add_argument("--counts", default="/work/scripts/results/data_count.json")
    a = ap.parse_args()
    fw, md, _ = LANGS[a.lang]
    tpb = json.loads(Path(a.counts).read_text())[a.lang]["fineweb2"]["tokens_per_byte"]

    seen = seen_urls = np.array([], dtype=np.uint64)
    report = {"lang": a.lang, "tokens_per_byte": tpb, "sources": {}}
    for name, docs in [("fineweb2", fineweb2(fw)), ("hplt3", hplt(fw)), ("madlad_clean", madlad(md))]:
        t0 = time.time()
        stats, overlap, uniq, new_urls = scan(docs, seen, seen_urls)
        seen = np.union1d(seen, uniq)
        seen_urls = np.union1d(seen_urls, new_urls)
        if name == "hplt3":  # extrapolate the sampled part of each bucket to its full size
            for b, s in stats.items():
                full, part = HPLT_SIZES[b]
                s.update({k: int(v * full / part) for k, v in s.items()})
            report["hplt3_sampled_share"] = round(sum(p for _, p in HPLT_SIZES.values())
                                                  / sum(f for f, _ in HPLT_SIZES.values()), 3)
        total = sum(s["bytes"] for s in stats.values())
        new_bytes = sum(s["new_bytes"] for s in stats.values())
        report["sources"][name] = {
            "docs": sum(s["docs"] for s in stats.values()), "text_gb": round(total / 1e9, 3),
            "new_docs": sum(s["new_docs"] for s in stats.values()), "new_text_gb": round(new_bytes / 1e9, 3),
            "new_tokens_b": round(new_bytes * tpb / 1e9, 3), "overlap_docs": overlap,
            "buckets": {b: {"docs": s["docs"], "text_gb": round(s["bytes"] / 1e9, 3),
                            "new_tokens_b": round(s["new_bytes"] * tpb / 1e9, 3)}
                        for b, s in sorted(stats.items())},
            "minutes": round((time.time() - t0) / 60, 1)}
        print(a.lang, name, report["sources"][name], flush=True)
    report["unique_tokens_b"] = round(sum(s["new_tokens_b"] for s in report["sources"].values()), 3)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.lang}.json").write_text(json.dumps(report, indent=2))
    print(a.lang, "unique tokens (B):", report["unique_tokens_b"], flush=True)


if __name__ == "__main__":
    main()
