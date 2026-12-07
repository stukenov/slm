#!/usr/bin/env python3
"""exp061 — consolidate ALL Til corpora into ONE HF repo `TilQazyna/Til-corpus`.

Converts cleaned jsonl.gz (per domain) → parquet shards under data/<config>/, and
writes a README with a `configs:` block so each domain is a loadable HF config:

    load_dataset("TilQazyna/Til-corpus", "kk")   # or ru / en / code / math

Tokenized .npy stay as files under tokenized/<group>/ (a folder config — npy is not
worth exploding into parquet int lists). tokenizer.json sits at the repo root.

Layout produced under --out:
    data/<config>/<config>-NNNNN.parquet     (text configs)
    tokenized/<group>/*.npy                   (copied/symlinked separately)
    tokenizer.json
    README.md

This script does the TEXT→parquet + README. Upload + tokenized/tokenizer copy are
done by the caller (hf upload-large-folder). Map of config → input clean dirs is
passed via --map (JSON) so it works for kk (merged) and ru/en/code/math.
"""
import argparse, glob, gzip, json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def textof(d):
    return d.get("text_clean") or d.get("text") or ""


def iter_docs(dirs):
    for d in dirs:
        for shard in sorted(glob.glob(d + "/**/*.jsonl.gz", recursive=True)):
            if "_state" in shard:
                continue
            try:
                with gzip.open(shard, "rt", encoding="utf-8") as r:
                    for line in r:
                        try:
                            o = json.loads(line)
                        except Exception:
                            continue
                        t = textof(o)
                        if t:
                            yield t, o.get("source", ""), o.get("lang", ""), o.get("plang", "")
            except Exception as e:
                print(f"  [warn] {shard} {type(e).__name__}", flush=True)


def build_config(config, dirs, out, rows_per_shard=100_000):
    odir = Path(out) / "data" / config
    odir.mkdir(parents=True, exist_ok=True)
    buf_t, buf_s, buf_l, buf_p = [], [], [], []
    shard = ntot = 0

    def flush():
        nonlocal shard, buf_t, buf_s, buf_l, buf_p
        if not buf_t:
            return
        tbl = pa.table({"text": buf_t, "source": buf_s, "lang": buf_l, "plang": buf_p})
        pq.write_table(tbl, odir / f"{config}-{shard:05d}.parquet", compression="zstd")
        shard += 1
        buf_t, buf_s, buf_l, buf_p = [], [], [], []

    for t, s, l, p in iter_docs(dirs):
        buf_t.append(t); buf_s.append(s); buf_l.append(l); buf_p.append(p)
        ntot += 1
        if len(buf_t) >= rows_per_shard:
            flush()
        if ntot % 500_000 == 0:
            print(f"  [{config}] {ntot:,} docs → {shard} shards", flush=True)
    flush()
    print(f"[{config}] DONE {ntot:,} docs, {shard} parquet shards", flush=True)
    return ntot, shard


def write_readme(out, configs_meta):
    cfgs = "\n".join(
        f"  - config_name: {c}\n    data_files: data/{c}/*.parquet"
        for c in configs_meta)
    rows = "\n".join(f"| {c} | {m['docs']:,} | {m.get('note','')} |"
                     for c, m in configs_meta.items())
    txt = f"""---
language:
- kk
- ru
- en
license: mit
task_categories:
- text-generation
size_categories:
- 10M<n<100M
tags:
- kazakh
- pretraining
- corpus
- til
pretty_name: Til Corpus (kk/ru/en/code/math, unified)
configs:
{cfgs}
---

# TilQazyna/Til-corpus

Unified pretraining corpus for the **Til** Kazakh foundation-model program. One repo,
one config per domain. Cleaned text (sentence-level salvage for web; whole-doc for
code/math). Replaces the earlier split `Til-corpus-*` repos.

## Configs (cleaned text)

```python
from datasets import load_dataset
kk = load_dataset("TilQazyna/Til-corpus", "kk", split="train")
```

| config | docs | note |
|--------|------|------|
{rows}

Columns: `text`, `source`, `lang`, `plang` (code only).

## Tokenized

Pre-tokenized token streams (MorphoBPE-96K, ctx 8192, `uint32` `.npy`) live under
`tokenized/`: `tokenized/kk/` (~9.6B), `tokenized/mix/` (~12B ru/en/code/math).
Download the folder directly (not a viewer config — token arrays, not rows).
Tokenizer: `tokenizer.json` at repo root (same as `Til-vocab-morphbpe-96k-kkrumix-v1`).

## Provenance

kk = HPLT2/mC4/CulturaX/GlotCC/multidomain + finepdfs(PDF) + KazParC + MADLAD-400 v1.5 + Leipzig.
ru = FineWeb-2 · en = FineWeb-Edu · code = github-code-clean (permissive) · math = OpenWebMath + FineMath.

License: MIT. Part of the Til program.
"""
    Path(out, "README.md").write_text(txt, encoding="utf-8")
    print(f"[readme] written ({len(configs_meta)} configs)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", required=True, help='JSON: {"kk":["dir1","dir2"],"ru":["dir"],...}')
    ap.add_argument("--out", required=True)
    ap.add_argument("--notes", default="{}", help='JSON: {"kk":"...","ru":"..."}')
    a = ap.parse_args()
    cmap = json.loads(a.map)
    notes = json.loads(a.notes)
    meta = {}
    for config, dirs in cmap.items():
        n, sh = build_config(config, dirs, a.out)
        meta[config] = {"docs": n, "shards": sh, "note": notes.get(config, "")}
    write_readme(a.out, meta)
    print("=== build_til_corpus done ===")
    print(json.dumps({c: m["docs"] for c, m in meta.items()}, indent=2))


if __name__ == "__main__":
    main()
