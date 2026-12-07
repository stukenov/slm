---
language:
- kk
license: mit
task_categories:
- text-generation
size_categories:
- 10M<n<100M
tags:
- kazakh
- pretraining
- corpus
- raw
- til
pretty_name: Til Raw Kazakh Corpus (multi-source)
---

# Til-corpus-raw-kk-multi-v1

Raw (pre-cleaning) Kazakh text corpus for the **Til** foundation-model program — the multi-source HF collection before sentence-level cleaning and dedup.

## Sources

Streaming HF collection (`scripts/exp053/collect_kk.py`): HPLT 2.0 `kaz_Cyrl`, GlotCC `kaz-Cyrl`, CulturaX kk, mC4 kk, multidomain-kazakh + news / legal / books / wiki / dialog.

## Format

`jsonl.gz` shards. One JSON object per line with `text` plus source metadata (`lang`, `source`, block). Resumable per-source state under `_state/`.

## Pipeline position

`raw (this) → clean (Til-corpus-dedup-multi-v1) → tokenize (Til-corpus-tokenized-multi-morphbpe96k-mvp100b-v1)`.

## Caveats

Raw text — contains noise, boilerplate, near-duplicates. Use the cleaned/deduped corpus for training; this repo is for reproducibility and re-processing.

License: MIT. Part of the Til program.
