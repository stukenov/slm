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
- cleaned
- deduplicated
- til
pretty_name: Til Cleaned+Deduped Kazakh Corpus (multi-source)
---

# Til-corpus-dedup-multi-v1

Cleaned and deduplicated Kazakh corpus for the **Til** foundation-model program. Sentence-level salvage + exact-hash dedup of `Til-corpus-raw-kk-multi-v1`.

## Stats

- **Documents:** 28.76M kept (29.6M in, 748k exact dups removed).
- **Size:** ~5.2 GB.
- **Fields:** `text` (original) + `text_clean` (cleaned).

## Cleaning strategy (quality directive)

Kazakh text is scarce, so cleaning is **conservative and sentence-level**: drop bad sentences, keep the document (no whole-doc drops). Exact-hash dedup on normalized text. Parallelized per shard (`scripts/exp055/clean_par.py`).

## Sources

HPLT 2.0, GlotCC, CulturaX, mC4, multidomain-kazakh + news/legal/books/wiki (via `Til-corpus-raw-kk-multi-v1`).

## Pipeline position

`raw → clean (this) → tokenize (Til-corpus-tokenized-multi-morphbpe96k-mvp100b-v1)`.

## Note

Cross-source CC overlap is reduced by exact-hash dedup, not fuzzy/minhash — some near-duplicates remain. License: MIT. Part of the Til program.
