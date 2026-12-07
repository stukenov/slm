---
language:
- kk
license: mit
task_categories:
- text-generation
size_categories:
- 100K<n<1M
tags:
- kazakh
- pretraining
- corpus
- cleaned
- madlad
- til
pretty_name: Til Kazakh Corpus — MADLAD-400 v1.5 + Leipzig (cleaned)
---

# Til-corpus-clean-kk-madlad-v0

Kazakh text from **MADLAD-400 (v1.5)** plus **Leipzig** Wikipedia, cleaned for the **Til** program.

## Stats

- **Documents:** ~699k kept (cleaned).
- **Fields:** `text_clean`, `jsonl.gz` by block.

## Sources

| Block | Source | Note |
|-------|--------|------|
| madlad | **allenai/MADLAD-400** `kk`, `data-v1p5` clean | official v1.5 cleaned/deduped doc shards (1101 shards) |
| leipzig | Leipzig `kaz_wikipedia_2021_300K` | 300k sentences |

MADLAD-400 access is open (`gated=False`); downloaded directly via `hf download ... --include "*/kk/*clean*"` (bypasses the slow streaming loader). v1.5 chosen over the older v1 monolith.

## Cleaning

Sentence-level salvage (`scripts/exp055/clean_par.py`).

## Note

MADLAD is CC-derived → partial overlap with base CC; precise cross-dedup deferred (GPU). Tokenized: `Til-corpus-tokenized-kk-madlad-v0` (0.40B). License: MIT. Part of the Til program.
