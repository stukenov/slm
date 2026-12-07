---
language:
- kk
license: mit
task_categories:
- text-generation
size_categories:
- 1M<n<10M
tags:
- kazakh
- pretraining
- corpus
- cleaned
- til
pretty_name: Til Extra Kazakh Corpus — cleaned (finepdfs/cc100/glot500/kazparc)
---

# Til-corpus-clean-kk-extra-v0

Extra Kazakh text gathered from non-obvious sources for the **Til** program, cleaned (sentence-level salvage). Adds genuinely new kk on top of the 8.4B base corpus.

## Stats

- **Documents:** 8.81M kept (cleaned).
- **Fields:** `text_clean`. `jsonl.gz` shards by block.

## Sources

| Block | Source | Note |
|-------|--------|------|
| books | **finepdfs** `kaz_Cyrl` (HuggingFaceFW/finepdfs) | PDF books / legal / education — **non-CC, highest unique value** (~77k docs) |
| web | **issai/kazparc** | KazParC parallel — Kazakh side (~351k) |
| web | statmt/cc100 kk | CC (partial overlap with base CC) |
| web | cis-lmu/Glot500 `kaz_Cyrl` | CC compilation (partial overlap) |
| leipzig | Leipzig `kaz_wikipedia_2021_300K` | 300k sentences (Wikipedia) |

## Net-new

finepdfs + kazparc are largely non-CC → genuinely new. cc100 / glot500 overlap the base CC partially (precise cross-dedup deferred — single-process too slow; planned on GPU).

## Cleaning

Conservative sentence-level salvage (kk scarce → keep documents, drop bad sentences). `scripts/exp055/clean_par.py`.

Tokenized version: `Til-corpus-tokenized-kk-extra-v0` (0.83B). License: MIT. Part of the Til program.
