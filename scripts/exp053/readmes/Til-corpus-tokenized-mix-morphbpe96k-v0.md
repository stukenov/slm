---
language:
- ru
- en
license: mit
task_categories:
- text-generation
size_categories:
- 10B<n<100B
tags:
- pretraining
- tokenized
- multilingual
- code
- math
- til
pretty_name: Til Tokenized Mix Corpus 12B (ru/en/code/math, MorphoBPE-96K)
---

# Til-corpus-tokenized-mix-morphbpe96k-v0

Tokenized non-Kazakh mix (Russian / English / code / math) for the **Til** foundation-model program. Provides the ru/en/code/math share of the pretraining blend so Kazakh can stay the priority without starving cross-lingual + reasoning ability.

## Stats

- **Tokens:** ~**12B**.
- **Composition:** ru + en (FineWeb-Edu / wiki) + code + math (collected via `scripts/exp053/sources_mix.yaml`, `sources_encodemath.yaml`).
- **Tokenizer:** `Til-vocab-morphbpe-96k-kkrumix-v1` (96K).
- **Format:** `uint32` `.npy` shards, context 8192.

## Intended use

Blend with the Kazakh stream at train time. Target mix kk45 / ru18 / en15 / code15 / math7 — upsample ru, downsample math as needed (this repo over-collected ru and math relative to target).

## Companion

Kazakh stream: `Til-corpus-tokenized-multi-morphbpe96k-mvp100b-v1` (8.4B) + extras.

License: MIT. Part of the Til program.
