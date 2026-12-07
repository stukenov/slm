---
language:
- kk
license: mit
task_categories:
- text-generation
size_categories:
- 1B<n<10B
tags:
- kazakh
- pretraining
- tokenized
- til
pretty_name: Til Tokenized Kazakh Corpus 8.4B (MorphoBPE-96K)
---

# Til-corpus-tokenized-multi-morphbpe96k-mvp100b-v1

Tokenized Kazakh pretraining corpus for the **Til** foundation-model program. The main kk token stream.

## Stats

- **Tokens:** **8.40B**.
- **Breakdown:** HPLT 2.0 1.93B + mC4 2.13B + CulturaX 2.10B + multidomain 2.07B + GlotCC 0.17B.
- **Tokenizer:** `Til-vocab-morphbpe-96k-kkrumix-v1` (96K MorphoBPE).
- **Context length:** 8192.
- **Format:** `uint32` `.npy` shards (packed sequences). Chunked writer (`scripts/exp057/pack_par.py`).

## Loading

```python
import numpy as np, glob
arrs = [np.load(f) for f in sorted(glob.glob("**/*.npy", recursive=True))]
tokens = np.concatenate(arrs)  # uint32 token ids, reshape to (-1, 8192)
```

## Source

Packed from `Til-corpus-dedup-multi-v1` (28.76M cleaned docs).

## Companion corpora

Mix (ru/en/code/math): `Til-corpus-tokenized-mix-morphbpe96k-v0` (12B). Extra kk: `Til-corpus-tokenized-kk-extra-v0` (0.83B), `Til-corpus-tokenized-kk-madlad-v0` (0.40B). Total real kk ≈ 9.6B.

## Note

Open natural Kazakh text is scarce (~8-10B ceiling). For a 1.1B model, plan multi-epoch (3-4×) or augment with synthetic/translation. License: MIT. Part of the Til program.
