---
language:
- kk
license: mit
task_categories:
- text-generation
size_categories:
- 100M<n<1B
tags:
- kazakh
- pretraining
- tokenized
- til
pretty_name: Til Extra Kazakh Corpus — tokenized 0.83B (MorphoBPE-96K)
---

# Til-corpus-tokenized-kk-extra-v0

Tokenized version of the Til "extra" Kazakh corpus (`Til-corpus-clean-kk-extra-v0`).

## Stats

- **Tokens:** **0.83B**.
- **Breakdown:** finepdfs PDF **562.9M** (books/legal/edu, non-CC) + cc100 131M + glot500 130M + kazparc 9.7M.
- **Tokenizer:** `Til-vocab-morphbpe-96k-kkrumix-v1` (96K).
- **Format:** `uint32` `.npy` shards, context 8192. `scripts/exp057/pack_par.py`.

## Loading

```python
import numpy as np, glob
tokens = np.concatenate([np.load(f) for f in sorted(glob.glob("**/*.npy", recursive=True))])
```

## Note

finepdfs is the high-value unique add (PDF books/legal/education, non-CC). cc100/glot500 partially overlap base CC (cross-dedup deferred to GPU). Blend with `Til-corpus-tokenized-multi-morphbpe96k-mvp100b-v1` (8.4B) + `Til-corpus-tokenized-kk-madlad-v0` (0.40B) → real kk ≈ 9.6B.

License: MIT. Part of the Til program.
