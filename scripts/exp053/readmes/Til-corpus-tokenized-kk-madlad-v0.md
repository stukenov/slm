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
- madlad
- til
pretty_name: Til Kazakh Corpus — MADLAD-400 v1.5 + Leipzig (tokenized 0.40B)
---

# Til-corpus-tokenized-kk-madlad-v0

Tokenized version of `Til-corpus-clean-kk-madlad-v0` (MADLAD-400 v1.5 + Leipzig wiki).

## Stats

- **Tokens:** **0.40B**.
- **Tokenizer:** `Til-vocab-morphbpe-96k-kkrumix-v1` (96K).
- **Format:** `uint32` `.npy` shards, context 8192.

## Loading

```python
import numpy as np, glob
tokens = np.concatenate([np.load(f) for f in sorted(glob.glob("**/*.npy", recursive=True))])
```

## Note

MADLAD-400 v1.5 (CC-derived, partial overlap with base CC; cross-dedup deferred to GPU) + Leipzig Wikipedia (300k sentences). Blend with the base 8.4B + extras (0.83B) → real kk ≈ 9.6B.

License: MIT. Part of the Til program.
