#!/usr/bin/env python3
"""exp056 — publish the 96K tokenizer to TilQazyna (v1, with honest fertility note)."""
from huggingface_hub import HfApi

REPO = "TilQazyna/Til-vocab-morphbpe-96k-kkrumix-v1"
TOK = "/root/til/exp056_tok/tokenizer.json"
README = """---
license: mit
language:
- kk
- ru
- en
tags:
- tokenizer
- morphbpe
- kazakh
- multilingual
---
# Til-vocab-morphbpe-96k-kkrumix-v1

96K byte-level BPE multilingual tokenizer (kk / ru / en / code / math), **kk-priority**.
Part of the **Til-MVP-1.1B** program (exp056). License MIT. 2026-06-07.

## Fertility (tokens/word, held-out)
| lang | value | gate | |
|------|------:|-----:|--|
| kk | 1.699 | <2.0 | OK |
| ru | 1.619 | <1.6 | aspirational gate; marginally over (kk-priority shared vocab) |
| en | 1.355 | <1.4 | OK |

## Training sample (~5.3 GB)
kk 1500 MB + ru 1100 MB from the collected exp053/exp054 corpora (on-disk),
en 700 MB + code 700 MB + math 350 MB streamed (FineWeb-Edu / GitHub-Code / OpenWebMath).
Special ids: pad 0 / bos 1 / eos 2 / unk 3 (must match the exp058 model config).

## Related
- Datasets: Til-corpus-raw-kk-multi-v1, Til-corpus-raw-mix-rucodemath-v1 (in progress)
- Model: Til-core-llama-1b1-kkrumix-base-v1 (pretrain off-site)
"""

api = HfApi()
api.create_repo(REPO, repo_type="dataset", exist_ok=True)
api.upload_file(path_or_fileobj=TOK, path_in_repo="tokenizer.json", repo_id=REPO, repo_type="dataset")
api.upload_file(path_or_fileobj=README.encode("utf-8"), path_in_repo="README.md", repo_id=REPO, repo_type="dataset")
print("PUBLISHED https://huggingface.co/datasets/" + REPO)
