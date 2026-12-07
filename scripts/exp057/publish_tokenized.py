#!/usr/bin/env python3
"""exp057 — publish the packed tokenized KK corpus (v0) to TilQazyna."""
from huggingface_hub import HfApi

REPO = "TilQazyna/Til-corpus-tokenized-multi-morphbpe96k-mvp100b-v1"
LOCAL = "/root/til/exp057_tok_kk"
README = """---
license: mit
language:
- kk
tags:
- tokenized
- pretokenized
- kazakh
- morphbpe
---
# Til-corpus-tokenized-multi-morphbpe96k-mvp100b-v1 (v0, KK)

Pre-tokenized Kazakh corpus packed into 8192-token sequences (uint32 `.npy`), tokenized
with `TilQazyna/Til-vocab-morphbpe-96k-kkrumix-v1` (exp056). Part of **Til-MVP-1.1B** (exp057).

## v0 scope (honest)
~175M tokens packed from **GlotCC-kk + Kazakh-Literature + KK-news** (cleaned/deduped, exp055).
The large **HPLT-kk** shard (~2B tokens) is **not packed here**: the single-process packer was
memory-bound (held the whole shard as Python lists). The **full cleaned KK text is published** at
`TilQazyna/Til-corpus-dedup-multi-v1` — repack it downstream with a chunked/streaming packer.
ru/en/code/math fold in as exp054 collection completes.

## Format
`{block}/{name}.npy` — uint32 arrays, shape (n_seqs, 8192). EOS id = 2. Special ids pad0/bos1/eos2/unk3.

## Related
- Tokenizer: `TilQazyna/Til-vocab-morphbpe-96k-kkrumix-v1`
- Cleaned text: `TilQazyna/Til-corpus-dedup-multi-v1`
- Model (off-site pretrain): `TilQazyna/Til-core-llama-1b1-kkrumix-base-v1`
"""

api = HfApi()
api.create_repo(REPO, repo_type="dataset", exist_ok=True)
api.upload_folder(folder_path=LOCAL, repo_id=REPO, repo_type="dataset", allow_patterns=["*.npy", "*.json"])
api.upload_file(path_or_fileobj=README.encode("utf-8"), path_in_repo="README.md", repo_id=REPO, repo_type="dataset")
print("PUBLISHED https://huggingface.co/datasets/" + REPO)
