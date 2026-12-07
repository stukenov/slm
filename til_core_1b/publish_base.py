#!/usr/bin/env python3
"""Save tokenizer into model dir, create private HF repo, upload everything."""
import os
from transformers import AutoTokenizer
from huggingface_hub import create_repo, upload_folder

TOKEN = os.environ["HF_TOKEN"]
SRC   = "/data/slm/til_core_1b/model_1b"
TOKID = "stukenov/sozkz-morphbpe-256k-kk-v1"
REPO  = "stukenov/Til-Core-1B"

# 1. bundle tokenizer so the repo is self-contained
tok = AutoTokenizer.from_pretrained(TOKID, token=TOKEN)
tok.save_pretrained(SRC)
print("tokenizer saved", flush=True)

# 2. create repo (private; flip later with update_repo_visibility)
create_repo(REPO, token=TOKEN, private=True, repo_type="model", exist_ok=True)
print("repo ready:", REPO, flush=True)

# 3. upload (skip optimizer-heavy checkpoint dirs)
upload_folder(folder_path=SRC, repo_id=REPO, token=TOKEN,
              ignore_patterns=["checkpoint-*/*", "checkpoint-*"],
              commit_message="Til Core 1B base — 6.26B tokens, 8xH200 FSDP")
print("UPLOAD_DONE https://huggingface.co/" + REPO, flush=True)
