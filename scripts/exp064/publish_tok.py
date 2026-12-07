#!/usr/bin/env python3
"""exp064 — assemble the HF repo folder for a tokenizer and optionally upload it.

The HF token is read from stdin, so it never lands on the runner's disk:

  ssh qa-r5 'docker run -i ... python publish_tok.py --push' < ~/.cache/huggingface/token
"""
import argparse, shutil, sys
from pathlib import Path

from transformers import PreTrainedTokenizerFast

HERE = Path(__file__).parent
SCRIPTS = ["langs.py", "build_sample.py", "train_tok.py", "truncate_tok.py", "eval_tok.py",
           "prepare_eval.py", "stress.txt", "eval_manifest.json"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok", default="/work/outputs/tok/bpe128k_f0.25")
    ap.add_argument("--out", default="/work/outputs/hf/ortaq-vocab-bpe-128k-turkic-base-v0.1")
    ap.add_argument("--repo", default="stukenov/ortaq-vocab-bpe-128k-turkic-base-v0.1")
    ap.add_argument("--push", action="store_true")
    a = ap.parse_args()

    out = Path(a.out)
    tok = PreTrainedTokenizerFast(tokenizer_file=str(Path(a.tok) / "tokenizer.json"),
                                  bos_token="<s>", eos_token="</s>", unk_token="<unk>",
                                  pad_token="<pad>", mask_token="<mask>")
    tok.save_pretrained(out)
    shutil.copy(HERE / "hf_card" / "README.md", out / "README.md")
    (out / "scripts").mkdir(exist_ok=True)
    for name in SCRIPTS:
        shutil.copy(HERE / name, out / "scripts" / name)
    print("folder:", sorted(p.name for p in out.iterdir()))

    if a.push:
        from huggingface_hub import HfApi
        api = HfApi(token=sys.stdin.read().strip())
        api.create_repo(a.repo, repo_type="model", exist_ok=True)
        info = api.upload_folder(repo_id=a.repo, folder_path=str(out),
                                 commit_message="Ortaq tokenizer 128K v0.1")
        print("pushed:", info)


if __name__ == "__main__":
    main()
