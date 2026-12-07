#!/usr/bin/env python3
"""exp055 — Til Core 1B pretraining on the deduped morphbpe-256k corpus.

8×H200, FSDP full-shard, bf16. Reads pre-tokenized 2048-block parquet
(column `input_ids`) from data/tok_1b/train via memory-mapped HF datasets.
Llama-style decoder, tied embeddings (256k vocab → tying keeps it ~1.25B).

Smoke test (1 GPU, 3 steps):  SMOKE=1 torchrun --nproc_per_node=1 train_1b.py
Full run:                     torchrun --nproc_per_node=8 train_1b.py
"""
import glob, os
import torch
from datasets import load_dataset
from transformers import (LlamaConfig, LlamaForCausalLM, Trainer,
                          TrainingArguments, AutoTokenizer)

TOK   = "stukenov/sozkz-morphbpe-256k-kk-v1"
DATA  = "/data/slm/til_core_1b/data/tok_1b"
OUT   = "/data/slm/til_core_1b/model_1b"
BLOCK = 2048
SMOKE = os.environ.get("SMOKE") == "1"

def build_model(vocab):
    cfg = LlamaConfig(
        vocab_size=vocab, hidden_size=2048, intermediate_size=5632,
        num_hidden_layers=16, num_attention_heads=32, num_key_value_heads=8,
        max_position_embeddings=BLOCK, rms_norm_eps=1e-5, rope_theta=10000.0,
        tie_word_embeddings=True, attn_implementation="sdpa",
        bos_token_id=2, eos_token_id=0, pad_token_id=1,
    )
    return LlamaForCausalLM(cfg)

def main():
    rank = int(os.environ.get("RANK", 0))
    files = sorted(glob.glob(os.path.join(DATA, "train", "*.parquet")))
    assert files, f"no tokenized shards in {DATA}/train"
    if SMOKE: files = files[:1]
    tok = AutoTokenizer.from_pretrained(TOK)
    model = build_model(len(tok))
    if rank == 0:
        n = sum(p.numel() for p in model.parameters())
        print(f"[1B] params={n/1e9:.3f}B  shards={len(files)}  smoke={SMOKE}", flush=True)

    # memory-mapped arrow dataset (shared across ranks, no per-rank RAM blowup)
    ds = load_dataset("parquet", data_files=files, split="train")
    ds = ds.with_format("torch", columns=["input_ids"])
    if rank == 0:
        print(f"[1B] train_blocks={len(ds)}  tokens={len(ds)*BLOCK/1e9:.2f}B", flush=True)

    def collate(b):
        x = torch.stack([r["input_ids"].long() for r in b])
        return {"input_ids": x, "labels": x.clone()}

    common = dict(
        output_dir=OUT, per_device_train_batch_size=16,
        gradient_accumulation_steps=4, learning_rate=3e-4, weight_decay=0.1,
        warmup_steps=200, lr_scheduler_type="cosine",
        adam_beta1=0.9, adam_beta2=0.95, max_grad_norm=1.0,
        bf16=True, logging_steps=(1 if SMOKE else 10),
        save_steps=500, save_total_limit=3, dataloader_num_workers=0,
        report_to=[], gradient_checkpointing=True,
    )
    max_steps = int(os.environ.get("MAX_STEPS", "-1"))
    if SMOKE:
        args = TrainingArguments(max_steps=3, **common)
    else:
        extra = {"max_steps": max_steps} if max_steps > 0 else {"num_train_epochs": 1}
        args = TrainingArguments(
            fsdp="full_shard auto_wrap",
            fsdp_config={"transformer_layer_cls_to_wrap": ["LlamaDecoderLayer"]},
            **extra, **common)

    tr = Trainer(model=model, args=args, train_dataset=ds, data_collator=collate)
    tr.train()
    if not SMOKE:
        tr.save_model(OUT)
    if rank == 0:
        print("SMOKE_OK" if SMOKE else "TRAIN_1B_DONE", flush=True)

if __name__ == "__main__":
    main()
