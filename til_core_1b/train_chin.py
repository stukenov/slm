#!/usr/bin/env python3
"""exp058 — Chinchilla-optimal SMALL base (~310M) on the 6.26B-token corpus.

Tests the data/under-training hypothesis: 6.26B tokens / 20 ≈ 313M params is
Chinchilla-optimal (vs the 1B base trained at only ~5 tok/param). Same
morphbpe-256k tokenizer, tied embeddings (embedding dominates at this size).
8×H200 FSDP via run8.sh (NCCL_IB_DISABLE=1).
"""
import glob, os
import torch
from datasets import load_dataset
from transformers import (LlamaConfig, LlamaForCausalLM, Trainer,
                          TrainingArguments, AutoTokenizer)

TOK   = "stukenov/sozkz-morphbpe-256k-kk-v1"
DATA  = "/data/slm/til_core_1b/data/tok_1b"
OUT   = "/data/slm/til_core_1b/model_320m_chin"
BLOCK = 2048
SMOKE = os.environ.get("SMOKE") == "1"

def build_model(vocab):
    cfg = LlamaConfig(
        vocab_size=vocab, hidden_size=768, intermediate_size=2048,
        num_hidden_layers=18, num_attention_heads=12, num_key_value_heads=4,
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
        ne = n - model.model.embed_tokens.weight.numel()
        print(f"[CHIN] params={n/1e6:.1f}M (non-embed {ne/1e6:.1f}M)  shards={len(files)}  smoke={SMOKE}", flush=True)

    ds = load_dataset("parquet", data_files=files, split="train")
    ds = ds.with_format("torch", columns=["input_ids"])
    if rank == 0:
        tok_per_param = len(ds)*BLOCK / sum(p.numel() for p in model.parameters())
        print(f"[CHIN] train_blocks={len(ds)}  tokens={len(ds)*BLOCK/1e9:.2f}B  tok/param={tok_per_param:.1f}", flush=True)

    def collate(b):
        x = torch.stack([r["input_ids"].long() for r in b])
        return {"input_ids": x, "labels": x.clone()}

    max_steps = int(os.environ.get("MAX_STEPS", "-1"))
    common = dict(
        output_dir=OUT, per_device_train_batch_size=32,
        gradient_accumulation_steps=2, learning_rate=4e-4, weight_decay=0.1,
        warmup_steps=200, lr_scheduler_type="cosine",
        adam_beta1=0.9, adam_beta2=0.95, max_grad_norm=1.0,
        bf16=True, logging_steps=(1 if SMOKE else 10),
        save_steps=500, save_total_limit=2, dataloader_num_workers=0,
        report_to=[], gradient_checkpointing=True,
    )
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
        print("SMOKE_OK" if SMOKE else "TRAIN_CHIN_DONE", flush=True)

if __name__ == "__main__":
    main()
