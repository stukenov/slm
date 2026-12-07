#!/usr/bin/env python3
"""exp056 — SFT Til Core 1B base -> 1B-Instruct (ChatML, assistant-only loss).

8×H200 FSDP, launched via run8.sh (NCCL_IB_DISABLE=1). Reads native-kk
self-instruct pairs (data/sft_kk/raw.jsonl). Adds ChatML special tokens,
masks loss on prompt tokens.
"""
import os
import torch
from torch.utils.data import Dataset
from datasets import load_dataset
from transformers import (AutoTokenizer, AutoModelForCausalLM, Trainer,
                          TrainingArguments)

BASE = "/data/slm/til_core_1b/model_1b"
SFT_DATASET = "AmanMussa/kazakh-instruction-v2"   # Alpaca-style native kk, 52k
OUT  = "/data/slm/til_core_1b/model_1b_instruct"
MAXLEN = 2048
CHATML = ("{% for m in messages %}{{'<|im_start|>' + m['role'] + '\n' + m['content'] + '<|im_end|>\n'}}"
          "{% endfor %}{% if add_generation_prompt %}{{'<|im_start|>assistant\n'}}{% endif %}")

def load_tok():
    tok = AutoTokenizer.from_pretrained(BASE)
    add = [t for t in ["<|im_start|>", "<|im_end|>"] if t not in tok.get_vocab()]
    if add:
        tok.add_special_tokens({"additional_special_tokens": add})
    tok.chat_template = CHATML
    return tok

class SFTDS(Dataset):
    def __init__(self, tok, ds):
        self.tok = tok; self.rows = []
        for r in ds:
            instr = (r.get("instruction") or "").strip()
            inp = (r.get("input") or "").strip()
            out = (r.get("output") or "").strip()
            if not instr or not out: continue
            user = instr if not inp else f"{instr}\n\n{inp}"
            msgs = [{"role": "user", "content": user},
                    {"role": "assistant", "content": out}]
            prompt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
            full = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            pids = tok(prompt, add_special_tokens=False)["input_ids"]
            fids = tok(full, add_special_tokens=False)["input_ids"][:MAXLEN]
            if len(fids) <= len(pids): continue
            labels = [-100] * len(pids) + fids[len(pids):]
            self.rows.append((fids, labels[:len(fids)]))
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        ids, lab = self.rows[i]
        return {"input_ids": ids, "labels": lab}

def main():
    rank = int(os.environ.get("RANK", 0))
    tok = load_tok()
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16)
    if len(tok) != model.config.vocab_size:
        model.resize_token_embeddings(len(tok))
    model.config.eos_token_id = tok.convert_tokens_to_ids("<|im_end|>")
    raw = load_dataset(SFT_DATASET, split="train")
    ds = SFTDS(tok, raw)
    if rank == 0:
        print(f"[SFT] base={BASE} dataset={SFT_DATASET} pairs={len(ds)} vocab={len(tok)}", flush=True)

    pad = tok.pad_token_id or 1
    def collate(b):
        mx = max(len(x["input_ids"]) for x in b)
        ii, ll, am = [], [], []
        for x in b:
            n = mx - len(x["input_ids"])
            ii.append(x["input_ids"] + [pad] * n)
            ll.append(x["labels"] + [-100] * n)
            am.append([1] * len(x["input_ids"]) + [0] * n)
        return {"input_ids": torch.tensor(ii), "labels": torch.tensor(ll),
                "attention_mask": torch.tensor(am)}

    args = TrainingArguments(
        output_dir=OUT, per_device_train_batch_size=8, gradient_accumulation_steps=2,
        num_train_epochs=3, learning_rate=1e-5, weight_decay=0.0,
        warmup_steps=50, lr_scheduler_type="cosine", max_grad_norm=1.0,
        bf16=True, logging_steps=10, save_strategy="epoch", save_total_limit=2,
        dataloader_num_workers=0, report_to=[], gradient_checkpointing=True,
        fsdp="full_shard auto_wrap",
        fsdp_config={"transformer_layer_cls_to_wrap": ["LlamaDecoderLayer"]},
    )
    tr = Trainer(model=model, args=args, train_dataset=ds, data_collator=collate)
    tr.train()
    tr.save_model(OUT); tok.save_pretrained(OUT)
    if rank == 0: print("SFT_1B_DONE", flush=True)

if __name__ == "__main__":
    main()
