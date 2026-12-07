#!/usr/bin/env python3
"""Sample generations from the Til Core 1B base model (morphbpe-256k)."""
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL = "/data/slm/til_core_1b/model_1b"
TOK   = "stukenov/sozkz-morphbpe-256k-kk-v1"
PROMPTS = [
    "Қазақстан Республикасы — ",
    "Абай Құнанбаев қазақ халқының ",
    "Бүгінгі ауа райы ",
    "Жасанды интеллект дегеніміз ",
    "Алматы қаласы ",
    "Менің Отаным ",
]

def main():
    tok = AutoTokenizer.from_pretrained(TOK)
    m = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).cuda().eval()
    for p in PROMPTS:
        ids = tok(p, return_tensors="pt").input_ids.cuda()
        with torch.no_grad():
            g = m.generate(ids, max_new_tokens=50, do_sample=True, temperature=0.8,
                           top_p=0.95, repetition_penalty=1.2, eos_token_id=tok.eos_token_id)
        txt = tok.decode(g[0][ids.shape[1]:], skip_special_tokens=True)
        print("PROMPT: " + p, flush=True)
        print("GEN:    " + txt.replace("\n", " ").strip(), flush=True)
        print("-" * 70, flush=True)

if __name__ == "__main__":
    main()
