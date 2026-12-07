#!/usr/bin/env python3
"""Chat generations from Til Core 1B Instruct (ChatML)."""
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

M = "/data/slm/til_core_1b/model_1b_instruct"
Q = [
    "Қазақстанның астанасы қай қала және ол туралы қысқаша айт.",
    "Жасанды интеллект дегеніміз не?",
    "Денсаулықты сақтаудың үш кеңесін айт.",
    "Көктем туралы қысқа өлең жаз.",
    "Судың қайнау температурасы неше градус?",
]

def main():
    tok = AutoTokenizer.from_pretrained(M)
    m = AutoModelForCausalLM.from_pretrained(M, dtype=torch.bfloat16).cuda().eval()
    eos = tok.convert_tokens_to_ids("<|im_end|>")
    for q in Q:
        msg = [{"role": "user", "content": q}]
        p = tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        ids = tok(p, add_special_tokens=False, return_tensors="pt").input_ids.cuda()
        with torch.no_grad():
            g = m.generate(ids, max_new_tokens=160, do_sample=True, temperature=0.7,
                           top_p=0.9, repetition_penalty=1.2, eos_token_id=eos,
                           pad_token_id=tok.pad_token_id or 1)
        out = tok.decode(g[0][ids.shape[1]:], skip_special_tokens=True).strip()
        print("Q: " + q, flush=True)
        print("A: " + out.replace("\n", " ").strip()[:300], flush=True)
        print("-" * 70, flush=True)

if __name__ == "__main__":
    main()
