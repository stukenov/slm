#!/usr/bin/env python3
"""exp050 — text normalization (punctuation + capitalization/truecasing) for KK-RU code-switch.

ASR (FastConformer) emits lowercase, unpunctuated text. Dedicated PnC models are
monolingual and break on code-switch, so we use an instruct LLM with a strict
"do not change words" prompt, applied per speaker-turn (keeping [SPEAKER @ t] tags).

Usage: normalize.py <transcript_txt> <out_txt> [model]
  model default: Qwen/Qwen2.5-7B-Instruct  (strong RU + ok KK)
Run in MAIN venv (.venv).
"""
import sys, re, os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT = "Qwen/Qwen2.5-7B-Instruct"
TAG = re.compile(r"(\[SPEAKER_\d+ @ [\d.]+s\])")

SYS = ("You restore punctuation and capitalization in mixed Kazakh-Russian speech "
       "transcripts. STRICT RULES: do NOT translate, add, remove, reorder, or change "
       "any word; keep every Kazakh and Russian word exactly as given; only insert "
       "punctuation (. , ? ! -) and fix capitalization (sentence starts, proper nouns, "
       "the pronoun for self). Output ONLY the corrected text, nothing else.")

def main():
    src, out = sys.argv[1], sys.argv[2]
    model_id = sys.argv[3] if len(sys.argv) > 3 else DEFAULT
    text = open(src, encoding="utf-8").read().strip()

    # split into [tag, speech, tag, speech, ...]
    parts = TAG.split(text)
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="auto")

    def fix(s):
        s = s.strip()
        if not s:
            return ""
        msgs = [{"role": "system", "content": SYS}, {"role": "user", "content": s}]
        inp = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                      return_tensors="pt", return_dict=True).to(model.device)
        with torch.no_grad():
            gen = model.generate(**inp, max_new_tokens=int(len(s.split()) * 3) + 48,
                                 do_sample=False, repetition_penalty=1.05)
        return tok.decode(gen[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    rebuilt = []
    for p in parts:
        if TAG.fullmatch(p):
            rebuilt.append("\n" + p + " ")
        else:
            rebuilt.append(fix(p))
    result = "".join(rebuilt).strip()
    open(out, "w", encoding="utf-8").write(result + "\n")
    print(f"[normalize] {model_id} -> {out}\n")
    print(result[:900])

if __name__ == "__main__":
    main()
