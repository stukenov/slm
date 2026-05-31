#!/usr/bin/env python3
"""exp050 summarization — ISSAI/Inception Sherkala-8B-Chat (KK+RU).

Takes a (optionally speaker-labeled) transcript and produces an abstractive summary.
Usage: summarize.py <transcript_txt_or_json> <out_txt> [lang=ru|kk] [model]
Run in MAIN venv (.venv). Needs HF token + accepted gate for gated models.
"""
import sys, json, os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_MODEL = "Qwen/Qwen2.5-7B-Instruct"   # strong RU+KK; alt: inceptionai/Llama-3.1-Sherkala-8B-Chat

def load_transcript(path):
    if path.endswith(".json"):
        d = json.load(open(path))
        if isinstance(d, dict) and "segments" in d:
            # speaker-labeled segments if present, else plain text
            lines = []
            for s in d["segments"]:
                spk = s.get("speaker", "")
                pre = f"[{spk}] " if spk else ""
                lines.append(pre + s.get("text", "").strip())
            return "\n".join(lines) or d.get("text", "")
        return d.get("text", "")
    return open(path, encoding="utf-8").read()

def main():
    src, out = sys.argv[1], sys.argv[2]
    lang = sys.argv[3] if len(sys.argv) > 3 else "ru"
    model_id = sys.argv[4] if len(sys.argv) > 4 else DEFAULT_MODEL
    transcript = load_transcript(src).strip()

    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, device_map="auto")

    lang_name = {"ru": "русском", "kk": "қазақ"}.get(lang, "русском")
    sys_msg = ("You are a precise meeting/podcast summarizer for mixed Kazakh-Russian "
               "speech. Preserve who said what when speakers are labeled.")
    user_msg = (f"Ниже транскрипт казахско-русского подкаста (возможен code-switching).\n\n"
                f"{transcript}\n\n"
                f"Сделай краткое содержательное саммари на {lang_name} языке: 1) о чём выпуск "
                f"(3-5 предложений), 2) ключевые тезисы списком, 3) кто участники если видно по ролям.")
    msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]
    inputs = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                     return_tensors="pt", return_dict=True).to(model.device)
    with torch.no_grad():
        gen = model.generate(**inputs, max_new_tokens=700, do_sample=False)
    summary = tok.decode(gen[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    open(out, "w", encoding="utf-8").write(summary)
    print(f"[sherkala] summary -> {out}\n")
    print(summary)

if __name__ == "__main__":
    main()
