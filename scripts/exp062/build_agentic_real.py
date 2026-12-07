#!/usr/bin/env python3
"""exp062 — build the agentic/thinking/diff/md slice from REAL datasets (not synthetic).

Streams permissive datasets that carry the structures we want the tokenizer to learn:
tool-call JSON, reasoning <think> traces, code diffs, markdown. Writes agentic_real.txt.

  python3 build_agentic_real.py --out /root/til/exp062/agentic_real.txt --gb 2.4
"""
import argparse, json, os
from pathlib import Path
from datasets import load_dataset

# (repo, config, split, kind) — kind picks the extractor
SOURCES = [
    ("glaiveai/glaive-function-calling-v2", None, "train", "chat"),
    ("NousResearch/hermes-function-calling-v1", "func_calling", "train", "conv"),
    ("TilQazyna/KazToolCall-30k", None, "train", "raw"),
    ("open-thoughts/OpenThoughts-114k", None, "train", "conv"),
    ("cognitivecomputations/dolphin-r1", "reasoning-deepseek", "train", "raw"),
    ("bigcode/commitpackft", "python", "train", "commit"),
    ("HuggingFaceTB/cosmopedia", "web_samples_v2", "train", "text"),
]


def extract(kind, ex):
    if kind == "raw":
        return json.dumps(ex, ensure_ascii=False)
    if kind == "text":
        return ex.get("text") or ex.get("content") or ""
    if kind == "chat":
        return (ex.get("system") or "") + "\n" + (ex.get("chat") or ex.get("completion") or "")
    if kind == "conv":
        c = ex.get("conversations") or ex.get("messages") or ex.get("conversation")
        if isinstance(c, list):
            return "\n".join(json.dumps(m, ensure_ascii=False) if isinstance(m, dict) else str(m) for m in c)
        return json.dumps(ex, ensure_ascii=False)
    if kind == "commit":
        msg = ex.get("message", "")
        old = ex.get("old_contents", "") or ""
        new = ex.get("new_contents", "") or ""
        return f"commit: {msg}\n--- old\n{old[:1500]}\n+++ new\n{new[:1500]}"
    return json.dumps(ex, ensure_ascii=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/root/til/exp062/agentic_real.txt")
    ap.add_argument("--gb", type=float, default=2.4)
    a = ap.parse_args()
    tok = os.environ.get("HF_TOKEN")
    budget = a.gb * 1e9
    per = budget / len(SOURCES)
    wrote = 0
    with open(a.out, "w", encoding="utf-8") as w:
        for repo, cfg, split, kind in SOURCES:
            sw = 0
            try:
                ds = load_dataset(repo, cfg, split=split, streaming=True, token=tok) if cfg \
                    else load_dataset(repo, split=split, streaming=True, token=tok)
                for ex in ds:
                    t = extract(kind, ex)
                    if not t or not t.strip():
                        continue
                    w.write(t.replace("\x00", "") + "\n")
                    sw += len(t); wrote += len(t)
                    if sw >= per:
                        break
                print(f"[agentic] {repo}: {sw/1e9:.3f} GB", flush=True)
            except Exception as e:
                print(f"[agentic] {repo} SKIP {type(e).__name__} {str(e)[:50]}", flush=True)
    print(f"=== agentic_real {wrote/1e9:.2f} GB → {a.out} ===")


if __name__ == "__main__":
    main()
