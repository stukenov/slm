"""Quick evaluation of base model candidates for Kazakh SLM.

Tests tokenizer fertility and perplexity (BPB) on FLORES-200 Kazakh.
Runs on CPU/MPS for small models.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from transformers import AutoModelForCausalLM, AutoTokenizer

CANDIDATES = {
    # --- Already used in project ---
    "SozKZ-50K": {"tokenizer": "saken-tukenov/sozkz-core-gpt2-50k-kk-base-v1", "model": None},
    "Qwen2.5-0.5B": {"tokenizer": "Qwen/Qwen2.5-0.5B", "model": "Qwen/Qwen2.5-0.5B"},
    "Qwen3-0.6B": {"tokenizer": "Qwen/Qwen3-0.6B", "model": "Qwen/Qwen3-0.6B"},
    "Llama-3.2-1B": {"tokenizer": "meta-llama/Llama-3.2-1B", "model": "meta-llama/Llama-3.2-1B"},

    # --- New candidates ---
    "SmolLM2-135M": {"tokenizer": "HuggingFaceTB/SmolLM2-135M", "model": "HuggingFaceTB/SmolLM2-135M"},
    "SmolLM2-360M": {"tokenizer": "HuggingFaceTB/SmolLM2-360M", "model": "HuggingFaceTB/SmolLM2-360M"},
    "SmolLM2-1.7B": {"tokenizer": "HuggingFaceTB/SmolLM2-1.7B", "model": "HuggingFaceTB/SmolLM2-1.7B"},
    "Gemma2-2B": {"tokenizer": "google/gemma-2-2b", "model": "google/gemma-2-2b"},
    "Gemma3-1B": {"tokenizer": "google/gemma-3-1b-pt", "model": "google/gemma-3-1b-pt"},
    "OLMo2-1B": {"tokenizer": "allenai/OLMo-2-0425-1B", "model": "allenai/OLMo-2-0425-1B"},
    "Falcon3-1B": {"tokenizer": "tiiuae/Falcon3-1B-Base", "model": "tiiuae/Falcon3-1B-Base"},
    "RWKV7-0.1B": {"tokenizer": "RWKV/rwkv-7-world-0.1b", "model": None},
    "RWKV7-0.4B": {"tokenizer": "RWKV/rwkv-7-world-0.4b", "model": None},
    "MobileLLM-125M": {"tokenizer": "facebook/MobileLLM-125M", "model": "facebook/MobileLLM-125M"},
    "MobileLLM-350M": {"tokenizer": "facebook/MobileLLM-350M", "model": "facebook/MobileLLM-350M"},
    "MobileLLM-1B": {"tokenizer": "facebook/MobileLLM-1B-hf", "model": "facebook/MobileLLM-1B-hf"},
    "StableLM2-1.6B": {"tokenizer": "stabilityai/stablelm-2-1_6b", "model": "stabilityai/stablelm-2-1_6b"},
}


def load_kazakh_text() -> str:
    """Load Kazakh text from local GEC data + prompts (no internet needed)."""
    import json
    texts = []
    for path in [
        "gec_openai_5k/identity.jsonl",
        "gec_openai_5k/synthetic.jsonl",
    ]:
        p = Path(path)
        if p.exists():
            for line in p.read_text().splitlines()[:500]:
                row = json.loads(line)
                texts.append(row.get("input", ""))
                texts.append(row.get("output", ""))
    prompts = Path("eval/prompts_kk.txt")
    if prompts.exists():
        texts.append(prompts.read_text())
    result = " ".join(t for t in texts if t)
    if len(result) < 1000:
        raise RuntimeError(f"Not enough local Kazakh text: {len(result)} chars")
    return result


def test_fertility(name: str, tokenizer_id: str, text: str) -> dict | None:
    try:
        tok = AutoTokenizer.from_pretrained(tokenizer_id, trust_remote_code=True)
        ids = tok.encode(text, add_special_tokens=False)
        n_tokens = len(ids)
        chars_per_tok = len(text) / n_tokens if n_tokens else float("inf")
        vocab_size = tok.vocab_size
        print(f"  {name:20s}  vocab={vocab_size:>7,}  chars/tok={chars_per_tok:.2f}  tokens={n_tokens:,}")
        return {
            "name": name,
            "tokenizer": tokenizer_id,
            "vocab_size": vocab_size,
            "chars_per_token": round(chars_per_tok, 3),
            "n_tokens": n_tokens,
            "text_len": len(text),
        }
    except Exception as e:
        print(f"  {name:20s}  FAILED: {e}")
        return None


def test_bpb(name: str, model_id: str, tokenizer_id: str, text: str, device: str = "mps", max_chars: int = 5000) -> dict | None:
    import math
    import torch

    try:
        tok = AutoTokenizer.from_pretrained(tokenizer_id, trust_remote_code=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.float32, trust_remote_code=True
        )
        model = model.to(device)

        sample = text[:max_chars]
        encodings = tok(sample, return_tensors="pt", truncation=True, max_length=2048)
        input_ids = encodings.input_ids.to(device)

        with torch.no_grad():
            outputs = model(input_ids, labels=input_ids)
            nll = outputs.loss.item() * input_ids.shape[1]

        n_bytes = len(sample.encode("utf-8"))
        bpb = nll / (n_bytes * math.log(2))

        n_params = sum(p.numel() for p in model.parameters()) / 1e6
        print(f"  {name:20s}  params={n_params:.0f}M  BPB={bpb:.4f}  loss={outputs.loss.item():.4f}")

        del model
        if device == "mps":
            torch.mps.empty_cache()

        return {
            "name": name,
            "model": model_id,
            "params_m": round(n_params, 1),
            "bpb": round(bpb, 4),
            "loss": round(outputs.loss.item(), 4),
        }
    except Exception as e:
        print(f"  {name:20s}  BPB FAILED: {e}")
        return None


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--fertility-only", action="store_true")
    parser.add_argument("--bpb-only", action="store_true")
    parser.add_argument("--filter", type=str, default=None, help="Comma-separated model name prefixes")
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--max-chars", type=int, default=5000)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    candidates = CANDIDATES
    if args.filter:
        prefixes = [p.strip().lower() for p in args.filter.split(",")]
        candidates = {k: v for k, v in candidates.items() if any(k.lower().startswith(p) for p in prefixes)}

    print("Loading FLORES-200 Kazakh devtest...")
    text = load_kazakh_text()
    print(f"Text: {len(text):,} chars, {len(text.encode('utf-8')):,} bytes\n")

    results = {"fertility": [], "bpb": []}

    if not args.bpb_only:
        print("=== TOKENIZER FERTILITY (chars/token, lower = better for model) ===\n")
        for name, cfg in candidates.items():
            r = test_fertility(name, cfg["tokenizer"], text)
            if r:
                results["fertility"].append(r)

    if not args.fertility_only:
        print("\n=== BPB ON KAZAKH (lower = better) ===\n")
        for name, cfg in candidates.items():
            if cfg["model"] is None:
                continue
            r = test_bpb(name, cfg["model"], cfg["tokenizer"], text, args.device, args.max_chars)
            if r:
                results["bpb"].append(r)

    if args.output:
        Path(args.output).write_text(json.dumps(results, indent=2, ensure_ascii=False))
        print(f"\nResults saved to {args.output}")

    if results["fertility"]:
        print("\n=== FERTILITY RANKING (lower chars/token = more efficient tokenizer) ===")
        for r in sorted(results["fertility"], key=lambda x: x["chars_per_token"]):
            print(f"  {r['chars_per_token']:.2f}  {r['name']:20s}  vocab={r['vocab_size']:>7,}")

    if results["bpb"]:
        print("\n=== BPB RANKING (lower = better language modeling on Kazakh) ===")
        for r in sorted(results["bpb"], key=lambda x: x["bpb"]):
            print(f"  {r['bpb']:.4f}  {r['name']:20s}  params={r['params_m']:.0f}M")


if __name__ == "__main__":
    main()
