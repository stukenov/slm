# exp060 — Synthetic KK generation on 8×H100 (Gemma + vLLM)

Generate synthetic Kazakh to bridge the 8.4B open-text ceiling toward ~100B, **self-hosted on
8×H100** (≈10× cheaper than API). Source of truth:
[`docs/experiments/2026-06-07_exp060_synthetic_kk.md`](../../docs/experiments/2026-06-07_exp060_synthetic_kk.md).

## Throughput on 8×H100 (8 replicas, 1 model/GPU, data-parallel)
| Model | tok/s/GPU | 8× aggregate | 100B in |
|-------|----------:|-------------:|--------:|
| gemma-3-27b-it (bf16, 56GB) | ~10k | ~80k | ~14.5 d |
| **gemma-3-12b-it** | ~16k | ~128k | ~9 d |
| gemma-2-9b-it | ~25k | ~200k | ~5.8 d |
| gemma-3-4b-it | ~40k | ~320k | ~3.6 d |
Recommended: **27b for quality** (cosmopedia/grounded ~40B) + **12b for volume** (MT/aug ~60B).

## Files
| File | Purpose |
|------|---------|
| `gen_vllm.py` | data-parallel offline generation across 8 GPUs (vLLM) |
| `build_prompts.py` | build prompts per track (cosmopedia / grounded / mt) |

## Setup (on the 8×H100 box)
```bash
pip install vllm datasets tokenizers numpy huggingface_hub
huggingface-cli login   # Gemma is gated — accept license on HF first
```

## Full flow (per track)
```bash
# 1) build prompts
python3 build_prompts.py --mode cosmopedia --n 12000000 --out prompts_cosmo.jsonl
python3 build_prompts.py --mode grounded --seeds ./kk_seeds  --n 6000000  --out prompts_grnd.jsonl
python3 build_prompts.py --mode mt       --seeds ./en_ru     --n 18000000 --out prompts_mt.jsonl

# 2) generate (8 GPUs). 27b for quality, 12b for bulk:
python3 gen_vllm.py --model google/gemma-3-27b-it --prompts prompts_cosmo.jsonl --out gen_cosmo.jsonl --gpus 8 --max-tokens 2048
python3 gen_vllm.py --model google/gemma-3-12b-it --prompts prompts_mt.jsonl    --out gen_mt.jsonl    --gpus 8 --max-tokens 1536 --temp 0.3

# 3) post-process: → shard as jsonl.gz with "text", then reuse exp055/exp057:
#    (gen.jsonl has {"text": generation}) → gzip into {block}/<name>.jsonl.gz
python3 - <<'PY'
import json,gzip,os
os.makedirs("synth/cosmo",exist_ok=True)
with gzip.open("synth/cosmo/gen_cosmo.jsonl.gz","wt",encoding="utf-8") as w:
    for l in open("gen_cosmo.jsonl",encoding="utf-8"):
        d=json.loads(l); w.write(json.dumps({"text":d["text"],"source":"synth_cosmo"},ensure_ascii=False)+"\n")
PY
#    clean + dedup (parallel) + decontaminate (vs exp059), then pack:
python3 ../exp055/clean_par.py --in synth --out synth_clean --procs 16
python3 ../exp057/pack_par.py  --in synth_clean --tokenizer <tok> --out synth_tok --procs 8

# 4) publish
python3 ../exp053/publish_to_hf.py --local synth_tok --repo TilQazyna/Til-corpus-synth-kk-cosmo-v0 --allow "*.npy,*.md"
```

## Anti-collapse (mandatory)
- real kk ≥ 25% of final kk corpus · ≥2-3 generators · **single generation** (no train→gen→train)
- aggressive dedup (exact+minhash) · perplexity + kk-morpho filter · **decontaminate vs exp059**
- MT: mark `mt=true`, cap MT share, back-translation filter
- **License:** Gemma — check Gemma Terms (output→training). KazLLM/NLLB = non-commercial → research only.

## Mix target (reweight at train time)
Final kk: real 8.4B (≥25%) + synth (cosmopedia/grounded/mt/aug/structured) → up to ~100B.
Doctrine block mix kk45/ru18/en15/code15/math7 via sampling weights in exp058.
