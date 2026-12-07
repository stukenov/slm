# exp058 — pretrain SozKZ→Til MVP 1.1B (RUNS OFF-KAZNU)

kaznu does **not** pretrain. kaznu's job ends at the published HF artifacts:
- tokenizer  `TilQazyna/Til-vocab-morphbpe-96k-kkrumix-v1`  (exp056)
- dataset    `TilQazyna/Til-corpus-tokenized-multi-morphbpe96k-mvp100b-v1`  (exp057)

This package makes pretrain turnkey on a **separate** machine (cloud 8×H100-class, or HF Jobs).

## Config (immutable record)
`configs/experiments/exp058_til_mvp_1b1.yaml` — dense Llama-3-style 2048h/20L/16Q/4KV GQA,
SwiGLU 5504, ctx 8192, vocab 96K, tie embeddings ≈ 1.08B. **Data reality (2026-06-07):** open kk
text ceiling ≈ 8.4B → final mix ~17-20B unique (kk-dominant ~48%). **Train 3 epochs ≈ 54B effective
(~46:1)** — over-train via epochs (`num_train_epochs: 3`, `max_steps` ~25800). bf16, torch_compile,
gradient_checkpointing. **No custom layers** (exp028 rule). Smoke round-trip
(train→save→load(HF)→infer) before the full run. 1.5B+ would be undertrained — keep 1.1B.

## Option A — cloud 8×H100 (vast.ai / RunPod)
```bash
# on the GPU box, with this repo + HF_TOKEN:
pip install torch transformers datasets accelerate
huggingface-cli download TilQazyna/Til-corpus-tokenized-multi-morphbpe96k-mvp100b-v1 --repo-type dataset --local-dir ./data
huggingface-cli download TilQazyna/Til-vocab-morphbpe-96k-kkrumix-v1 --repo-type dataset --local-dir ./tok
PYTHONPATH=src torchrun --nproc_per_node=8 -m slm.train --config configs/experiments/exp058_til_mvp_1b1.yaml
```
~13 days wall-clock. Follow the vast.ai GPU-selection rules in `agents.md` (≥500 Mbps, EU/US, no Blackwell).

## Option B — HF Jobs (stays in HF ecosystem; expensive at this scale)
```bash
hf jobs uv run --flavor a100-large pretrain_uv.py   # see pretrain_uv.py (PEP723), scale node/steps to budget
```

## After pretrain
- Publish model → `TilQazyna/Til-core-llama-1b1-kkrumix-base-v1` (gated, MIT — 300M+ rule).
- Run **exp059** eval (also off-kaznu — needs the model). Record in `WHITEPAPER.md`.

## Proof-first (recommended before the 13-day run)
Validate the whole pipeline cheaply: train a ~300M variant on ~10–20B tokens (smaller config),
confirm loss curve + round-trip + a few kk generations, THEN commit to the 1.1B/100B run.
