# Til Core — arXiv Publication Plan

**Working title:** *Til Core: Morpheme-Aware Foundation Models for Kazakh*
**Venue:** arXiv (cs.CL); target a *CL workshop / LREC-COLING* camera-ready after.
**Authors:** TilQazyna (S. Tukenov et al.).
**Core principle:** every number in the paper must be **reproducible** — fixed seeds, pinned environment, pinned data revisions, released artifacts, exact commands. No result enters the paper without a re-runnable recipe.

---

## 1. Contributions (claims the paper makes)

1. **Morpheme-aware 256K BPE tokenizer for Kazakh** (`sozkz-morphbpe-256k`) — ~15-20% better compression on agglutinative Kazakh vs byte-level BPE; ablation vs 100K/standard BPE.
2. **Til Core base models from scratch** — 0.5B (exp039) and 1B (exp054), Qwen2 arch, trained only on cleaned Kazakh with the 256K morpheme vocab.
3. **Data pipeline for low-resource Kazakh** — cleaning + cross-corpus dedup + translated-FineWeb augmentation; quantify the data wall and how repetition (≤3 epochs) + translation close it.
4. **Instruction-tuned variant** (exp053) — Til Core 0.5B Instruct (Alpaca-KK SFT).
5. **Gemma Kazakh capability benchmark** (exp052) — systematic eval of Gemma 3 / Gemma 4 / TranslateGemma across understanding, writing, translation→kk, GEC; best-per-capability verdict; Til Core placed on the same axes.
6. **Full open release** — weights, tokenizer, data recipe, eval harness, this paper's repro kit.

---

## 2. Section outline

1. Introduction — Kazakh is low-resource + agglutinative; gap in open native models.
2. Related work — Kazakh LMs (SozKZ/ekitil line, kaz-llm-lb), multilingual (Gemma), morphological tokenization.
3. Tokenizer — morpheme-aware 256K BPE; compression study; embedding-cost trade-off.
4. Pretraining data — sources, cleaning (5-stage), cross-corpus dedup, token budget, data-wall analysis.
5. Models — Til Core 0.5B / 1B architecture, training setup, infra (8×H200), curves.
6. Instruction tuning — Til Core Instruct (SFT, Alpaca-KK).
7. Evaluation —
   - 7.1 Til Core intrinsic (perplexity, generation samples).
   - 7.2 Gemma Kazakh benchmark (exp052): understanding / writing / translation→kk / GEC.
   - 7.3 Til Core vs Gemma on the same axes.
8. Reproducibility (appendix-linked).
9. Limitations, ethics, conclusion.

---

## 3. Experiment registry (all named, all reproducible)

| exp | name | what | status | artifact |
|-----|------|------|--------|----------|
| exp039 | `qwen_500m_morphbpe256k` | Til Core 0.5B base | ✅ done | [TilQazyna/Til-Core-0.5B](https://huggingface.co/TilQazyna/Til-Core-0.5B) |
| exp053 | `sft_til_core_05b_instruct` | Til Core 0.5B Instruct | 🟡 training | → TilQazyna/Til-Core-0.5B-Instruct |
| exp054 | `qwen_1b_morphbpe256k` | Til Core 1B base | ⏳ pipeline | → TilQazyna/Til-Core-1B |
| exp052 | `gemma_kazakh_eval` | Gemma KK capability benchmark | ⏳ planned | → TilQazyna/gemma-kk-leaderboard |
| (abl) | `tokenizer_ablation` | 256K vs 100K vs 32K BPE | ⏳ planned | compression + downstream |

Config for each lives in `configs/experiments/expNNN_*.yaml`. Plans in `docs/plans/` and `eval/gemma-kazakh-bench/`.

---

## 4. Reproducibility appendix (the repro kit)

**Environment (pinned, captured 2026-06-05):** Python 3.12.3, `torch==2.11.0+cu128` (CUDA 12.8), `transformers==5.10.2`, `datasets==4.8.5`, `tokenizers==0.22.2`, `accelerate==1.13.0`. Full lock: `REPRO_requirements.lock` (87 pkgs) — released with the repo.

**Hardware:** 8× NVIDIA H200 (140 GB), driver 595.71.05. `NCCL_IB_DISABLE=1` (NVLink-only). Determinism: `seed=42` everywhere; greedy decode for MC/GEC/MT eval; sampling configs (temp/top_p/seed) logged for writing tasks.

**Data revisions (pinned SHAs):**
- tokenizer `stukenov/sozkz-morphbpe-256k-kk-v1` @ `d844106dfcf6`
- pretrain corpus `stukenov/sozkz-corpus-tokenized-kk-morphbpe256k-v1` @ `2205f740757c`
- instruct `AmanMussa/kazakh-instruction-v2` @ `c641407ee507`
- (1B corpus + eval sets: SHAs recorded when built)

**Til Core 0.5B exact training (exp039):** Qwen2 497.8M (h896, 18L, 14h/2kv GQA, vocab 256000, tied emb); 11,222 steps, 2 epochs ≈ 5.88B tokens; AdamW, lr 4e-4 cosine, warmup 500, wd 0.1, grad-clip 1.0, bf16, seq 2048; global batch 524,288 tok (8×8×ga4); final eval_loss 2.436 (ppl ≈ 11.4). Command: `torchrun --standalone --nproc_per_node=8 -m slm.train --config configs/experiments/exp039_qwen_500m_morphbpe256k.yaml`.

**Repro checklist (ACL/NeurIPS-style):** ☑ code released ☑ env locked ☑ data revisions pinned ☑ seeds fixed ☑ hardware stated ☑ exact commands ☑ eval scripts + prompts released ☑ decoding params logged ☑ compute reported (GPU-hours).

---

## 5. Tables / figures to produce

- T1 Tokenizer compression: tokens/word, fertility — morphbpe-256k vs 100K vs 32K vs Gemma tokenizer (on a held KK set).
- T2 Til Core training: model card stats + loss curves (0.5B, 1B).
- T3 Data pipeline: rows-in→out per cleaning stage; unique-token budget.
- T4 Gemma KK leaderboard (exp052): model × {understanding, writing, translation→kk, GEC} + size.
- T5 Til Core vs Gemma on the same four axes.
- F1 Loss curves. F2 Quality-vs-size Pareto. F3 Sample generations (qualitative).

---

## 6. TODO to camera-ready

- [ ] exp054 Til Core 1B trained + carded
- [ ] exp053 Instruct pushed + carded
- [ ] exp052 Gemma KK benchmark run + leaderboard
- [ ] tokenizer ablation (compression + 1 downstream)
- [ ] Til Core-vs-Gemma table on shared axes
- [ ] release repro kit (lock file, eval harness, prompts, seeds)
- [ ] write paper from this outline; arXiv submit
