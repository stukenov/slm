# exp052 — Gemma Kazakh Capability Benchmark

**Goal:** Determine which Gemma model is best at Kazakh across four capabilities — **understanding**, **writing**, **translation→kk**, **grammar error correction (GEC)** — restricted to the Gemma 3, Gemma 4, and TranslateGemma families.

**Why:** No existing Gemma×Kazakh comparison in this repo. Pick the strongest Gemma per capability to (a) use as teacher/judge for Til Core distillation/eval, (b) baseline Til Core against, (c) recommend a deployable Kazakh model.

**Hardware:** 8×H200 (s1g03). Serve with vLLM (bf16). Runs in GPU windows around Til Core training.

---

## Model roster (instruction-tuned `-it` unless noted)

**Gemma 3** (text; `-pt` = base, `-it` = instruct):
- google/gemma-3-1b-it, gemma-3-4b-it, gemma-3-12b-it, gemma-3-27b-it
- google/gemma-3n-E2B-it, gemma-3n-E4B-it  (efficient "n")
- (floor) google/gemma-3-270m-it

**Gemma 4** (2026; `-it` and chat-optimized `-it-assistant`):
- google/gemma-4-E2B-it, gemma-4-E4B-it
- google/gemma-4-12B-it
- google/gemma-4-26B-A4B-it  (MoE, ~4B active)
- google/gemma-4-31B-it
- (+ `-it-assistant` variants as a second pass on the top-2 by size)

**TranslateGemma** (translation task only):
- google/translategemma-4b-it, translategemma-12b-it, translategemma-27b-it

Total: ~13 general models + 3 MT specialists. All Gemma repos are **gated** → prerequisite: accept license on the HF account behind the token (stukenov) for each family.

---

## Tasks, datasets, metrics

### T1 — Understanding (Kazakh comprehension, multiple-choice)
- **Data:** `kz-transformers/kazakh-dastur-mc`, `kz-transformers/kk-socio-cultural-bench-mc`, `kz-transformers/kaz-llm-lb` (arena/QA).
- **Method:** 0- and 5-shot; score = log-likelihood of each option, pick argmax. Greedy.
- **Metric:** accuracy (per-dataset + macro-avg).

### T2 — Writing (Kazakh generation quality)
- **Data:** curated 100-prompt KK set (QA, summarize, explain, creative, instruction-follow) — build under `eval/gemma-kazakh-bench/prompts_writing_kk.jsonl`.
- **Method:** sample (temp 0.7); judge with the strongest model in the pool (gemma-4-31B-it) + a second judge (external, optional) using a rubric: grammar, fluency, factuality, instruction-adherence, **on-target Kazakh** (penalize Russian/English drift).
- **Metrics:** mean judge score (1-5) per axis; **off-target rate** (cyrillic-Kazakh purity %); intrinsic KK perplexity via Til Core 0.5B as a fluency proxy.

### T3 — Translation → Kazakh
- **Data:** FLORES-200 devtest kk + FLEURS kk (reuse `eval/tilqazyna_fleurs/`); directions en→kk and ru→kk.
- **Method:** greedy; standard MT prompt; TranslateGemma uses its native translate format.
- **Metrics:** **chrF++**, BLEU, **COMET** (kk-supporting model). Report TranslateGemma vs general Gemma.

### T4 — Grammar Error Correction (Kazakh)
- **Data:** `stukenov/sozkz-corpus-gec-benchmark-kk-v1` (reuse `eval/eval_gec.py`).
- **Method:** few-shot correction prompt; greedy.
- **Metrics:** ERRANT/GLEU **F0.5**, exact-match, edit precision/recall.

---

## Harness / pipeline (ordered steps)

1. **Prereq** — accept Gemma licenses (gated) on stukenov account for gemma-3, gemma-4, translategemma; verify `HfApi().model_info` returns (not 403) for each id.
2. **Env** — reuse exp039 venv; add `vllm`, `lighteval` (or `lm-eval`), `sacrebleu`, `unbabel-comet`, `errant`. Pin vllm to a Gemma-4-supporting version.
3. **Build eval sets** — write `prompts_writing_kk.jsonl` (100 prompts); pull MC/GEC/FLORES splits to `/data/eval/`.
4. **Runner** — `run_gemma_bench.py`: for each model → vLLM serve (1 GPU for ≤12B, 2-GPU TP for 27-31B) → run T1-T4 → dump `results/<model>/{t1,t2,t3,t4}.json` → tear down.
5. **Score + aggregate** — `score.py` → `results/gemma_kk_leaderboard.{json,md}`: model × task matrix + **best-per-capability** verdict + size/quality Pareto.
6. **Report** — short markdown: winner per capability, recommended model, Til Core 0.5B placed on the same axes.

---

## Scheduling note
GPU is shared with Til Core 1B training (~1 day) + instruct SFT. Gemma eval is GPU-heavy (downloads up to ~62 GB/model, inference). Run in windows: (a) now for the small models (≤4B) while 1B data is being cleaned (CPU), (b) the 27-31B sweep after 1B training finishes, or (c) timeslice. Decide at execution.

## Expected outcome (hypothesis)
- **Understanding/Writing:** largest instruct (gemma-4-31B-it) likely best; 26B-A4B MoE strong at lower active-compute; gemma-3-27b-it close.
- **Translation→kk:** TranslateGemma-27b/12b likely beat general Gemma.
- **GEC:** instruct 12-31B; gap vs specialist correction unknown — that's the finding.
- Smaller (3n / gemma-4-E2B/E4B) = the efficiency sweet-spot to watch.
