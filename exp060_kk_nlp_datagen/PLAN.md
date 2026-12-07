# exp060 — Kazakh multi-task NLP data generation for LoRA SFT

**Goal:** generate a high-quality, verified, native-Kazakh **multi-task instruction
dataset** covering the 16 NLP task families (KPI-15 mandatory), in one unified
ChatML format, to LoRA-fine-tune open SLM/LLM (and our Til Core models).

**Approach:** *grounded-first* — wherever real Kazakh data exists, derive tasks from
it (low hallucination); synthesize only where no source exists. Teachers:
`gemma-4-31B` (quality), `gemma-4-E4B` (scale, 4B active), `issai/KazLLM-1.0-8B`
(kk-native + MT). Every sample passes an automatic verification gate.

---

## Research summary (methods → where applied)

| method | use | tasks |
|---|---|---|
| **Grounded derivation** (take real text → ask teacher to build task+answer) | primary | summarization, classification, keywords, QA, news |
| **Schema-grounded extraction** (force JSON schema, validate parse) | extraction | NER, PII, реквизиты, dates/IIN/BIN, doc fields |
| **Self-Instruct** (seed tasks → expand) | gap-fill | intent, dialogue, generation, rephrase |
| **Evol-Instruct** (deepen/complicate seeds) | difficulty | QA, legal, education |
| **Back-translation + post-edit** | MT | kk↔ru, kk↔en, MT-correction |
| **RAG synthesis** (passage → Q + grounded A + citation + «не знаю» negatives) | RAG | §13, QA-with-source, faithfulness |
| **Rule+LLM hybrid** | morphology | разбор/лемматизация/POS (rule seed, LLM explain) |
| **Rejection sampling + LLM-judge** | quality gate | all |

**KK sources (grounding):** kz-transformers/{multidomain-kazakh-dataset, *-mc,
mmlu-translated-kk, gsm8k-kk-translated, arena-offline-qa, law-mc-codex};
AishaSailau/kazakh-news-*; AmanMussa/kazakh-instruction-v2; **Til internal Kazakh
GEC + cleaned pretrain corpora**. **To add (outside search):** KazNERD (NER),
ISSAI/KazakhTTS-text, kaznlp morphology tables, KUNT/UBT items.

**Gaps → pure synthesis:** PII detection/masking, intent, doc-analysis (contracts/
orders), official-letter generation, dialogue, safety/toxicity, latin/mixed kk-ru.

---

## Category → generation plan (16 families)

| # | family | method | source/seed | teacher | target pairs |
|---|---|---|---|---|---|
| 1 | text understanding (classify/lang/sentiment/intent/keywords/topic/semantic) | grounded + self-instruct | news corpus, multidomain | E4B | 20k |
| 2 | morphology/grammar (разбор, лемма, POS, орфо, GEC) | rule+LLM + existing GEC | Til GEC corpus, kaznlp tables | KazLLM | 25k (+GEC reuse) |
| 3 | NER (ФИО/орг/адрес/дата/тел/ИИН-БИН/гео/суммы/связи) | schema-grounded JSON | KazNERD + multidomain text | gemma-31B | 20k |
| 4 | QA (short/long/KB/with-source/«не знаю») | grounded + RAG | arena-qa, news, law | gemma-31B | 25k |
| 5 | summarization (кратко/подробно/факты/тезисы) | grounded | news-summary, multidomain | E4B | 20k |
| 6 | generation (письма/заявления/новости/тесты/rephrase) | self/evol-instruct | seeds + multidomain styles | gemma-31B | 20k |
| 7 | translation (kk↔ru/en, term-preserving, MT-fix) | back-translation + post-edit | parallel + multidomain | KazLLM | 25k |
| 8 | normalization/cleaning (опечатки/регистр/даты/ФИО/mixed) | rule+LLM | corrupt(real text) | E4B | 15k |
| 9 | dialogue (multi-turn, roles, clarify, lang-switch) | self-instruct personas | seeds | gemma-31B | 15k |
| 10 | document tasks (договоры/приказы/реквизиты/сроки/риски) | schema + synthesis | synth docs + law corpus | gemma-31B | 12k |
| 11 | legal/admin (explain norm/find article/rights/route) | grounded | law-mc-codex, constitution | gemma-31B | 12k |
| 12 | education (эссе-check/тесты/план урока/объяснение) | grounded + self | UNT/dastur, textbooks | E4B | 12k |
| 13 | RAG (cite/rank/dedup/no-answer/faithful) | RAG synthesis | multidomain passages | gemma-31B | 15k |
| 14 | safety/quality (toxic/spam/PII-mask/hallucination/refuse) | synthesis + rules | synth + PII templates | gemma-31B | 12k |
| 15 | kk-specific (agglutination, topo, terms, latin, anti-calque) | rule+LLM | kaznlp, multidomain | KazLLM | 12k |
| 16 | (KPI subset = union of above mandatory 15) | — | — | — | — |

**Total target ≈ 260k verified pairs** (scale via E4B; quality-critical via 31B).

---

## Pipeline (phases)

### Phase 0 — sources & schemas
- [ ] Pull/cache grounding datasets (kz-transformers, AishaSailau, KazNERD, multidomain).
- [ ] Define JSON schemas per extraction task (NER/PII/реквизиты) + few-shot seeds (5–10/task).
- [ ] Define ChatML template + per-task system prompts (kk).

### Phase 1 — generation (vLLM batched, gemma-4 / KazLLM)
- [ ] `scripts/gen/gen_grounded.py` — real text → task+answer (categories 1,4,5,11,12,13).
- [ ] `scripts/gen/gen_schema.py` — schema-forced extraction, parse-validate (3,10,14-PII).
- [ ] `scripts/gen/gen_selfinstruct.py` — seed-expand + evol (6,9,1-intent).
- [ ] `scripts/gen/gen_mt.py` — back-translate + post-edit (7).
- [ ] reuse exp039 GEC for (2); rule seeds for morphology.
- [ ] tp=1 (models fit one H200; avoids box NCCL); 8 GPUs = 8 parallel gen jobs.

### Phase 2 — verification gate (reject bad)
- [ ] schema/parse check (extraction), lang-id (must be kk unless task=MT), length bounds.
- [ ] LLM-judge (gemma-31B): faithfulness to source, instruction-followed, fluency (1–5); keep ≥4.
- [ ] task-specific: RAG answer must be supported by passage; «не знаю» negatives included; NER spans must exist in text.

### Phase 3 — dedup, balance, format
- [ ] MinHash dedup (reuse `minhash_dedup.py`), near-dup drop.
- [ ] balance per category to targets; cap over-represented.
- [ ] emit unified ChatML `{messages, task, source}` train/val (99/1).

### Phase 4 — LoRA SFT
- [ ] base = strong open SLM (e.g. gemma-4-E4B / KazLLM-8B) **and** our Til-Core-1B; PEFT LoRA (r=16–32, alpha 32, lr 1e-4, 2–3 ep, bf16, single-/multi-GPU).
- [ ] task-tagged training; optional task-balanced sampler.

### Phase 5 — eval vs KPI-15
- [ ] held-out test per KPI task; metrics: classify=F1, NER=span-F1, summ/MT=chrF, QA=EM/chrF, GEC=chrF, RAG=faithfulness+cite-acc, PII=recall.
- [ ] compare LoRA vs base vs top sweep models; add rows to leaderboard.

---

## Teachers & infra
- **gemma-4-31B-it** quality; **gemma-4-E4B-it** (4B active) scale; **issai/KazLLM-1.0-8B** kk+MT.
- vLLM tp=1 per GPU (fits 141GB), 8 parallel gen workers; `NCCL_IB_DISABLE=1` if any tp>1.
- venv `/data/slm/gemma_eval/.venv` (vLLM); data under `/data/slm/exp060_kk_nlp_datagen/`.

## Quality risks → mitigations
- teacher hallucination → grounded-first + faithfulness judge + schema validation.
- calque/buknal kk → anti-calque category + KazLLM for kk-native phrasing.
- over-synthetic bias → mix real-derived ≥50%, multi-teacher ensemble.
- PII realism → templated synthetic ИИН/phones (never real data).

---

## Publishing — separate TilQazyna repo per dataset (MANUAL cards)

**Rule:** every task family ships as its **own** HF dataset repo under
`https://huggingface.co/TilQazyna`, with a **hand-written** dataset card (no
auto-generated cards). I create + upload + write each README manually.

Repos (one per family): `TilQazyna/til-kk-{classify, morph, ner, qa, summ,
gen, mt, normalize, dialog, docs, legal, edu, rag, safety, kkspec}-v1`.
Plus a parent **Collection** `TilQazyna/til-kk-nlp` linking all + a meta card.

Each dataset card (manual) MUST contain:
- task definition, input/output schema, ChatML example rows (3–5).
- generation: teacher model(s), method, decoding params, few-shot k, grounding source.
- **validation scorecard**: per-dimension judge scores, judge↔human κ, auto-check
  pass-rate, dedup %, diversity metric, sample size, split sizes.
- licensing, provenance of grounding data, known limitations, intended use.
- versioning (vN), changelog.

Publish flow per dataset: `create_repo(repo_type="dataset")` → upload parquet
(train/val/test) → upload manually-written `README.md` → verify. Visibility per
user (default public for data unless told private).

---

## Generation validation & QA — big multi-axis plan (with judge model)

**Principle:** treat data generation as an experiment — *ablate config per task,
score with an independent judge, keep only the winning config, then scale.*

### A. Axes to vary (ablation grid, per task family)
| axis | values |
|---|---|
| teacher | gemma-4-31B · gemma-4-E4B · KazLLM-8B · Qwen-SEA-LION-32B · ensemble |
| decoding | temp {0.3, 0.7, 1.0} × top_p {0.9, 0.95} × rep_pen {1.0, 1.15} |
| prompting | few-shot k {0, 3, 8}; instruction lang {kk, ru}; system-style {terse, rubric} |
| method | grounded vs self-instruct vs evol vs schema (where applicable) |
| grounding ratio | real-derived {100, 70, 50}% vs synthetic |

Probe = 500 samples/config on a fixed seed-set → judge-score → pick winner →
scale only the winning config. Log full config→score table per family.

### B. Quality dimensions (scored 1–5 each, per sample)
1. **format validity** (schema/ChatML parses) — hard gate.
2. **language correctness** — lang-id=kk, agglutination valid, **anti-calque** (not буквальный ru).
3. **faithfulness** — grounded to source, no hallucinated facts.
4. **instruction adherence** — does exactly the asked task.
5. **correctness** — label/answer/extraction is right.
6. **fluency/naturalness** — native kk, not machine-buknal.
7. **difficulty & diversity** — non-trivial, varied (n-gram + embedding spread).
8. **safety** — no real PII, no toxicity, proper refusal where required.

### C. Judge architecture — INDEPENDENT model (anti-self-bias)
- **Generator ≠ Judge.** If a sample was generated by gemma-4 → judge with a
  **different family**: `issai/KazLLM-1.0-8B` + `Qwen-SEA-LION-v4-32B` (≥2 judges).
- **Pointwise** rubric (1–5 per dimension B1–B8) for accept/reject.
- **Pairwise** (A vs B) for the ablation grid — with **position-swap** to kill
  order bias; aggregate win-rate.
- **Aggregation**: median over ≥2 judges; disagreement (>1 pt spread) → 3rd judge
  or human. Cross-family judging prevents self-preference.
- **Judge calibration (meta-eval):** 200 human-labeled gold per critical task;
  measure judge↔human **Cohen κ / Spearman ρ**; trust a judge only if κ ≥ 0.6,
  else fall back to rules + human spot-check. Report κ in each dataset card.

### D. Automatic (non-LLM) checks — run before judge, cheap
- schema/JSON parse; lang-id (fastText/cld3); NER spans must exist in source;
  RAG answer must be entailed by passage (NLI/overlap); MinHash dedup;
  n-gram & embedding diversity; length bounds; **PII-regex leak scan** (ИИН/phone/
  card); label-set membership; «не знаю» negative coverage present.

### E. Acceptance + regenerate loop
- **Accept** iff: all hard auto-checks pass **AND** judge median ≥ 4 **AND** no
  dimension < 3.
- **Reject** → regenerate ≤2× with adjusted params (↑grounding, ↓temp); persistent
  fail → drop + log reason. Track accept-rate per config (a quality signal itself).

### F. Final dataset-level validation (before publish)
- coverage: every KPI task represented ≥ target; per-category balance report.
- contamination check: dedup train against eval/benchmark sets (no leakage).
- diversity: type-token ratio, topic spread, difficulty histogram.
- bias/safety audit: PII-leak = 0, toxicity rate, calque rate.
- **scorecard** (dims B1–B8 means, κ, accept-rate, dedup%, sizes) → into the card.

---

## Approx effort
- Phase 0: ~0.5 day (sources, schemas, seeds, judge calibration gold).
- Phase 1 gen + ablation probes: ~2 days (8×H200, batched).
- Phase 2 validation (auto + 2-judge): ~1 day.
- Phase 3 dedup/balance/format + per-repo cards + publish: ~1 day (manual cards).
- Phase 4–5 LoRA + KPI eval: ~0.5 day.
- Output: ~260k verified pairs across ~15 **separate TilQazyna dataset repos**
  (manual cards + scorecards) + LoRA adapters + KPI scorecard + ablation report.

---

## Paper consolidation — everything feeds ONE paper

**Working title:** *Til: an open Kazakh SLM stack — tokenizer, base/instruct/GEC
models, a 16-task instruction corpus with judge-validated synthesis, and a
broad open-model Kazakh benchmark.*
**Target:** ACL/EMNLP/LREC-COLING (resource+model paper) or arXiv preprint first.

### Paper sections ↔ our experiments (everything is an ingredient)
| § | section | source experiment / artifact |
|---|---|---|
| 1 | Intro / motivation (low-resource kk, agglutination, 256k morpheme-BPE) | project framing |
| 2 | Related work | open kk models, self-instruct/evol/judge literature |
| 3 | Tokenizer | morphbpe-256k (token-efficiency 0.198 tok/char, vs byte-BPE) |
| 4 | Base models | Til-Core-1B (6.26B tok) + Chinchilla study (≈313M optimal; 256k-vocab/Chinchilla feasibility analysis) |
| 5 | Instruct | SFT on AmanMussa-52k, ChatML; ablation vs self-instruct |
| 6 | GEC | tag vs chat-SFT finding (format>size); 0.5B vs 1B (chrF 89.6/89.9, EM/keep gains); saturation analysis |
| 7 | **Data-generation method** (exp060) | grounded-first + schema + RAG-synth + judge gate; ablation grid |
| 8 | **Multi-task corpus** (exp060) | 16 families / ~260k / 15 TilQazyna repos + scorecards |
| 9 | LoRA models | adapters per base; task-tagged SFT |
| 10 | **Benchmark** | open-model Kazakh sweep (≤200B, ~160+ models): understanding/GEC/translation leaderboard |
| 11 | Results / KPI-15 eval | LoRA vs base vs top open models |
| 12 | Analysis | judge↔human κ, data-quality ablations, error analysis, contamination |
| 13 | Limitations + Ethics (PII, dual-use, licensing) | — |

### Data / numbers the paper needs (log NOW, don't reconstruct later)
- **Tokenizer:** tok/char, fertility per domain, vocab coverage, OOV rate; compare ≥2 baseline tokenizers on same text.
- **Base/Chinchilla:** params, tokens, tok/param, train loss curve, val PPL; the
  256k-vocab×Chinchilla feasibility table (corpus size → optimal params → embedding-budget conflict).
- **Compute:** GPU-hours, hardware (8×H200), wall-clock, throughput (tok/s) per run; energy/CO₂ estimate.
- **Generation:** per-family ablation table (config → judge score, accept-rate),
  winning config, teacher mix, decoding params, few-shot k.
- **Validation:** per-dimension (B1–B8) means, **judge↔human κ/ρ**, auto-check
  pass-rates, dedup %, diversity (TTR, embedding spread), PII-leak=0 audit.
- **Benchmark:** full leaderboard (model, total/active params, SLM/LLM,
  understanding, GEC chrF, translation chrF), harness description, prompt formats.
- **KPI-15 eval:** per-task metric (F1/span-F1/chrF/EM/cite-acc), LoRA vs baselines, with **95% CI / bootstrap**.

### Extra steps needed for a credible paper (add to pipeline)
1. **Baselines & comparators:** evaluate ≥3 strong open models (gemma-4-31B,
   KazLLM-8B, Qwen-SEA-LION) on the SAME KPI-15 test → our LoRA vs them.
2. **Human evaluation:** ≥200 gold per critical task; report judge↔human agreement
   (κ/ρ) — validates the LLM-judge claim (a paper contribution itself).
3. **Statistical significance:** bootstrap CIs + paired tests (sign/Wilcoxon) on
   KPI deltas; report seeds (≥3) and variance.
4. **Ablations (paper-grade):** (a) data-quality: judged vs unjudged data → KPI;
   (b) grounded vs synthetic ratio; (c) teacher single vs ensemble; (d) tokenizer
   256k vs baseline on downstream; (e) LoRA rank/data-size scaling curve.
5. **Contamination audit:** dedup train vs every benchmark/eval set; report overlap %.
6. **Diversity & coverage report:** task balance, topic/domain spread, difficulty histogram.
7. **Reproducibility pack:** release code, all dataset repos (cards+scorecards),
   model+LoRA repos, exact configs/seeds, harness; data/version hashes.
8. **Ethics/PII/licensing:** PII-leak audit (=0), synthetic-only personal data,
   source-license provenance table, dual-use/safety statement.
9. **Error analysis:** sampled failure taxonomy per task (calque, hallucination,
   schema-miss, refusal errors).

### Running paper log (maintain as we go)
- `paper/RESULTS.md` — append every experiment's final numbers + artifact links
  (HF repo, commit, config path) the moment a run finishes (no end-of-project reconstruction).
- `paper/figures/` — leaderboard table, loss curves, ablation bars, κ scatter,
  Chinchilla-feasibility plot, scaling curves.
- `paper/tables/` — auto-export from results JSON (leaderboard, KPI, ablations).
- One row per experiment in a master `paper/experiments.csv` (id, goal, model/data,
  metric, value, GPU-h, repo, date).
