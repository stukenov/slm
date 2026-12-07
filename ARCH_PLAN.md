# Til architecture validation — FULL ablation plan (0.1B proxy, 8×H200)

**Objective:** prove each innovation actually HELPS (not just "runs"), via controlled ablation
measured by **BPB** on a frozen held-out set. Accept only innovations that lower BPB at iso-cost
OR deliver their efficiency promise without raising BPB. I improve each stage until its gate passes.

## Core principle — iso-cost comparison
"It runs" ≠ "it helps". Every innovation is compared against the previous stage with ONE thing
changed, holding cost constant on the relevant axis:
- iso-**tokens** (same training tokens) — fair quality check
- iso-**active-params** (for MoE — its whole point is better quality at same inference cost)
- iso-**wall-clock** (for Muon — faster convergence)
Report BPB AND the cost axis. A win = lower BPB at same cost, OR same BPB at lower cost.

## Metrics

### PRIMARY — BPB (bits per byte), tokenizer-independent
`BPB = Σ CE_nats / (Σ utf8_bytes × ln 2)` on the FROZEN eval set.
- Computed **per domain**: kk / ru / en / code / math (an innovation may help code but hurt kk → must see split).
- Lower = better. This is THE comparison number across all stages.

### Per-innovation efficiency gate (the "did it deliver its promise" metric)
| innovation | quality metric | efficiency metric (must improve) | stability |
|---|---|---|---|
| MLA | BPB ≈ dense (±0.005) | **KV-cache bytes/token ↓ ~8×**, long-ctx (8K/16K) BPB ↓, infer tok/s ↑ | no spikes |
| MoE | **BPB ↓ vs dense at iso-ACTIVE-params** | BPB/FLOP ↓; expert load max/min <2×, **0 dead experts** | router not collapsing |
| MTP | main BPB unchanged (±0.003) | **spec-decode accept-rate, 1.4-1.8× infer speedup**; 2nd-tok acc > unigram | — |
| Muon+μP | BPB ≤ AdamW | **BPB-vs-walltime steeper (~1.3-2× faster to target BPB)**; μP HP-transfer err <2% | — |

### Stability (any stage)
loss-spike count, grad-norm p99, NaN/Inf events, router entropy (MoE), activation norms.

## Accept / reject decision rule (per innovation)
- **ACCEPT** if: ΔBPB ≤ 0 at iso-cost (quality not worse) **AND** efficiency metric improves **AND** stable.
- **FIX/ITERATE** if: BPB worse at iso-cost, OR efficiency gain absent, OR unstable.
- **REJECT** if: can't be fixed without hurting BPB/stability (e.g. exp028 QK-Norm).
Record verdict + numbers in the results table; only stack the next innovation after ACCEPT.

## Frozen held-out eval set (random, once, never trained)
- Random-sample from the corpus ONCE → freeze → exclude from all training (hash-filter).
- ~50-100M UTF-8 bytes, **balanced per domain** (kk/ru/en/code/math ~equal bytes).
- Same set used for EVERY stage → BPB strictly comparable.
- Training itself: random shuffle of remaining data (standard).

## Staged experiments (one variable per step)
| exp | config | vs | expected | gate |
|---|---|---|---|---|
| **A0** | dense baseline (MLA/MoE/MTP off), AdamW | — | BPB reference (per domain) | smooth loss, round-trip |
| **A1** | + MLA | A0 | BPB≈A0, KV ×8↓ | MLA gate |
| **A2** | + DeepSeekMoE (8+1, top2, aux-free) | A1 | BPB↓ at iso-active | MoE gate |
| **A3** | + MTP (depth1) | A2 | BPB same, spec-decode ↑ | MTP gate |
| **A4** | + Muon + μP | A3 | BPB≤, faster convergence | Muon gate |
| **A5** | full stack, longer run | A0 | BPB ≪ A0 at iso-active; all efficiency wins | all green |
Each: same frozen eval, fixed token budget (start ~2B/stage), same seed, μP-set HP.

## BPB implementation
```
# per eval doc: ids = tok(text); loss = CE(model(ids), shift) summed in NATS (not mean)
# bpb = total_nats / (total_utf8_bytes * ln(2))
# accumulate per domain; report kk/ru/en/code/math + macro
```
- Use **sum** of token NLL (nats), divide by raw `len(text.encode("utf-8"))`.
- Teacher-forced, full eval set, no sampling. Deterministic.
- Also log nats/token + tokens (sanity), but COMPARE on BPB.

## RESULTS — measured (waves 1-4, 31 configs, 0.1B/32K-tok proxy, ctx1024, frozen BPB)

Full ranked table (macro BPB, lower=better). Setup: 49 152 tok/step; unique train data 50.9M tok.

```
config             par   MACRO |   kk    ru    en  code  math   lever
w4_8000           59.0  0.6090 | .429 .513 .907 .677 .519   ★ BEST: 8exp combo, 8000 steps
w4_L16           104.4  0.6389 | .443 .543 .952 .709 .548   + depth 16 layers
w4_wide640        73.1  0.6592 | .452 .555 .974 .737 .577   + width 640
moe16t2_mw_lng    89.3  0.6608 | .453 .560 .979 .736 .575   16exp combo, 4000 steps
w4_finer32        87.5  0.6644 | .454 .565 .986 .740 .577   + finer-MoE 32/top4
w4_greedy         59.0  0.6691 | .457 .567 .990 .750 .582   aux-loss greedy routing
w4_mtp            59.0  0.6705 | .457 .568 .992 .750 .585   + MTP head
moe8t2_mw_long    59.0  0.6743 | .459 .571 .993 .759 .590   8exp combo, 4000 steps (4000-step CONTROL)
w4_muon04         59.0  0.7259 | .481 .614 1.061 .827 .646  Muon lr 0.04 (too high)
moe8t2L10_mw      70.4  0.7567 | depth L10
moe8t2i512_mw     74.5  0.7600 | bigger expert inter
moe16t4_mw        89.3  0.7600 | 16exp/top4
moe16t2_mw        89.3  0.7625 | 16exp/top2 combo, 2000 steps
moe8t2_mw         59.0  0.7731 | 8exp combo, 2000 steps (CORE COMBO baseline)
moe8t2_mw02       59.0  0.7841 | Muon lr 0.02
moe8t2muon01      59.0  0.8157 | MoE+Muon(0.01), cosine — pre-WSD best
moe8t2muon        59.0  0.8164 | MoE+Muon(0.02), cosine
qwen3_wsd         38.5  0.8305 | WSD alone (on qwen3)
moe16t2           89.3  0.8821 | 16exp, AdamW cosine
gemma3            38.6  0.8850 | sandwich-norm+ (confounded)
moe8t2i512        74.5  0.9020 |
qwen2             38.6  0.9161 | no QK-Norm
moe8t2            59.0  0.9219 | MLA+MoE, AdamW cosine
gemma2            38.6  0.9359 | sandwich-norm
dense             38.5  0.9391 | Llama BASELINE (A0)
qwen3             38.5  0.9405 | QK-Norm
moe8t4            59.0  0.9450 | top4
moe4t2            43.9  0.9573 | 4exp
moe8t2sh2         62.8  0.9574 | 2 shared experts
mla               39.7  0.9806 | MLA alone
olmo2             38.5  1.0087 | QK-Norm post-norm (worst)
```

**Best = w4_8000 (0.6090) vs dense baseline (0.9391) = −0.330 (−35%).**

### Cumulative ladder (clean iso-config stack, 8-expert line)
| step | config | macro | Δ |
|---|---|---|---|
| A0 | dense (Llama) | 0.9391 | ref |
| +MLA+MoE | moe8t2 | 0.9219 | −0.017 |
| +Muon (lr0.01) | moe8t2muon01 | 0.8157 | **−0.106** |
| +WSD schedule | moe8t2_mw | 0.7731 | −0.043 |
| ×2 compute (4000) | moe8t2_mw_long | 0.6743 | **−0.099** |
| ×2 compute (8000) | w4_8000 | 0.6090 | **−0.065** |

Orthogonal levers (each vs its 4000-step control 0.6743): **depth L16 −0.035 · width640 −0.015 · 16exp −0.011 · finer-MoE32 −0.010 · MTP ≈0 · routing ≈0.**

### Per-innovation VERDICTS
| innovation | result | verdict |
|---|---|---|
| **Muon** (fixed) | −0.106, biggest single lever; lr0.01 optimal (0.02≈, 0.04 worse). Earlier "degradation" was a double-step BUG. | **ACCEPT** |
| **WSD schedule** | −0.043…−0.110 vs cosine; cheap. WSD also enables branch-decay for scaling curves. | **ACCEPT** |
| **Compute (tokens)** | −0.10 per doubling, **not saturated**. Largest scalable lever. | **ACCEPT / scale** |
| **Depth** | L10 −0.016, L16 −0.035 (strong). | **ACCEPT** |
| **Width** | 640 −0.015. | **ACCEPT** |
| **MoE (DeepSeekMoE)** | 8/top2 −0.017 vs dense; 16>8, top2>top4, finer-32 −0.010, n_shared=2 hurts. *Caveat: more TOTAL params; iso-active re-run pending.* | **ACCEPT** (16 or 32 / top2) |
| **MTP** | main BPB −0.004 ≈ neutral (as required). Spec-decode value NOT yet measured. | **ACCEPT** (pending efficiency check) |
| **MLA** | alone BPB-worse (0.981) at ctx1024; KV-cache/long-ctx promise NOT measured here. | **HOLD** — keep for KV-cache, validate at long ctx |
| **QK-Norm** | qwen3 (0.9405) > qwen2 (0.9161); olmo2 post-norm worst (1.0087). Confirms exp028. *(May still aid stability at large scale/high LR.)* | **REJECT** at this scale |
| **Sandwich-norm** | gemma2 ≈ dense (neutral); gemma3 confounded. | neutral |
| **Muon lr 0.04 / lr 0.02** | both worse than 0.01. | lr0.01 |

### RECOMMENDED ARCHITECTURE RECIPE (validated directions)
`MLA + DeepSeekMoE(16 or 32 experts / top2, 1 shared) + Muon(lr≈0.01) + WSD + deep (L16+) + width-as-budget + MTP head (spec-decode); QK-Norm OFF; scale compute/tokens (dominant lever).`

### Scaling-law note (how we set the real token budget — NOT by stepping forever)
- Unit = **tokens seen**, not steps. 49 152 tok/step; unique data 50.9M → epoch boundary ~1036 steps. Runs >1 epoch **repeat data** → absolute BPB inflated by multi-epoch memorization; **the slope/direction transfers, absolute numbers do not** (and shift again on real 128K tokenizer + fresh tokens).
- Big-model budget is set by **Chinchilla (~20 tok/param) → overtraining target** + **data availability**, then read off a fitted **power-law from a small token-budget sweep** (3-4 points, branch WSD decay) — never by chasing saturation. We are **data-bound (kk-limited)**, so the real question is "how many unique tokens can we get", not "how many steps".

## PENDING (GPU stopped by user — resume from saved checkpoints)
- `w4_16e8000` eval (checkpoint on disk, eval was killed).
- **wave-5 scaling curve** — token-budget sweep on champion (steps 125/250/500 trained+saved, 1000/2000/4000/8000 killed mid-train). Finish → fit fresh-token slope.
- **MLA long-context** eval (8K/16K) + KV-cache bytes/token — its actual promise, unmeasured at ctx1024.
- **MTP spec-decode** accept-rate / infer speedup — its actual promise.
- **μP coord-check** (≥2 widths) — HP-transfer validity before scale-up to 1B+.
- **iso-active-params** MoE re-run (fairness vs dense).
- **128K morphBPE** re-baseline at scale-up.

## Confounders to control (honesty)
- **MoE param fairness:** MoE has more TOTAL params → compare at iso-ACTIVE (inference cost) AND
  report total. Don't claim a win that's just "more params".
- **Token budget:** small budgets favor smaller models; fix tokens across compared stages.
- **Tokenizer:** proxy 32K throughout the 0.1B ablation (BPB stays comparable); switch to 128K only at scale-up, re-baseline.
- **Variance:** 0.1B is noisy → ≥2 seeds for borderline verdicts; BPB Δ<0.003 = "noise, not a win".

## Compute
0.1B, ~2B tokens/stage on 8×H200 ≈ minutes-to-1hr each → full A0-A5 in a day. Cheap, rigorous.

## Order of work
1. Build A0 (dense) + BPB evaluator + frozen eval set. Validate round-trip.
2. A1 MLA → gate. 3. A2 MoE → gate. 4. A3 MTP → gate. 5. A4 Muon/μP → gate. 6. A5 full.
I iterate each stage until its gate passes; reject what can't pass without hurting BPB.

---

## ★ FINAL CONVERGED RESULT (waves 1-10, ~70 configs, search converged)

**WINNER: the RECIPE below — macro BPB ≈ 0.55-0.56** (dense baseline 0.9391 → **−40%**).
Best single draw `ULT_L20w640_8k` = 0.5536 (kk .407 ru .465 en .835 code .629 math .432) — but that is a
**lucky seed-42 draw**; the same config over seeds 42/7/123 = 0.5536 / 0.5634 / 0.5645 (σ≈0.006, range 0.011).
**Seed noise (±0.011) exceeds every config gap in the top cluster (≤0.005)** → the top configs (L20w640,
L20w512, L16w640, L24w768…) are statistically TIED. The robust result is the recipe/region, not a point.

### The best config (0.1B / 32K-proxy)
```
ARCH: DeepSeek-V3 (MLA + DeepSeekMoE)
  hidden 640 · layers 20 · ctx 1024 · vocab 32K(proxy) · 260M params
  MLA: q_lora 256, kv_lora 128, qk_rope32/nope64/v64, heads 8
  MoE: 16 experts, top-2, 1 shared, moe_inter 352, every layer (1st dense)
  RMSNorm, RoPE theta 100k, tied embeddings, QK-Norm OFF
TRAIN:
  Muon(lr 0.01, mom 0.95, NS-5) on matrices + AdamW(base_lr 6e-4) on rest
  WSD (warmup10/stable60/decay30), wd 0.1, bf16, grad-clip 1.0
  8000 steps (~8 epochs on 50.9M proxy tokens), global batch ~49K tok
```

### Convergence evidence
Wave-10 pushed the frontier past the winner (L24/L28 deep, w768/w896 wide, lr 5e-4/7e-4) — **ALL 8 came back WORSE**. W10_L24w768 (370M, deepest+widest) = 0.5578 > 0.5536 despite +110M params → overfitting the 50.9M-token proxy. Improvement < 0.003 (noise floor) → **search converged**.

### Wave-11 rigor pass (seed variance + champion micro-sweep) — the decisive honesty check
- **Seed variance dominates.** L20w640 @ seeds 42/7/123 = 0.5536 / 0.5634 / 0.5645 (σ≈0.006, range 0.011). This is LARGER than the entire top-cluster spread (≤0.005) → ranking inside the top cluster is noise; 0.5536 was a favorable draw. **Never pick a final arch on a single-seed 0.1B BPB gap < ~0.01.**
- **Over-training hurts on fixed data.** C_10k (10 000 steps ≈ 10 epochs) = 0.5763 — WORSE than 8 000 (0.5536), same seed. Confirms the ~8-epoch ceiling is real over-fitting of 50.9M tokens, not a plateau. More compute past the data limit DEGRADES.
- **No champion micro-tweak helps beyond noise:** moe_inter 512 (0.5678), top-3 (0.5660), n_shared 2 (0.5591), MLA rank↑ (0.5616), WSD decay 0.2 (0.5588) — all ≥ baseline, within seed noise. The recipe is at its knob-optimum.
- **Net:** the search is noise-limited. Further architecture/HP search on this proxy is futile — the remaining lever is **DATA** (more unique tokens lifts the size/compute ceiling). This is the cue to stop ablating and scale up.

### Validated levers (ranked by impact)
| lever | effect | note |
|---|---|---|
| **Muon (fixed)** | −0.106 | biggest single lever; lr 0.01 (0.02≈, 0.04 worse). Earlier "regression" was a double-step bug. |
| **compute (tokens)** | −0.10 / doubling | until ~8 epochs then plateaus (16000 steps only −0.01 on fixed data) |
| **base_lr 6e-4** | −0.037 | **scale-dependent optimum**: 1e-3 best at L8/4000 but WORSE at champion (6e-4 wins; 5e-4 & 7e-4 both worse). Why μP matters. |
| **WSD schedule** | −0.04…−0.11 | vs cosine; cheap; enables branch-decay for scaling curves |
| **depth** | helps to ~L20 | then overfits 50.9M data (L24-L32 worse at 8000 steps); monotone only when under-trained |
| **width** | helps to ~640 | diminishing past 640 (w768/w896 worse) |
| **depth+width** | stack | L20w640 > L20 or w640 alone |
| MoE 16/top2 | −0.017 | 16>8, top2>top4, finer-32≈16, finer-64 worse, n_shared 1-2 ok, 0 invalid |
| MTP | ≈0 BPB | neutral on main loss (HF); value = spec-decode at inference |
| MLA | ≈0/slightly worse BPB | value = KV-cache ×8 / long-ctx (unmeasured at ctx1024) |
| **QK-Norm** | +0.024 (HURTS) | qwen3>qwen2, olmo2 worst — exp028 confirmed. REJECT. |
| muon_emb / ns7 / mom0.99 | marginal/worse | muon_emb redundant once base_lr high; mom 0.99 worse; ns 5 fine |
| sandwich-norm, finer-64, rope 500k @ctx1024 | neutral/worse | — |

### Key scale-up caveats (proxy → real)
- **Optimal model SIZE is data-bound.** L20w640 (260M) is best *for 50.9M tokens*; bigger overfits. On real (billions of) tokens the optimum is much larger — scale model size WITH data (Chinchilla).
- **base_lr optimum shifts with scale** → use μP (coord-check, not yet done) to transfer LR to 1B+.
- **128K real tokenizer** (`TilQazyna/Til-Tokenizer-128k`) inflates embeddings ×4 → re-baseline; BPB stays comparable so rankings should transfer (validate: planned tokenizer-transfer check).
- Absolute 0.5536 will shift on real tokenizer/data; the RECIPE + lever ranking transfer.

### Still PENDING (need harness beyond BPB or new setup)
MLA long-ctx KV-cache + tok/s · MTP spec-decode accept-rate · μP proper coord-check (≥2 widths) · 128K tokenizer-transfer validation · long-context (ctx 2048/4096) train.
