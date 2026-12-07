# Til-arch-proof-0.1B — full modern-stack validation spec (8×H200)

**Goal:** make the FULL innovation stack (MLA + DeepSeekMoE + aux-loss-free routing + MTP +
Muon + μP, long-context-ready) actually WORK at ~0.1B, cheaply, BEFORE scaling. Validate
each innovation incrementally (exp028 rule: custom layers silently break → smoke every addition).
"Get everything working first, then grow."

## Why 0.1B first
0.1B on 8×H200 = ~minutes per 1B tokens → whole validation in hours. Iterate fast, debug the
hard parts (MLA decoupled-RoPE, MoE routing balance, MTP head) at trivial cost. Capability is
NOT the point here — correctness + stability of the stack is.

## Core config
| field | value | note |
|---|---|---|
| vocab | 32768 | small proxy (avoid embedding dominance at 0.1B; final model = 128K) |
| d_model (hidden) | 640 | |
| n_layers | 12 | |
| context (train) | 4096 | RoPE base 100000, YaRN-ready for later extension |
| norm | RMSNorm | **no QK-Norm** (exp028 degraded) |
| activation | SwiGLU | |
| tie embeddings | yes | |
| precision | bf16 | FP8 deferred until stack stable |

## 1. MLA — Multi-head Latent Attention (KV compression)
| field | value |
|---|---|
| n_heads | 10 |
| qk_nope_head_dim | 64 |
| qk_rope_head_dim | 32 | (decoupled RoPE, per DeepSeek MLA) |
| v_head_dim | 64 |
| kv_lora_rank | 128 | (KV compressed to 128-dim latent) |
| q_lora_rank | 320 | (query low-rank) |

**KV cache/token = kv_lora_rank + qk_rope_head_dim = 160 dims** vs full-MHA 10×64×2=1280 → **~8× smaller**.
Validate: numerically match a dense-MHA reference on a fixed batch; confirm cache size + coherent gen.

## 2. DeepSeekMoE — fine-grained + shared, aux-loss-free
| field | value |
|---|---|
| layer 0 | dense FFN (intermediate 1706 ≈ 2.66×) |
| layers 1-11 | MoE |
| n_routed_experts | 8 |
| n_shared_experts | 1 (always on) |
| top_k (routed) | 2 |
| expert_intermediate | 512 (fine-grained, small) |
| routing | **aux-loss-free** (per-expert bias updated by load) + tiny seq-balance loss |

Validate: expert load balanced (max/min < 2×), **no dead experts**, MoE val-loss ≤ dense baseline.

## 3. MTP — Multi-Token Prediction
| field | value |
|---|---|
| n_mtp_depth | 1 | predict t+1 (main) and t+2 (MTP head) |
| MTP module | 1 transformer block, shares embed + output head (DeepSeek-V3 sequential) |

Validate: 2nd-token acc > chance; main-loss unaffected; speculative-decode ~1.5× at inference.

## 4. Optimizer / scaling
- **Muon** for 2D hidden matrices + **AdamW** for embeddings/norms/router (Kimi/Moonshot hybrid)
- **μP** parametrization → HP transfer this 0.1B proxy → all scale-ups (no per-scale HP search)
- z-loss 1e-4, grad-clip 1.0, cosine LR (warmup 2%), weight-decay 0.1

## Param budget (~)
- embed 32768×640 = 21.0M (tied)
- MLA ×12 ≈ 12M
- MoE ≈ ~70M total / ~15M active  (8 small experts × 11 layers; active = shared+top2)
- dense layer0 + MTP ≈ ~12M
- **Total ≈ 115M / active ≈ 60M** → "0.1B-class" proof

## Validation plan — incremental (DO NOT stack all at once)
| stage | add | success gate |
|---|---|---|
| S0 | dense baseline (MLA/MoE/MTP off) | loss drops smooth, round-trip train→save→load→infer |
| S1 | + MLA | matches dense numerically, KV ~8× smaller, gen coherent |
| S2 | + MoE | balanced load (max/min<2×), no dead experts, loss ≤ dense |
| S3 | + MTP | 2nd-tok acc>chance, main loss unaffected, spec-decode ~1.5× |
| S4 | + Muon + μP | faster convergence vs AdamW, HP transfer holds |
Each stage: ~1-2B tokens, check loss curve + the stage metric. Advance only when gate passes.

## Success = "everything works"
- no NaN/spikes; loss smooth across all stages
- MLA cache compression verified; MoE balanced + no dead experts; MTP head trains; Muon converges
- final round-trip (HF save/load/infer) clean

## Scale-up path (keep arch identical)
0.1B → 0.5B → 1B → 3B → 7B by growing d_model / n_layers / n_experts. μP carries HP.
Only scale after S0-S4 all green at 0.1B.

## Top risks
- **MLA decoupled-RoPE correctness** — trickiest; numeric check vs dense reference mandatory.
- **MoE collapse at tiny scale** — experts may die; mitigate with enough tokens + aux-loss-free bias (+ small aux-loss early if needed).
- **MTP complexity** — keep depth=1 for proof.
- **All-at-once instability** — incremental validation is non-negotiable.

## Compute (8×H200)
0.1B ≈ minutes/1B tokens → full S0-S4 validation (~8-10B tokens total) in a few hours. Cheap.
