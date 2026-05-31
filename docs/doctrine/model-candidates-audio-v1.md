# Model Candidates — Audio Pipeline (v1)

**For:** exp049 — `audio → ASR → speaker diarization → summary` for **mixed Kazakh + Russian + Kazakh-Russian code-switching** speech.
**Date:** 2026-05-31
**Scope:** WORLD open-weight, self-hostable models released ~last 12 months (mid-2025 → mid-2026). Closed/API models excluded. In-house omniaudio excluded.
**Method:** Two adversarially-verified deep-research passes (104 + 13 agents, ~3.4M tokens, 25 + 13 verified claims). Every Kazakh claim cross-checked against primary sources (model cards, arXiv). A `multilingual` label was NEVER accepted as Kazakh support without a benchmark or an explicit audio-language listing.

---

## TL;DR — the three truths

1. **Generic "multilingual" models exclude Kazakh** — but **dedicated open Kazakh checkpoints exist and are good.** Every Western/Chinese *multilingual* ASR/audio-LLM (Canary, Parakeet, Qwen3-ASR, Voxtral, Phi-4, Ultravox) supports Russian but NOT Kazakh. HOWEVER, **ready-to-use Kazakh and bilingual Kazakh-Russian ASR checkpoints already exist** (NVIDIA, MMS, Seamless, ISSAI/community Whisper, wav2vec2-XLSR) — **no training required to start.** See §1b.
2. **The best ready pick is bilingual + commercially licensed:** **NVIDIA `stt_kk_ru_fastconformer_hybrid_large`** — joint KK+RU, **CC-BY-4.0 (commercial OK)**, KSC2-read **4.43% WER**, 115M, runs anywhere. This solves the Kazakh problem AND the license trap in one model.
3. **End-to-end omni is still a dead end for Kazakh.** All 7 open omni audio-LLMs have zero Kazakh audio. → **Cascade is mandatory.** Code-switch (KK-RU intra-utterance) remains the only genuinely unsolved/un-benchmarked axis.

---

## 1. ASR (Kazakh + Russian + code-switch)

| Model | Size | License | Released | RU audio | KK audio | KK-RU code-switch | 2×A10? |
|-------|------|---------|----------|----------|----------|-------------------|--------|
| **Whisper-large-v3 (+ KSC2 fine-tune)** | 1.55B | MIT | base 2023; KK FT 2026 | yes | ✅ **verified via FT only** | ⚠️ via KSC2 data | yes (bf16) |
| Whisper-large-v3-**Turbo** (+FT) | 0.8B | MIT | 2024 | yes | ⚠️ weak (81% zero-shot KSC2) | ⚠️ | yes |
| NVIDIA Canary-1B-v2 | 1B | CC-BY-4.0 | 2025-09 | ✅ (6.90 FLEURS) | ❌ **none** (25 EU langs) | ❌ | yes |
| NVIDIA Parakeet-TDT-0.6B-v3 | 0.6B | CC-BY-4.0 | 2025 | ✅ | ❌ none | ❌ | yes |
| Qwen3-ASR (1.7B / 0.6B) | ≤1.7B | Apache-2.0 | 2026 | ✅ benchmarked | ❌ **none** (52 langs, 0 Kazakh) | ❌ | yes |
| Mistral Voxtral Small/Mini | 24B / 3B | Apache-2.0 | 2025-07 | ❓ not in launch set | ❌ none | ❌ | Mini yes / 24B quant |
| Meta MMS / Seamless | var | CC-BY-NC | 2023-24 | yes | tag only, unverified | ❌ | yes |

**Verified Kazakh numbers (ISSAI, arXiv 2603.00961, proof-of-concept):** Whisper-large-v3-Turbo fine-tuned on Songs+CommonVoice+FLEURS → **27.6% WER** (Common Voice KK), **11.8%** (FLEURS KK), **39.3%** (KSC2, vs 81.2% zero-shot). Below production grade; strongest results need the full **~1,100h KSC2** corpus, not exploited in that paper.

**Anchor dataset — ISSAI KSC2** (`issai/Kazakh_Speech_Corpus_2`, Interspeech 2022, DOI 10.21437/Interspeech.2022-421): ~1,200h / 600k+ utterances, manually transcribed, **the only verified open dataset that explicitly contains KK-RU code-switching** (per-source CS rate in Table 1). This is the foundation for any genuine Kazakh+code-switch ASR.

**Verdict:** generic multilingual ASR (Canary/Parakeet/Qwen3-ASR/Voxtral) covers Russian but **fails entirely on Kazakh**. BUT you do **not** need to fine-tune from scratch — ready Kazakh/bilingual checkpoints already exist (§1b).

## 1b. ASR — ready-to-use Kazakh / Kazakh-Russian checkpoints (THE practical answer)

These are downloadable, no-training-needed checkpoints with **adversarially-verified** Kazakh WER on named test sets. Ranked by usefulness for the KK/RU/code-switch target:

| Model | KK WER (test set) | RU | Code-switch | License | Size | Notes |
|-------|-------------------|----|-----|---------|------|-------|
| 🥇 **NVIDIA `stt_kk_ru_fastconformer_hybrid_large`** | **4.43%** KSC2-read · 15.25% KSC2-spont · 7.08% KSD · 15.48% CV17 | ✅ 6.29% CV12 · 2.46% Golos | ⚠️ joint kk+ru vocab (mechanical), no CS-WER | ✅ **CC-BY-4.0 (commercial)** | 115M (NeMo) | **best pick** — bilingual, commercial, tiny, ready |
| 🥈 **`abilmansplus/whisper-turbo-kaz-rus-v1`** | 13.34% CV-kaz · **13.60% FLEURS-kaz** · 8.92% KSC2 | ✅ 20.73% CV-rus · 16.34% FLEURS-rus | ⚠️ joint KK+RU LoRA | ✅ **MIT** | ~809M + LoRA | Whisper ecosystem, MIT, 2025-12 |
| `abilmansplus/whisper-turbo-ksc2` | **9.16%** KSC2 | ❌ | ❌ KK-only | ✅ MIT | ~809M | best KK-only Whisper |
| `facebook/mms-1b-all` (load `kaz` adapter) | **CER 3.1%** FLEURS-kk | ❌ (per-lang adapter) | ❌ monolingual | ⚠️ CC-BY-NC | 1B | excellent CER, no RU/CS |
| `facebook/seamless-m4t-v2-large` | 13.7% WER CV-kk (zero-shot) | ✅ | ❌ no CS number | ⚠️ CC-BY-NC | 2.31B | zero-shot, also does S2TT |
| `aismlv/wav2vec2-large-xlsr-kazakh` | 19.65% KSC-v1.1 | ❌ | ❌ | ✅ **Apache-2.0** | 315M | most-downloaded KK ASR, monolingual |
| ISSAI Soyle (`issai/soyle_onnx`) | ~27% (claimed, unverified) | ✅ multiling | ⚠️ kk+ru in vocab | ❓ no license on HF | ~1.5B | Whisper-large multiling, weak card |
| `akuzdeuov/whisper-base.kk` | 15.36% KSC2 | ❌ | ❌ | ✅ Apache | 72M | tiny, CPU-able |

**Bottom line:** start with **NVIDIA `stt_kk_ru_fastconformer_hybrid_large`** (bilingual, commercial, 4.43% KSC2) for the cascade; if you want the Whisper ecosystem / MIT, use **`abilmansplus/whisper-turbo-kaz-rus-v1`**. Fine-tuning Whisper-large-v3 on full KSC2 is now an *optimization* (exp050), not a prerequisite. ISSAI's larger Soyle/whisper-small/medium.kk variants are gated/unverified.

## 2. Speaker diarization

| Model | DER (overall) | Overlap / max spk | License | KK/RU verified | 2×A10? |
|-------|---------------|-------------------|---------|----------------|--------|
| **DiariZen v2** (`BUT-FIT/diarizen-wavlm-large-s80-md-v2`) | **13.3%** (best open) | up to 4 ovl spk | ⚠️ **CC-BY-NC-4.0** (weights) | no (lang-agnostic) | yes |
| Closed PyannoteAI (reference only) | 11.2% | — | closed | no | n/a |
| Pyannote 3.1 | ~22–25% on AMI/DIHARD | yes | MIT-ish | no | yes |
| NVIDIA Streaming Sortformer 4spk v2 | 7.0% ALI / fast (~210× RTF) | **hard cap 4 spk**, English-trained | permissive (NVIDIA) | ❌ warns non-English degrades | yes |

DiariZen beats Pyannote 3.1 on **all 7** head-to-head benchmarks (AMI 13.9 vs 22.4, DIHARD3 14.5 vs 21.7, AliMeeting 10.8 vs 24.4, MSDWild 15.8 vs 25.3, VoxConverse 9.1 vs 11.3) — arXiv 2509.26177 names it "the open-source alternative." **License is the catch:** CC-BY-NC weights (code MIT). Permissive alternative = Sortformer, but English-trained, 4-speaker-capped, explicitly warns of non-English degradation.

**Verdict:** **DiariZen v2** for quality (accept non-commercial, or research use); **Sortformer** if a permissive license is mandatory (accept English-bias risk + 4-spk cap); **pyannote 3.1** as the permissive-but-weaker baseline. Diarization is acoustic/language-agnostic so it *should* transfer to KK/RU, but **DER on KK/RU is benchmarked nowhere → residual risk.**

## 3. Omni audio-LLMs (end-to-end, with Kazakh)

| Model | Size | License | Released | RU audio | **KK audio** | 2×A10? |
|-------|------|---------|----------|----------|--------------|--------|
| Qwen3-Omni-30B-A3B-Instruct | 30B MoE / 3B act | Apache-2.0 | 2025-09 | ✅ **verified** (in+out) | ❌ **none** (19 speech langs, KK excluded) | 4-bit AWQ only |
| Qwen2.5-Omni-7B | 10.7B | Apache-2.0 | 2025-03 | ❌ none | ❌ none (audio EN/ZH only) | AWQ yes |
| MiniCPM-o 2.6 | 8B | Apache-2.0 | 2025-01 | ❌ none | ❌ none (audio EN/ZH only) | yes (bf16) |
| Gemma-3n E4B | ~8B / 4B eff | Gemma (gated) | 2025-06 | ❌ none | ❌ none (no audio lang list) | yes |
| Kimi-Audio-7B-Instruct | 7B | MIT (wts) | 2025-04 | ❌ none | ❌ none (EN/ZH only by design) | yes |
| Step-Audio 2 mini | 8.3B | Apache-2.0 | 2025-08 | ❌ none | ❌ none (EN/ZH + dialects) | yes |
| GLM-4-Voice-9B | 9.5B | custom glm-4 | 2024-10 | ❌ none | ❌ none (EN/ZH only) | yes |

**Verdict:** **every open omni audio-LLM = zero Kazakh audio.** Best omni for **Russian audio only** is **Qwen3-Omni-30B-A3B** (verified RU speech-in/out, can do ASR+QA+summary in one model) — but it cannot touch Kazakh. The omni route **fails the core requirement** and is not recommended for this pipeline.

## 4. Summarization LLMs (Kazakh + Russian text)

| Model | Size | License | Released | KK text | RU text | 2×A10? | Note |
|-------|------|---------|----------|---------|---------|--------|------|
| **Sherkala-8B-Chat** (Inception/MBZUAI) | 8.3B | ⚠️ CC-BY-NC-SA-4.0, gated | 2025-02 | ✅ **verified SOTA@8B** (45.7 avg) | ✅ verified but **weak** | yes (1×A10) | beats ISSAI KazLLM-8B in KK |
| **ISSAI KazLLM-8B** (`issai/LLama-3.1-KazLLM-1.0-8B`) | 8B | ⚠️ CC-BY-NC-4.0 + Llama | 2024-12 | ✅ verified (43.7 avg, mid-tier) | ✅ verified (gen 4.88) | yes | English regressed |
| ISSAI KazLLM-70B | 70.5B | CC-BY-NC-4.0 | 2024-12 | ✅ verified (safest open KK) | ✅ verified (safest open RU) | ❌ 4-bit GGUF marginal | best KK quality, won't fit bf16 |
| Aya-Expanse-32B | 32.3B | CC-BY-NC-4.0 | 2024-10 | ❌ **NOT supported** (15.7%, outputs Kyrgyz) | ✅ verified | 4-bit only | reject for KK |
| **Qwen3-32B** | 32.8B | ✅ **Apache-2.0** | 2025-04 | ⚠️ claimed-unverified | ⚠️ claimed-unverified | 4-bit only | only permissive option |
| Gemma-3-27B-it | 27.4B | Gemma (gated) | 2025-03 | ⚠️ claimed-unverified | ⚠️ claimed-unverified | INT8/4-bit | named RU, KK implied |

**License tension (critical):** every **verified-Kazakh** summarizer is **non-commercial** (Sherkala, KazLLM 8B/70B = CC-BY-NC). The only **permissive (Apache-2.0)** option, **Qwen3-32B**, has **unverified** Kazakh. There is no open, permissively-licensed, *verified*-Kazakh summarizer.

**Note:** kz-transformers/kaz-llm-lb leaderboard public snapshot lists only closed API models (GPT-4o 0.728 top); open-model scores live in a gated dataset (401) — open rankings could not be independently pulled.

---

## Recommended stacks

### ✅ CASCADE (recommended — ready to build NOW, no training)

```
audio
 ├─ ASR:    NVIDIA stt_kk_ru_fastconformer_hybrid_large   [CC-BY-4.0, KK+RU, 4.43% KSC2]
 │            └ MIT alt: abilmansplus/whisper-turbo-kaz-rus-v1  (Whisper LoRA, KK+RU)
 ├─ Diar:   DiariZen v2 (WavLM-Large)   [CC-BY-NC]  ── or Sortformer [permissive] if commercial
 └─ Summary: ISSAI KazLLM-8B / Sherkala-8B  [CC-BY-NC]  ── or Qwen3-32B [Apache] if commercial (needs KK eval)
```

**Rationale:** a fully ready, evidenced KK+RU pipeline with **zero training to start**. The NVIDIA FastConformer is bilingual KK+RU, commercially licensed, 4.43% KSC2-read WER, and 115M (runs anywhere). DiariZen is the strongest open diarizer. KazLLM/Sherkala are the only verified KK summarizers.

**Commercial-clean variant (all permissive):** `whisper-turbo-kaz-rus-v1` [MIT] or NVIDIA FastConformer [CC-BY-4.0] → Sortformer [permissive] → Qwen3-32B [Apache, needs KK eval].

**Residual risks:**
- **Code-switching (KK-RU intra-utterance) is benchmarked nowhere** → bilingual models handle it mechanically but no model reports a CS-WER; must be measured on a held-out KSC2 code-switch split. **This is the one genuinely open problem → our publishable niche.**
- **Diarization DER on KK/RU is unmeasured** → acoustic transfer likely but unverified.
- **Best summarizer (KazLLM/Sherkala) is non-commercial**; Qwen3-32B (Apache) is the commercial fallback but KK is unverified.
- ASR WER is on read/clean speech (4.43% KSC2-read); spontaneous is worse (15.25%) — real YouTube/meeting audio will be closer to the spontaneous number.

### ❌ OMNI (not recommended)

```
Qwen3-Omni-30B-A3B-Instruct   [Apache, 4-bit on 2×A10]   — RUSSIAN audio only
```

**Rationale for rejection:** no open omni model supports Kazakh audio. Qwen3-Omni is excellent for **Russian-only** audio→summary in a single model, but on Kazakh segments it has no capability. Useful only as a **Russian-side fallback** or for a future Russian-only product — not for the mixed KK/RU target.

---

## Open questions → next experiments

1. Best achievable Whisper-large-v3 (full) WER on the complete ~1,100h KSC2 — does it reach production grade and preserve RU + code-switch segments?
2. What is the quantified KK-RU code-switch rate in KSC2 Table 1, and can a model report a code-switch-specific WER (not just overall KK WER)?
3. DiariZen v2 vs Sortformer **DER measured on Kazakh/Russian** audio (e.g. KSC2 multi-speaker / our exp037-038 YouTube data).
4. Does Qwen3-32B (Apache) have usable real-world Kazakh summarization, to escape the non-commercial license trap?

## Sources (primary, verified)

ASR/code-switch: arXiv 2603.00961 (ISSAI Whisper KK FT), 2509.14128 (Canary), 2601.21337 (Qwen3-ASR), 2510.06961 (Open ASR Leaderboard), Interspeech 2022 mussakhojayeva22 (KSC2), mistral.ai/news/voxtral. Diarization: arXiv 2509.26177, `BUT-FIT/diarizen-wavlm-large-s80-md-v2`, `nvidia/diar_streaming_sortformer_4spk-v2`. Omni: HF cards Qwen3-Omni/Qwen2.5-Omni/MiniCPM-o-2_6/gemma-3n-E4B/Kimi-Audio/Step-Audio-2-mini/glm-4-voice-9b + arXiv 2509.17765, 2503.20215, 2504.18425, 2507.16632. Summarization: arXiv 2503.01493 (Sherkala), 2502.12829 (KazMMLU), 2502.13640 (Qorǵau safety), HF `issai/LLama-3.1-KazLLM-1.0-8B/70B`, `CohereLabs/aya-expanse-32b`, `Qwen/Qwen3-32B`, `google/gemma-3-27b-it`, kz-transformers/kaz-llm-lb.
