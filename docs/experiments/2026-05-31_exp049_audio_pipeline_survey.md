# exp049 — Audio Pipeline Model Survey

**Date:** 2026-05-31
**Type:** Research survey (no training, no PoC run)
**Status:** ✅ Complete
**Design spec:** [`docs/superpowers/specs/2026-05-31-exp049-audio-pipeline-survey-design.md`](../superpowers/specs/2026-05-31-exp049-audio-pipeline-survey-design.md)
**Full candidate tables:** [`docs/doctrine/model-candidates-audio-v1.md`](../doctrine/model-candidates-audio-v1.md)

## Goal

Find/rank **world open-weight** models (released ~last 12 months) for a pipeline `audio → ASR → speaker diarization → summary` on **mixed Kazakh + Russian + Kazakh-Russian code-switching** speech. Two hardest axes: diarization quality, and KK/RU/code-switch language handling. Closed/API and our own (weak) omniaudio excluded.

## Method

Two adversarially-verified deep-research passes:
- Pass 1 (104 agents, 2.93M tokens): ASR + diarization + adversarial Kazakh-verification. 25 claims verified, 23 confirmed / 2 killed.
- Pass 2 (13 agents, 0.51M tokens): per-model Kazakh verification of 7 omni audio-LLMs + 6 summarization LLMs + kz-llm-lb leaderboard.

Rule: a `multilingual` label was never accepted as Kazakh support without a benchmark or explicit audio-language listing.

## Key findings

1. **Generic multilingual models exclude Kazakh, but dedicated Kazakh checkpoints already exist.** Canary, Parakeet, Qwen3-ASR, Voxtral, Phi-4, Ultravox — Russian yes, Kazakh 0×. BUT **ready-to-use Kazakh/bilingual ASR checkpoints exist** — no training needed to start (3rd research pass).
2. **🥇 NVIDIA `stt_kk_ru_fastconformer_hybrid_large`** — joint **KK+RU**, **CC-BY-4.0 (commercial)**, **4.43% WER** KSC2-read / 15.25% spontaneous, 115M, ready. Solves the Kazakh problem AND the license trap in one tiny model. MIT alternative: `abilmansplus/whisper-turbo-kaz-rus-v1` (Whisper LoRA, KK+RU, FLEURS-kaz 13.6%).
3. **All 7 open omni audio-LLMs have zero Kazakh audio** → cascade mandatory; omni only serves Russian (Qwen3-Omni-30B).
4. **Best open diarizer = DiariZen v2** (13.3% DER, beats pyannote 3.1 on all 7 benchmarks) but **CC-BY-NC**. Permissive alt = NVIDIA Sortformer (English-trained, 4-spk cap).
5. **Summarization:** verified-Kazakh LLMs (Sherkala-8B, ISSAI KazLLM 8B/70B) are CC-BY-NC; only Apache option (Qwen3-32B) has unverified Kazakh.
6. **KK-RU code-switching is benchmarked nowhere** → bilingual ASR handles it mechanically but no CS-WER exists → **the one genuinely open problem and our publishable niche.**

## Recommendation

**CASCADE (ready to build NOW, no training):**
- ASR: **NVIDIA `stt_kk_ru_fastconformer_hybrid_large`** (CC-BY-4.0, KK+RU, 4.43% KSC2) — or `abilmansplus/whisper-turbo-kaz-rus-v1` (MIT) for Whisper ecosystem
- Diarization: **DiariZen v2** (CC-BY-NC) — or Sortformer if commercial
- Summary: **ISSAI KazLLM-8B / Sherkala-8B** (CC-BY-NC) — or Qwen3-32B (Apache) if commercial, after a KK eval

**OMNI:** not recommended (no Kazakh audio support). Qwen3-Omni-30B only for a Russian-only variant.

## Follow-up experiments (proposed)

- **exp050:** fine-tune Whisper-large-v3 on full KSC2; measure WER on KK, RU, and a held-out KK-RU code-switch split.
- **exp051:** benchmark DiariZen v2 vs Sortformer DER on Kazakh/Russian audio (KSC2 multi-speaker + exp037/038 YouTube data).
- **exp052:** evaluate Qwen3-32B (Apache) Kazakh+Russian summarization to escape the non-commercial license trap.
