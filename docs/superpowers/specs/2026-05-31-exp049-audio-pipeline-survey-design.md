# exp049 — Audio Pipeline Model Survey (Design Spec)

**Date:** 2026-05-31
**Type:** Research survey (no training, no PoC run)
**Next experiment id:** exp049

## 1. Goal

Survey and rank **world open-weight models** released in roughly the last 12 months (2025-05 → 2026-05) for a pipeline:

```
audio → ASR → speaker diarization → summary
```

Two hardest evaluation axes, weighted highest:
1. **Speaker diarization quality** — who spoke, separating speakers with maximum quality (DER, overlap handling).
2. **Mixed Russian + Kazakh + Kazakh-Russian code-switching** — real-world KZ speech mixes languages within and across utterances.

## 2. Decisions (locked)

| Decision | Choice |
|----------|--------|
| Deliverable | Ranked survey document (model-candidates style). No PoC run. |
| Model openness | **Open-weight only** (self-hostable). Exclude closed/API (Gemini, GPT-4o-audio, ElevenLabs, AssemblyAI, Soniox, etc). |
| Architecture coverage | **Both** — modular cascade AND end-to-end omni audio-LLM; recommend one at the end. |
| In-house omniaudio | **Excluded** (sozkz-core-omniaudio, ~21% WER — too weak per user). |
| Recency | Prefer releases ≤ ~12 months; note older-but-still-SOTA where relevant. |

## 3. Survey categories (open-weight)

| Stage | What we rank on | Seed candidates to investigate |
|-------|-----------------|--------------------------------|
| **ASR** (KK/RU/code-switch) | WER on KK, RU, and mixed; native code-switch ability | Whisper-large-v3 / -turbo, NVIDIA Canary-1B / Parakeet-tdt, Voxtral (Mistral), Qwen3-ASR, Meta MMS / Seamless-v2, ISSAI & community KK fine-tunes |
| **Diarization** | DER, overlap handling, language-agnostic | pyannote 3.1 / community-1, NVIDIA Sortformer / NeMo MSDD, 3D-Speaker, ReDimNet / WeSpeaker embeddings, sherpa-onnx |
| **Omni audio-LLM** (with KK) | audio understanding + Kazakh, ASR+QA+summary in one model | Qwen3-Omni / Qwen2.5-Omni, Phi-4-multimodal, MiniCPM-o 2.6, Gemma-3n (audio), Ultravox, Kimi-Audio, Step-Audio 2, GLM-4-Voice |
| **Summarization** (KK/RU) | abstractive summary quality in KK + RU | Qwen3, Gemma-3, Llama-3.x, ISSAI Sherkala / KazLLM, Aya-Expanse |

## 4. Ranking criteria (weighted)

- **Kazakh support** — critical. Verified, not just a `kk` tag.
- **Russian + Kazakh-Russian code-switch** — critical.
- **Diarization DER / overlap** — critical for the diarization stage.
- **License** — MIT / Apache-2.0 preferred (project ships MIT/gated).
- **Self-host feasibility** — note VRAM / compute (reference: 2× A10 24 GB), but size is not a hard filter ("без разницы размер").
- **Recency** — ≤ ~12 months preferred.
- **Evidence** — benchmark numbers or paper. Kazakh claims are cross-checked adversarially (many models overstate `kk` support).

## 5. Method / sources

- HF Hub API filtered by date, language (`kk`, `ru`), and task (ASR / audio-text-to-text / diarization / summarization).
- arXiv / HF paper pages for SOTA claims.
- Leaderboards: Open ASR Leaderboard, HF leaderboards, public DER benchmarks.
- Model cards + reported metrics.
- **Adversarial verification of Kazakh support**: do not trust a `kk` language tag without a corroborating benchmark, dataset, or paper. Flag unverified claims.

## 6. Output artifacts

- `docs/doctrine/model-candidates-audio-v1.md` — ranked tables per stage + a recommended **cascade stack** and a recommended **omni stack**, with the cross-checked Kazakh verdict per model.
- `docs/experiments/2026-05-31_exp049_audio_pipeline_survey.md` — experiment card (goal, method, findings summary, links).
- This spec.

## 7. Out of scope

- Closed / API models.
- The in-house omniaudio family.
- Any training / fine-tuning.
- Real PoC inference run (survey only — a follow-up experiment if a stack is chosen).

## 8. Risks / flags

- **R1 — overstated Kazakh support:** mitigated by adversarial cross-checking (criterion in §4, method in §5).
- **R2 — recency beyond knowledge cutoff (Jan 2026):** mitigated by live web + HF Hub lookups, not relying on memory for 2026 releases.
- **R3 — code-switch is rarely benchmarked:** few models report KK-RU code-switch numbers; where absent, infer from multilingual coverage and flag as unverified.
