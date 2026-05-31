# exp050 — Audio Pipeline PoC (KK-RU cascade, validated on real podcast)

**Date:** 2026-05-31
**Type:** Proof-of-concept (no training — uses ready open-weight checkpoints from exp049)
**Status:** ✅ Full cascade working end-to-end on the hardest real RU-KK code-switch podcast
**Builds on:** [exp049 survey](2026-05-31_exp049_audio_pipeline_survey.md) · [model-candidates-audio-v1](../doctrine/model-candidates-audio-v1.md)
**Scripts:** `scripts/exp050/`

## Goal

Stand up and validate the full pipeline `audio → ASR → speaker diarization → speaker-labeled transcript → summary` on real, hard Kazakh-Russian code-switching audio, using ready open-weight models (no training).

## Stack (validated)

| Stage | Model / tool | License | Result |
|-------|--------------|---------|--------|
| **ASR** | `nvidia/stt_kk_ru_fastconformer_hybrid_large` (115M, NeMo) | CC-BY-4.0 | ✅ clean KK↔RU code-switch |
| ASR (rejected) | `abilmansplus/whisper-turbo-kaz-rus-v1` (LoRA) | MIT | ❌ collapsed into "вот-вот-вот…" repetition loop |
| **Diarization** | `pyannote/speaker-diarization-3.1` | gated | ✅ 6 speakers, 220 turns |
| **Transcript** | per-diarization-turn ASR → SRT + plain TXT | — | ✅ exact speaker↔text alignment |
| **Summary** | codex CLI (external) | — | ✅ coherent RU summary + self-diagnosed ASR errors |
| Normalization | Qwen2.5-7B-Instruct (punct+caps) | Apache | tested, then dropped per user (raw → codex) |

## Environment (kaznu, rebuilt after wipe)

2× A10 + driver 580. Two venvs: `.venv` (torch 2.6+cu124, transformers 5.9, peft, pyannote.audio 4.0.4) and `.venv_nemo` (NeMo ASR). HF auth restored. deno installed for yt-dlp.

## Method

1. Download podcast audio — **must download off datacenter IP** (kaznu's IP is hard bot-blocked by YouTube even with updated yt-dlp + deno + alternate player clients). Downloaded on a residential Mac via `--cookies-from-browser chrome`, then scp to kaznu.
2. ASR A/B on a 10-min clip of the "hardest" podcast (`D3C8Yckcaa8`).
3. Diarization (pyannote) → merge.
4. Better architecture: **diarize first, then ASR per speaker-turn** (`srt_from_diar.py`) → accurate speaker↔text alignment + natural cue lengths.
5. Output plain TXT (`[hh:mm:ss] SPEAKER_XX: text`) — best format for feeding an LLM (SRT's numbering/arrows are noise for an LLM; TXT/JSON win for summarization, WebVTT for video).
6. Summary via codex CLI in a separate folder (`~/codex_summary/`).

## Key findings

1. **NVIDIA FastConformer wins decisively** on real spontaneous code-switch; whisper-turbo-kaz-rus looped/hallucinated — confirming the exp049 risk that benchmark WER on clean read speech ≠ real-world behavior.
2. **The cascade works:** raw (unpunctuated, lowercase) ASR + diarization gives an LLM enough signal for a coherent summary. The summarizer (codex) even self-diagnosed ASR garbage (`консел`←cancel, `чтағы басқаы`) and diarization overlap errors.
3. **Output format:** plain TXT is the right transcript format for LLM summarization; SRT only for video subtitles.
4. **transformers 5.x gotcha:** `apply_chat_template(return_tensors="pt")` now returns a BatchEncoding (dict), not a tensor → must use `return_dict=True` + `generate(**inp)` (matches the CLAUDE.md transformers-5.1 warning).
5. **YouTube on datacenter IPs is hard-blocked** — download on a residential IP and transfer.

## Limitations / next (exp051)

- ASR chunk/turn boundaries cut words → chunk on VAD, or use word-level timestamps.
- Diarization produces overlapping cues (real overlapped speech) → DiariZen v2 (better DER + overlap) once installed from source.
- Raw ASR has recognition errors on the hardest segments → optional KK-RU PnC/post-correction (though codex tolerated it).
- Only a 10-min clip was A/B-tested; full-podcast run done as the final exp050 deliverable.

## Artifacts

- `scripts/exp050/` — download_podcast.sh, asr_nemo.py, asr_whisper.py, diarize.py, merge.py, srt_from_diar.py, normalize.py, summarize.py, run_pipeline.sh
- kaznu `/root/exp050/results/` — asr_nemo.json, diar.json, podcast_jest.srt, podcast_jest.txt
- `~/codex_summary/` — transcript.txt, summary.md (codex)
