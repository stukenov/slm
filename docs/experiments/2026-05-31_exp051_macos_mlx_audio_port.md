# exp051 — macOS / Apple Silicon (M1) native port of the KK-RU audio cascade

**Date:** 2026-05-31
**Type:** Engineering port + native app (no training)
**Status:** ✅ Native Swift app builds & runs real ASR · ✅ **NeMo→CoreML export validated on the exp050 podcast (0.77% CER vs NeMo, ~125× realtime)** · ✅ NeMo→MLX runs on Metal (parity pending)
**Builds on:** [exp050 PoC](2026-05-31_exp050_audio_pipeline_poc.md) · [exp049 survey](2026-05-31_exp049_audio_pipeline_survey.md)
**Scripts:** `scripts/exp051/` · **App (PRODUCT, split out):** `~/QazSync` (own repo; see [scripts/exp051/PRODUCT.md](../../scripts/exp051/PRODUCT.md)). The `scripts/exp051/QazSpeechMac` symlink still resolves to it. This experiment produces the CoreML model the app ships.

## Goal

Move the exp050 cascade (`audio → ASR → diarization → transcript → summary`) off the
CUDA/kaznu server onto **macOS / Apple Silicon (M1)**, max-accelerated, **without Qwen**,
and ship the pipeline as a **pure-native Swift macOS app** with a **Liquid Glass** UI.

## Test machine

Apple **M1, 8 GB RAM**, macOS **26.5**, Swift **6.2.4** / Xcode **26.3**, SDK 26.2.
`uv` + Python 3.12 venv (system default Python 3.14 has no torch/mlx wheels).

## What maps to what

| Stage | exp050 (CUDA) | exp051 (M1, accelerated) | Result |
|-------|---------------|--------------------------|--------|
| **ASR** | `nvidia/stt_kk_ru_fastconformer_hybrid_large` (NeMo, CUDA) | same weights → **MLX** (Metal) or **CoreML** (ANE) | runs on Metal; parity pending |
| **Diarization** | `pyannote/speaker-diarization-3.1` (CUDA) | pyannote on **MPS** + native Swift VAD | works |
| **Summary** | codex CLI | codex CLI (no local LLM, 0 extra RAM) | works |

Env sanity on M1: `mlx.metal.is_available() = True`, `torch.backends.mps.is_available() = True`.

## NeMo → MLX conversion (the hard part — validated feasible)

`convert_nemo_to_mlx.py` extracts the `.nemo` (tar → `model_config.yaml` +
`model_weights.ckpt` + SentencePiece tokenizer) and dumps MLX safetensors **without
installing NeMo** (only torch + pyyaml + safetensors → lean env).

Confirmed architecture: **ConformerEncoder** `d_model=512`, `n_layers=17`, `rel_pos` +
**RNNTDecoder** with **TDT** durations `[0,1,2,3,4]` + **aux CTC**; 656 tensors, 458 MB fp32.

parakeet-mlx mirrors NeMo names, so conversion is an enumerable set of fixes (each found
by loading and reading the next error). Solved live, in order:

1. **RNNT LSTM naming** → `dec_rnn.lstm.0.{Wx,Wh,bias}` (MLX single bias = ih+hh).
2. **Conformer BatchNorm running stats** — MLX keeps them frozen/out of `.parameters()`;
   `load_weights(strict=False)` + `model.update(tree_unflatten(...))`.
3. **Conv weight layout** — `(O,I,H,W)→(O,H,W,I)`, `(O,I,k)→(O,k,I)`.
4. **Preprocessor buffers** dropped (parakeet recomputes its own mel).

→ Model **loads and runs end-to-end on Metal**: ≈**3.14 s** for 4.2 s audio on the M1.

⚠️ **Last mile:** transcription text is wrong (`'ендеше'` for clear Russian TTS) because
parakeet-mlx's mel frontend ≠ NeMo's `AudioToMelSpectrogramPreprocessor` (80 mel,
`per_feature` normalization, dither/preemphasis). Matching the frontend — or feeding
NeMo-computed mel features into the MLX encoder — is the remaining step before MLX ASR
is usable.

**Recommendation (now realized — see next section):** use **CoreML** as the ASR runtime.
NeMo's export embeds the exact frontend, sidesteps the MLX parity problem, and runs on the
Neural Engine. MLX stays the lighter alternative once its frontend is matched.

## NeMo → CoreML export (DONE — validated on the exp050 podcast)

`export_coreml.py` (in a separate `.venv_export`, NeMo 2.7.3 + coremltools 9.0) exports the
**CTC branch** (`encoder + ctc_decoder` — one forward pass, no autoregressive RNNT loop) to a
`.mlpackage`. Two variants:

- **mel-input** (`stt_kk_ru_fastconformer_ctc.mlpackage`): mel features → log-probs.
- **end-to-end** (`..._ctc_e2e.mlpackage`, `EXP051_RAW=1`): **raw 16 kHz audio → log-probs**,
  NeMo's `AudioToMelSpectrogramPreprocessor` (incl. **STFT**) baked into the CoreML graph — so
  the Swift app feeds raw samples and needs no feature code. **This is what the app ships.**

Conversion gotchas solved:
- CoreML can't run a CTC whose **output time-dim is data-dependent** (`RangeDim` →
  *"data-dependent shapes were disabled"* crash). → **fixed 30 s window** input `[1,80,3001]`
  / `[1,480000]`; callers pad/chunk to it.
- coremltools `_cast` does `int(np.array([T]))` which **numpy ≥2 forbids** → pin `numpy<2`.
- CoreML emits **Float16** logits → the Swift greedy decoder must read Float16 (reading as
  Float32 = garbage; this was the one real app-side bug, now fixed).

**Validation (`validate_coreml.py`, 12-min real RU-KK clip of `D3C8Yckcaa8`, 25×30 s chunks,
NeMo CTC = reference):**

| Model | CER vs NeMo | CoreML time / 730 s | RTF |
|-------|-------------|---------------------|-----|
| mel-input | **0.73%** | 2.9 s | 0.004 (~250×) |
| e2e (raw, frontend in-graph) | **0.77%** | 6.1 s | 0.008 (~125×) |

≈0.7% CER = the export is numerically faithful to NeMo. Code-switch transcribed cleanly
(*"корейский язык … съездить туда и почувствовать эту атмосферу"*, *"сол кездерде егорь крид
болсын"*). The **native Swift app** (`CoreMLFastConformerCTC`, `.computeUnits = .all`) was then
run on the same clip and produced **identical** output — the full on-device path works.

## Native Swift app — `QazSpeechMac/`

**Pure Apple frameworks, zero third-party SwiftPM deps** ("чисто нативный swift"):
AVFoundation · CoreML · Accelerate · SwiftUI · Foundation. **Builds clean** (`swift build`,
18.6 s, Swift 6.2 / macOS 26).

- **Liquid Glass UI** (latest native effects): `.glassEffect(.regular, in:)`,
  `GlassEffectContainer`, `.buttonStyle(.glass)` over a tinted gradient backdrop.
- `ASREngine` protocol → `CoreMLFastConformerCTC` (loads `.mlpackage`, greedy CTC +
  SentencePiece) with a `NullASR` fallback (app runs diar-only without a model present).
- Native **energy-VAD diarizer** (RMS/ZCR features + cosine speaker clustering) as a
  no-dependency baseline; CoreML-pyannote is the documented accuracy upgrade.
- Summary shells out to **codex** via `Process` — no in-app LLM, keeps the 8 GB Mac free.
- Model drop-in: `~/Library/Application Support/QazSpeech/models/`.

## Key findings

1. **The stack is portable to M1.** Diarization (MPS) and summary (codex) move with no
   friction; ASR is the only real work, and its weights demonstrably load and execute on
   Metal — feasibility proven, not assumed.
2. **NeMo→MLX is near-turnkey** but needs 4 mechanical weight fixes + frontend parity.
   CoreML is the more robust native runtime because it carries the frontend.
3. **Pure-native Swift is viable end-to-end** — a no-third-party app with Liquid Glass
   builds and runs the orchestration on-device; only the ASR model file is external.
4. **8 GB RAM is the binding constraint** → sequential stages, external summary, no
   in-app 8B LLM (which also satisfies the "no Qwen" requirement for free).

## Limitations / next (exp052)

- CTC export only (greedy). RNNT/TDT branch (lower WER) would need 3-part encoder/decoder/joint
  export + a Swift beam loop — deferred.
- Fixed 30 s window wastes compute on short turns; add enumerated shapes (5/10/15/30 s) so the
  app picks the smallest fitting window.
- Swap the baseline VAD diarizer for a CoreML pyannote segmentation+embedding model.
- Optional: finish the MLX mel-frontend parity (lighter than CoreML once matched).
- Package `QazSpeechMac` as a signed `.app` (Xcode target) with entitlements.

## Artifacts

- `scripts/exp051/` — `setup_mac.sh`, `convert_nemo_to_mlx.py`, `asr_mlx.py`,
  `diarize_mac.py`, `srt_from_diar_mlx.py`, `summarize_codex.sh`,
  **`setup_export.sh`, `export_coreml.py`, `validate_coreml.py`**, `README.md`.
- `scripts/exp051/QazSpeechMac/` — native Swift app (Package.swift + `Sources/QazSpeech/`),
  ships the e2e CoreML model (loaded from `~/Library/Application Support/QazSpeech/models/`).
- CoreML models (gitignored, 214 MB): `models/stt_kk_ru_fastconformer_ctc{,_e2e}.mlpackage`
  + `vocab.txt` + `coreml_meta.json` + `validation_exp050_clip.json`.
- Config: `configs/experiments/exp051_macos_mlx_audio_port.yaml`.
