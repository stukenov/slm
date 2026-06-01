# exp051 — macOS / Apple Silicon (M1) native audio cascade

Port of the exp050 KK-RU cascade (`audio → ASR → diarization → transcript → summary`)
to **macOS / Apple Silicon**, max-accelerated, **no Qwen**. Two deliverables:

1. **Python reference + model-conversion tooling** (MLX-accelerated, `.venv_mac`).
2. **The native Swift app** — split out into its own product repo at **`~/QazSync`**
   (was `QazSpeechMac/`; the `QazSpeechMac` symlink here still points to it). See
   [PRODUCT.md](./PRODUCT.md). This experiment produces the CoreML model that app ships.

Validated on this machine: **Apple M1, 8 GB RAM, macOS 26.5, Swift 6.2 / Xcode 26.3.**

## Stack (macOS mapping of exp050)

| Stage | exp050 (CUDA/kaznu) | exp051 (M1) | Accel | Status |
|-------|---------------------|-------------|-------|--------|
| ASR | NeMo FastConformer (CUDA) | parakeet-mlx (MLX) **or** CoreML | Metal/ANE | runs on Metal; frontend-parity pending (see below) |
| Diar | pyannote (CUDA) | pyannote (MPS) / native Swift VAD | MPS | works |
| Summary | codex CLI | codex CLI (no local LLM) | — | works, 0 extra RAM |

## Python side (`.venv_mac`)

```bash
bash setup_mac.sh                 # uv venv (py3.12): mlx + parakeet-mlx + torch + pyannote
source .venv_mac/bin/activate
export HF_TOKEN=$(cat ~/.cache/huggingface/token)
python convert_nemo_to_mlx.py     # nvidia/stt_kk_ru_fastconformer_hybrid_large .nemo -> MLX safetensors
python diarize_mac.py in.wav diar.json
python srt_from_diar_mlx.py in.wav diar.json out.srt out.txt
bash summarize_codex.sh out.txt   # -> ~/codex_summary_exp051/summary.md
```

### NeMo → MLX conversion findings (the hard part)

`convert_nemo_to_mlx.py` proves the NVIDIA KK-RU FastConformer **weights port to MLX**.
parakeet-mlx mirrors NeMo's module names, so only a small, enumerable set of tensors
needs translation. Solved live, in order of discovery:

1. **RNNT prediction LSTM** — PyTorch `weight_ih/hh_l0` + `bias_ih/hh_l0` → MLX
   `dec_rnn.lstm.0.{Wx,Wh,bias}` (single bias = ih+hh).
2. **Conformer BatchNorm running stats** — MLX `nn.BatchNorm` keeps `running_mean/var`
   frozen (out of `.parameters()`); load with `strict=False` then `model.update(...)`.
3. **Conv weight layout** — PyTorch `(O,I,H,W)`/`(O,I,k)` → MLX `(O,H,W,I)`/`(O,k,I)`.
4. **Preprocessor buffers** (`featurizer.fb/window`) — dropped; parakeet computes its own mel.

After (1)–(4) the model **loads and runs end-to-end on Metal** (≈3.1 s for 4.2 s audio
on M1). **Remaining last mile:** output tokens are wrong because parakeet-mlx's mel
frontend ≠ NeMo's (`AudioToMelSpectrogramPreprocessor`: 80 mel, `per_feature` norm,
dither/preemph). Matching the frontend (or feeding NeMo-computed features) is the
open step before MLX ASR is usable.

> **Production recommendation (realized):** the native app uses **CoreML** (below). NeMo's
> export bakes the exact frontend into the graph, sidestepping the MLX parity problem.

### NeMo → CoreML export (validated — what the app ships)

```bash
bash setup_export.sh                              # separate .venv_export: nemo + coremltools (numpy<2!)
source .venv_export/bin/activate
export HF_TOKEN=$(cat ~/.cache/huggingface/token)
python export_coreml.py                           # mel-input  -> models/stt_kk_ru_fastconformer_ctc.mlpackage
EXP051_RAW=1 python export_coreml.py              # raw-audio  -> ..._ctc_e2e.mlpackage (frontend in-graph)
python validate_coreml.py clip.wav --mlpackage models/stt_kk_ru_fastconformer_ctc_e2e.mlpackage --raw
```

Exports the **CTC branch** (one forward pass; greedy decode lives in the caller / Swift). Fixed
30 s window (CoreML rejects data-dependent CTC time-dims). **Validated on the exp050 podcast:
0.73% CER (mel) / 0.77% CER (e2e) vs NeMo, ~125–250× realtime on M1.** Gotchas: pin `numpy<2`
(coremltools `_cast`), and CoreML emits **Float16** logits (read them as Float16, not Float32).

## Native Swift app (`QazSpeechMac/`)

Pure Apple frameworks — **no third-party SwiftPM deps**:
AVFoundation (decode→16 kHz mono) · CoreML+Accelerate (ASR) · SwiftUI **Liquid Glass**
(`.glassEffect`, `GlassEffectContainer`, `.buttonStyle(.glass)`) · Foundation `Process`→codex.

```bash
cd QazSpeechMac && swift build && swift run        # builds clean on Swift 6.2 / macOS 26
```

- `Audio.swift` — AVFoundation decode + resample to 16 kHz mono Float.
- `ASR.swift` — `ASREngine` protocol; `CoreMLFastConformerCTC` (loads a `.mlpackage`,
  greedy CTC + SentencePiece); `NullASR` fallback so the app runs diar-only without a model.
- `Diarizer.swift` — native energy-VAD + cheap RMS/ZCR speaker clustering (baseline;
  CoreML-pyannote is the accuracy upgrade).
- `Pipeline.swift` — orchestrator + SRT/TXT writers + `CodexSummarizer`.
- `QazSpeechApp.swift` — Liquid Glass SwiftUI UI.

Drop a CoreML model at `~/Library/Application Support/QazSpeech/models/`
(`stt_kk_ru_fastconformer.mlpackage` + `vocab.txt`) to enable real ASR.

## Constraints learned

- **8 GB RAM** → stages run sequentially; summary stays external (codex) — no in-app LLM.
- **Python 3.14** (system default) has no torch/mlx wheels → pin **3.12** in the venv.
- YouTube still hard-blocks datacenter IPs (irrelevant here; download is local on the Mac).
