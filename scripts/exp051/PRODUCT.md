# ➡ Product moved out: `~/QazSync`

The native Swift macOS app (formerly `scripts/exp051/QazSpeechMac/`) is now its **own repo**
at **`~/QazSync`** — separating the shippable **product** from this **AI experiment**.

The symlink `QazSpeechMac → ~/QazSync` (in this folder) keeps old paths resolving.

## What lives where

| | Experiment (here, `~/slm/scripts/exp051`) | Product (`~/QazSync`) |
|---|---|---|
| ASR model R&D | ✅ NeMo→CoreML/MLX export, validation | — |
| MLX model | ✅ `models/stt_kk_ru_fastconformer_mlx` | — |
| CoreML validation | ✅ `models/validation_exp050_clip.json` | — |
| **Shipped CoreML model** | produced here, then copied → | ✅ `models/stt_kk_ru_fastconformer_ctc_e2e.mlpackage` + `vocab.txt` + `coreml_meta.json` |
| Swift app | — | ✅ `Sources/`, `Tests/`, `Package.swift` |
| PDF tools | — | ✅ `tools/make_*.swift` |

## The link

- The product's CoreML model is an **output of this experiment's export pipeline**
  (`export_coreml.py`). If you re-export/improve the model, rebuild it here, then copy the
  `.mlpackage` + `vocab.txt` + `coreml_meta.json` into `~/QazSync/models/` and reinstall to
  `~/Library/Application Support/QazSpeech/models/`.
- Product build/run/conventions: see `~/QazSync/CLAUDE.md`.
- Experiment write-up: [docs/experiments/2026-05-31_exp051_macos_mlx_audio_port.md](../../docs/experiments/2026-05-31_exp051_macos_mlx_audio_port.md).
