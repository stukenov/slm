#!/usr/bin/env bash
# exp051 — macOS / Apple Silicon native env for the KK-RU audio cascade.
#
# Single uv venv (Python 3.12) holding BOTH stacks so they share one torch:
#   - MLX     -> FastConformer ASR, Metal/ANE accelerated (Apple Silicon only)
#   - torch   -> pyannote speaker diarization, MPS accelerated
# Summary stays external (codex CLI) — no local LLM, keeps RAM free on 8 GB Macs.
#
# Python 3.14 (the system default here) has no torch/mlx wheels yet -> pin 3.12.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
VENV="$HERE/.venv_mac"
PY="${EXP051_PY:-3.12}"

echo "[setup] creating venv ($PY) at $VENV"
uv venv --python "$PY" "$VENV"

PYBIN="$VENV/bin/python"

echo "[setup] MLX ASR stack"
uv pip install --python "$PYBIN" mlx parakeet-mlx soundfile huggingface_hub

echo "[setup] torch + pyannote diarization stack"
uv pip install --python "$PYBIN" torch torchaudio "pyannote.audio>=3.1"

echo "[setup] sanity"
"$PYBIN" - <<'PY'
import mlx.core as mx, torch
print("mlx metal :", mx.metal.is_available())
print("torch mps :", torch.backends.mps.is_available())
import parakeet_mlx, pyannote.audio
print("parakeet-mlx + pyannote import OK")
PY

echo "[setup] done. activate: source $VENV/bin/activate"
