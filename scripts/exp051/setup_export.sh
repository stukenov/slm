#!/usr/bin/env bash
# exp051 — isolated venv for NeMo -> CoreML export (kept separate from .venv_mac
# so NeMo's torch pin can't disturb the MLX/pyannote env).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
VENV="$HERE/.venv_export"
uv venv --python 3.12 "$VENV"
PYBIN="$VENV/bin/python"
# nemo for the model graph; coremltools for the conversion.
uv pip install --python "$PYBIN" "nemo_toolkit[asr]" coremltools soundfile huggingface_hub
echo "[setup_export] done"
"$PYBIN" - <<'PY'
import nemo, coremltools
print("nemo", nemo.__version__, "| coremltools", coremltools.__version__)
PY
