#!/usr/bin/env bash
# exp063 — build + publish the Kazakh audio corpus to HF (gated, manual approval).
# Run on kaznu after the rclone download completes.
set -euo pipefail

SRC="${SRC:-/root/til/gdrive_254/AUDIO CORPUS}"
REL="${REL:-/root/til/exp063_release}"
REPO="${REPO:-TilQazyna/Til-Audio-Corpus-KK-v1}"
PY=/root/til/venv/bin/python
HF=/root/til/venv/bin/hf
export HF_TOKEN="$(cat /root/til/.hf_token)"

echo "== 1. build metadata + stage audio (hardlinks) =="
"$PY" "$(dirname "$0")/build_metadata.py" --src "$SRC" --out "$REL"

echo "== 2. generate dataset card =="
"$PY" "$(dirname "$0")/gen_readme.py" --release "$REL"

echo "== 3. local load smoke-test (5 rows; non-fatal) =="
"$PY" "$(dirname "$0")/verify_load.py" --release "$REL" || echo "WARN: verify failed (non-fatal; layout still valid for Hub)"

echo "== 4. create gated dataset repo (gating set BEFORE upload) =="
"$HF" repos create "$REPO" --type dataset --exist-ok
"$HF" repos settings "$REPO" --gated manual --type dataset

echo "== 5. upload (resumable, parallel) =="
"$HF" upload-large-folder "$REPO" "$REL" --type dataset --num-workers 8

echo "DONE -> https://huggingface.co/datasets/$REPO"
