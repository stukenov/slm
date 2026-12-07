#!/usr/bin/env bash
# exp053 — environment setup on kaznu (qazyna-126, minimal OS after 2026-05-31 wipe).
# Idempotent. Run as root on kaznu:  bash /root/til/exp053/setup_kaznu.sh
set -u
ROOT=/root/til
mkdir -p "$ROOT" "$ROOT/exp053_kk_raw"
cd "$ROOT"

echo "== ensure python venv tooling =="
apt-get install -y python3-venv python3-pip >/dev/null 2>&1 || echo "(apt skipped/failed — will try system pip)"

echo "== create venv =="
if [ ! -d "$ROOT/venv" ]; then
  python3 -m venv "$ROOT/venv" 2>/dev/null || echo "(venv create failed — using system pip3)"
fi
if [ -d "$ROOT/venv" ]; then
  # shellcheck disable=SC1091
  . "$ROOT/venv/bin/activate"
  PY="$ROOT/venv/bin/python"
else
  PY="python3"
fi

echo "== install deps =="
"$PY" -m pip install -q -U pip
"$PY" -m pip install -q -U "datasets>=2.20,<3" "huggingface_hub>=0.25" pyyaml zstandard

echo "== versions =="
"$PY" - <<'EOF'
import datasets, huggingface_hub, sys
print("python   :", sys.version.split()[0])
print("datasets :", datasets.__version__)
print("hf_hub   :", huggingface_hub.__version__)
EOF

echo "== HF token (optional, needed for gated CulturaX/OSCAR) =="
if [ -f "$ROOT/.hf_token" ]; then
  echo "token file present → export HF_TOKEN before running for gated sources"
else
  echo "no $ROOT/.hf_token — non-gated sources still work; scp token for gated ones"
fi

echo
echo "DONE. To collect:"
echo "  export HF_TOKEN=\$(cat $ROOT/.hf_token 2>/dev/null)"
echo "  $PY $ROOT/exp053/collect_kk.py --out $ROOT/exp053_kk_raw"
