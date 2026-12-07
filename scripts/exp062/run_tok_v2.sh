#!/usr/bin/env bash
# exp062 — build sample → train + eval tokenizer v2 variants → pick best by gates.
#   screen -S tok62 -dm bash /root/til/exp062/run_tok_v2.sh
set -e
export HF_TOKEN="$(cat /root/til/.hf_token 2>/dev/null)"
cd /root/til/exp062
PY=/root/til/venv/bin/python
LOG=/root/til/exp062/run.log
echo "=== exp062 START $(date -u) ===" >> "$LOG"

# 1. balanced sample (kk22/en28/ru18/code20/math7/agentic5, ~12 GB)
$PY build_tok_sample.py --out /root/til/exp062/sample --gb 12 >> "$LOG" 2>&1
echo "--- sample done $(date -u) ---" >> "$LOG"

# 2. variants: A=128K (recipe), B=100K (comparison) — both single-digit
for spec in "A 131072" "B 100000"; do
  set -- $spec; name=$1; vsz=$2
  echo "--- train $name vocab=$vsz $(date -u) ---" >> "$LOG"
  $PY train_tok_v2.py --sample /root/til/exp062/sample --out /root/til/exp062/tok_$name \
      --vocab $vsz --digits individual >> "$LOG" 2>&1
  echo "--- eval $name ---" >> "$LOG"
  $PY eval_tok.py --tok /root/til/exp062/tok_$name/tokenizer.json \
      --sample /root/til/exp062/sample >> "$LOG" 2>&1
  echo "--- eval_morph $name ---" >> "$LOG"
  $PY eval_morph.py --tok /root/til/exp062/tok_$name/tokenizer.json --n 3000 >> "$LOG" 2>&1
done
echo "=== exp062 END $(date -u) ===" >> "$LOG"
