#!/usr/bin/env bash
# exp062 iter — bigger sample (30GB) + kk-heavy mix → retrain 128K → full eval. Hit fertility gates.
#   screen -S tok62i -dm bash /root/til/exp062/run_v2_iter.sh
set -e
export HF_TOKEN="$(cat /root/til/.hf_token 2>/dev/null)"
cd /root/til/exp062
PY=/root/til/venv/bin/python
LOG=/root/til/exp062/run_iter.log
echo "=== iter START $(date -u) ===" >> "$LOG"
# real agentic/thinking/diff/md slice (2.4 GB ≈ 8% of 30 GB) — used by build_tok_sample
$PY build_agentic_real.py --out /root/til/exp062/agentic_real.txt --gb 2.4 >> "$LOG" 2>&1
echo "--- agentic_real done $(date -u) ---" >> "$LOG"
$PY build_tok_sample.py --out /root/til/exp062/sample2 --gb 30 >> "$LOG" 2>&1
echo "--- sample2 done $(date -u) ---" >> "$LOG"
$PY train_tok_v2.py --sample /root/til/exp062/sample2 --out /root/til/exp062/tok_A2 \
    --vocab 131072 --digits individual >> "$LOG" 2>&1
echo "--- A2 trained $(date -u) ---" >> "$LOG"
$PY eval_full.py --tok /root/til/exp062/tok_A2/tokenizer.json --sample /root/til/exp062/sample2 >> "$LOG" 2>&1
echo "=== iter END $(date -u) ===" >> "$LOG"
