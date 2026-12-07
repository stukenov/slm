#!/usr/bin/env bash
# exp053 — launch full KK collection on kaznu. Run under screen:
#   screen -S exp053 -dm bash /root/til/exp053/run_full.sh
export HF_TOKEN="$(cat /root/til/.hf_token 2>/dev/null)"
LOG=/root/til/exp053_kk_raw/collect.log
mkdir -p /root/til/exp053_kk_raw
echo "=== exp053 collect START $(date -u) ===" >> "$LOG"
/root/til/venv/bin/python /root/til/exp053/collect_kk.py --out /root/til/exp053_kk_raw "$@" >> "$LOG" 2>&1
echo "=== exp053 collect END $(date -u) rc=$? ===" >> "$LOG"
