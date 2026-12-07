#!/usr/bin/env bash
# exp054 — launch RU/EN/Code/Math collection on kaznu. Run under screen:
#   screen -S exp054 -dm bash /root/til/exp053/run_mix.sh
export HF_TOKEN="$(cat /root/til/.hf_token 2>/dev/null)"
LOG=/root/til/exp054_mix_raw/collect.log
mkdir -p /root/til/exp054_mix_raw
echo "=== exp054 collect START $(date -u) ===" >> "$LOG"
/root/til/venv/bin/python /root/til/exp053/collect_kk.py \
  --manifest /root/til/exp053/sources_mix.yaml \
  --out /root/til/exp054_mix_raw "$@" >> "$LOG" 2>&1
echo "=== exp054 collect END $(date -u) rc=$? ===" >> "$LOG"
