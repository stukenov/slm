#!/usr/bin/env bash
# exp053b extras → обработка цепочкой: clean_par → dedup_against(vs 8.4B) → pack_par.
#   screen -S proc -dm bash /root/til/exp055/run_extra_proc.sh
export HF_TOKEN="$(cat /root/til/.hf_token 2>/dev/null)"
LOG=/root/til/proc_extra.log
echo "=== proc extra START $(date -u) ===" >> "$LOG"
/root/til/venv/bin/python /root/til/exp055/clean_par.py \
  --in /root/til/exp053b_kk_extra --out /root/til/exp055_clean_extra --procs 14 >> "$LOG" 2>&1
echo "--- clean done $(date -u) ---" >> "$LOG"
/root/til/venv/bin/python /root/til/exp055/dedup_against.py \
  --ref /root/til/exp055_clean_kk_v1 --in /root/til/exp055_clean_extra \
  --out /root/til/exp055_clean_extra_dedup >> "$LOG" 2>&1
echo "--- dedup done $(date -u) ---" >> "$LOG"
/root/til/venv/bin/python /root/til/exp057/pack_par.py \
  --in /root/til/exp055_clean_extra_dedup --tokenizer /root/til/exp056_tok/tokenizer.json \
  --out /root/til/exp057_tok_extra --procs 8 >> "$LOG" 2>&1
echo "=== proc extra END $(date -u) ===" >> "$LOG"
