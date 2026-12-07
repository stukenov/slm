#!/usr/bin/env bash
# MADLAD-400 kk v1.5 + Leipzig wiki → clean_par → pack_par → publish (clean + tokenized).
#   screen -S mdproc -dm bash /root/til/exp055/run_madlad_proc.sh
export HF_TOKEN="$(cat /root/til/.hf_token 2>/dev/null)"
LOG=/root/til/proc_madlad.log
echo "=== madlad+leipzig proc START $(date -u) ===" >> "$LOG"
/root/til/venv/bin/python /root/til/exp055/clean_par.py \
  --in /root/til/proc_in_md --out /root/til/exp055_clean_madlad --procs 14 >> "$LOG" 2>&1
echo "--- clean done $(date -u) ---" >> "$LOG"
/root/til/venv/bin/python /root/til/exp057/pack_par.py \
  --in /root/til/exp055_clean_madlad --tokenizer /root/til/exp056_tok/tokenizer.json \
  --out /root/til/exp057_tok_madlad --procs 12 >> "$LOG" 2>&1
echo "--- pack done $(date -u) ---" >> "$LOG"
/root/til/venv/bin/python /root/til/exp053/publish_to_hf.py \
  --local /root/til/exp055_clean_madlad --repo TilQazyna/Til-corpus-clean-kk-madlad-v0 \
  --allow "*.jsonl.gz,*.md" >> "$LOG" 2>&1
/root/til/venv/bin/python /root/til/exp053/publish_to_hf.py \
  --local /root/til/exp057_tok_madlad --repo TilQazyna/Til-corpus-tokenized-kk-madlad-v0 \
  --allow "*.npy,*.md" >> "$LOG" 2>&1
echo "=== madlad+leipzig proc END $(date -u) ===" >> "$LOG"
