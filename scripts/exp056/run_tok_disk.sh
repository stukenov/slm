#!/usr/bin/env bash
# exp056 — tokenizer from on-disk kk/ru + streamed en/code/math (no collector contention).
#   screen -S exp056 -dm bash /root/til/exp056/run_tok_disk.sh
export HF_TOKEN="$(cat /root/til/.hf_token 2>/dev/null)"
LOG=/root/til/exp056_tok/build_disk.log
mkdir -p /root/til/exp056_tok
echo "=== exp056 tokenizer (disk+stream) START $(date -u) ===" >> "$LOG"
/root/til/venv/bin/python /root/til/exp056/build_tokenizer_disk.py \
  --out /root/til/exp056_tok \
  --publish TilQazyna/Til-vocab-morphbpe-96k-kkrumix-v1 "$@" >> "$LOG" 2>&1
echo "=== exp056 tokenizer (disk+stream) END $(date -u) rc=$? ===" >> "$LOG"
