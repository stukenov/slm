#!/usr/bin/env bash
# exp056 — build the 96K tokenizer on kaznu (DATA-PREP, not model pretrain).
#   screen -S exp056 -dm bash /root/til/exp056/run_tok.sh
# Publish AFTER checking fertility:
#   /root/til/venv/bin/python /root/til/exp056/build_tokenizer.py --out /root/til/exp056_tok \
#     --publish TilQazyna/Til-vocab-morphbpe-96k-kkrumix-v1   # (re-runs; or add --publish here)
export HF_TOKEN="$(cat /root/til/.hf_token 2>/dev/null)"
LOG=/root/til/exp056_tok/build.log
mkdir -p /root/til/exp056_tok
echo "=== exp056 tokenizer build START $(date -u) ===" >> "$LOG"
/root/til/venv/bin/python /root/til/exp056/build_tokenizer.py \
  --out /root/til/exp056_tok --sample-mb 600 "$@" >> "$LOG" 2>&1
echo "=== exp056 tokenizer build END $(date -u) rc=$? ===" >> "$LOG"
