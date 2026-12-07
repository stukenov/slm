#!/usr/bin/env bash
# exp062 variant C — REAL morpheme tokenizer: qazcorpora segment → boundary-constrained BPE.
#   screen -S tok62c -dm bash /root/til/exp062/run_morph_c.sh
set -e
export HF_TOKEN="$(cat /root/til/.hf_token 2>/dev/null)"
cd /root/til/exp062
PY=/root/til/venv/bin/python
LOG=/root/til/exp062/run_c.log
echo "=== C START $(date -u) ===" >> "$LOG"

# 0. wait for torch (pip_torch screen) — needed by qazcorpora BiLSTM
until $PY -c "import torch" 2>/dev/null; do sleep 15; done
echo "torch ready $(date -u)" >> "$LOG"

# 1. segment kk sample into morphemes (\x1F)  — needs sample/kk.txt (built by run_tok_v2)
until [ -s /root/til/exp062/sample/kk.txt ]; do sleep 30; done
$PY segment_kk_sample.py --in /root/til/exp062/sample/kk.txt \
    --out /root/til/exp062/sample_c/kk_seg.txt --max-gb 0.4 >> "$LOG" 2>&1
echo "--- kk segmented $(date -u) ---" >> "$LOG"

# 2. sample_c = kk_seg + the other domains (symlinks)
cd /root/til/exp062/sample_c
for d in en ru code math agentic; do ln -sf /root/til/exp062/sample/$d.txt .; done
cd /root/til/exp062

# 3. train morpheme-constrained BPE (Split on \x1F → merges never cross morpheme)
$PY train_tok_v2.py --sample /root/til/exp062/sample_c --out /root/til/exp062/tok_C \
    --vocab 131072 --digits individual --morph-split >> "$LOG" 2>&1
echo "--- C trained $(date -u) ---" >> "$LOG"

# 4. eval: fertility + structural + MORPHEME (with --segment, the real C pipeline)
$PY eval_tok.py --tok /root/til/exp062/tok_C/tokenizer.json --sample /root/til/exp062/sample >> "$LOG" 2>&1
$PY eval_morph.py --tok /root/til/exp062/tok_C/tokenizer.json --segment --n 3000 >> "$LOG" 2>&1
echo "=== C END $(date -u) ===" >> "$LOG"
