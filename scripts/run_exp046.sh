#!/bin/bash
set -e
source /root/slm/.venv/bin/activate
cd /root/slm

MODEL="/root/.cache/huggingface/hub/models--openai--gpt-oss-20b/snapshots/6cee5e81ee83917806bbde320786a8fb61efebee"

echo "=== exp046: Expert selection (best single expert per layer) ==="
echo "Started at $(date)"
mkdir -p outputs/exp046_expert_select logs

python -m slm.expert_select \
    --model "$MODEL" \
    --local \
    --output-dir ./outputs/exp046_expert_select \
    --push-to-hub stukenov/sozkz-core-gptoss-2b-mul-expert-select-v1 \
    --max-length 256 \
    --test \
    2>&1 | tee -a logs/exp046_expert_select.log

echo "=== exp046 finished at $(date) ==="
