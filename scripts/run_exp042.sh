#!/bin/bash
set -e
source /root/slm/.venv/bin/activate
cd /root/slm

MODEL_DIR="/root/.cache/huggingface/hub/models--openai--gpt-oss-20b/snapshots/6cee5e81ee83917806bbde320786a8fb61efebee"

echo "=== exp042: Least-squares MoE merge (MergeMoE) ==="
echo "Started at $(date)"
mkdir -p outputs/exp042_leastsq logs

python -m slm.moe_merge_leastsq \
    --model "$MODEL_DIR" \
    --local \
    --output-dir ./outputs/exp042_leastsq \
    --push-to-hub stukenov/sozkz-core-gptoss-2b-mul-lsq-merge-v1 \
    --test \
    2>&1 | tee -a logs/exp042_leastsq.log

echo "=== exp042 finished at $(date) ==="
