#!/bin/bash
set -e
source /root/slm/.venv/bin/activate
cd /root/slm

TEACHER="/root/.cache/huggingface/hub/models--openai--gpt-oss-20b/snapshots/6cee5e81ee83917806bbde320786a8fb61efebee"
STUDENT="/root/slm/outputs/exp040_gptoss_dense"

echo "=== exp045: Progressive layer-wise FFN distillation ==="
echo "Started at $(date)"
mkdir -p outputs/exp045_progressive logs

python -m slm.distill_progressive \
    --teacher "$TEACHER" \
    --student "$STUDENT" \
    --local \
    --output-dir ./outputs/exp045_progressive \
    --push-to-hub stukenov/sozkz-core-gptoss-2b-mul-progressive-v1 \
    --lr 5e-4 \
    --max-steps 2000 \
    --patience 200 \
    --max-length 256 \
    --test \
    2>&1 | tee -a logs/exp045_progressive.log

echo "=== exp045 finished at $(date) ==="
