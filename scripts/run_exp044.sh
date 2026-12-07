#!/bin/bash
set -e
source /root/slm/.venv/bin/activate
cd /root/slm

TEACHER="/root/.cache/huggingface/hub/models--openai--gpt-oss-20b/snapshots/6cee5e81ee83917806bbde320786a8fb61efebee"
STUDENT="/root/slm/outputs/exp040_gptoss_dense"

echo "=== exp044: Layer-wise FFN distillation ==="
echo "Started at $(date)"
mkdir -p outputs/exp044_ffn_distill logs

python -m slm.distill_moe_ffn \
    --teacher "$TEACHER" \
    --student "$STUDENT" \
    --local \
    --output-dir ./outputs/exp044_ffn_distill \
    --push-to-hub stukenov/sozkz-core-gptoss-2b-mul-dense-ffn-v1 \
    --lr 1e-3 \
    --steps 500 \
    --max-length 256 \
    --test \
    2>&1 | tee -a logs/exp044_ffn_distill.log

echo "=== exp044 finished at $(date) ==="
