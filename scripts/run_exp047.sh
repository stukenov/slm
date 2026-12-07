#!/bin/bash
set -e
source /root/slm/.venv/bin/activate
cd /root/slm

TEACHER="/root/.cache/huggingface/hub/models--openai--gpt-oss-20b/snapshots/6cee5e81ee83917806bbde320786a8fb61efebee"
STUDENT="/root/slm/outputs/exp040_gptoss_dense"

echo "=== exp047: End-to-end KD from GPT-OSS-20B ==="
echo "Started at $(date)"
mkdir -p outputs/exp047_e2e_kd logs

python -m slm.distill_e2e \
    --teacher "$TEACHER" \
    --student "$STUDENT" \
    --local \
    --output-dir ./outputs/exp047_e2e_kd \
    --push-to-hub stukenov/sozkz-core-gptoss-2b-mul-kd-v1 \
    --max-length 512 \
    --max-steps 5000 \
    --lr 2e-5 \
    --temperature 4.0 \
    --alpha 0.7 \
    --grad-accum 4 \
    --warmup 200 \
    --test \
    2>&1 | tee -a logs/exp047_e2e_kd.log

echo "=== exp047 finished at $(date) ==="
