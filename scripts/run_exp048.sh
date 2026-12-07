#!/bin/bash
set -e
source /root/slm/.venv/bin/activate
cd /root/slm

TEACHER="/root/.cache/huggingface/hub/models--openai--gpt-oss-20b/snapshots/6cee5e81ee83917806bbde320786a8fb61efebee"
STUDENT="/root/slm/outputs/exp047_e2e_kd"

echo "=== exp048: Extended KD (20K steps, Wiki data, T=2.0) ==="
echo "Started at $(date)"
mkdir -p outputs/exp048_e2e_kd_ext logs

python -m slm.distill_e2e \
    --teacher "$TEACHER" \
    --student "$STUDENT" \
    --local \
    --output-dir ./outputs/exp048_e2e_kd_ext \
    --push-to-hub stukenov/sozkz-core-gptoss-2b-mul-kd-v2 \
    --max-length 512 \
    --max-steps 20000 \
    --lr 1e-5 \
    --temperature 2.0 \
    --alpha 0.5 \
    --grad-accum 4 \
    --warmup 500 \
    --log-every 100 \
    --save-every 2000 \
    --test \
    2>&1 | tee -a logs/exp048_e2e_kd_ext.log

echo "=== exp048 finished at $(date) ==="
