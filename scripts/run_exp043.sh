#!/bin/bash
set -e
source /root/slm/.venv/bin/activate
cd /root/slm

TEACHER="/root/.cache/huggingface/hub/models--openai--gpt-oss-20b/snapshots/6cee5e81ee83917806bbde320786a8fb61efebee"
STUDENT="/root/slm/outputs/exp040_gptoss_dense"

echo "=== exp043: LoRA fine-tune + MoE distillation ==="
echo "Started at $(date)"

# Install peft if needed
pip install peft 2>/dev/null || true

mkdir -p outputs/exp043_distill logs

python -m slm.distill_moe \
    --teacher "$TEACHER" \
    --student "$STUDENT" \
    --local \
    --output-dir ./outputs/exp043_distill \
    --push-to-hub stukenov/sozkz-core-gptoss-2b-mul-dense-ft-v1 \
    --lora-r 64 \
    --lora-alpha 128 \
    --lr 2e-4 \
    --epochs 20 \
    --batch-size 2 \
    --grad-accum 8 \
    --max-length 256 \
    --temperature 2.0 \
    --alpha 0.7 \
    --test \
    2>&1 | tee -a logs/exp043_distill.log

echo "=== exp043 finished at $(date) ==="
