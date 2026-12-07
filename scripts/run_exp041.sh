#!/bin/bash
set -e
source /root/slm/.venv/bin/activate
cd /root/slm

MODEL_DIR="/root/.cache/huggingface/hub/models--openai--gpt-oss-20b/snapshots/6cee5e81ee83917806bbde320786a8fb61efebee"

echo "=== Phase 0: Test full MoE inference ==="
python3 -c "
import torch, time
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained('$MODEL_DIR', trust_remote_code=True, local_files_only=True)
print('tok OK')

t0 = time.time()
model = AutoModelForCausalLM.from_pretrained(
    '$MODEL_DIR', device_map='auto', trust_remote_code=True, local_files_only=True
)
print(f'loaded in {time.time()-t0:.1f}s, type={type(model).__name__}')
total = sum(p.numel() for p in model.parameters())
print(f'params: {total/1e9:.2f}B')

if hasattr(model, 'hf_device_map'):
    devs = {}
    for k, v in model.hf_device_map.items():
        devs[str(v)] = devs.get(str(v), 0) + 1
    print(f'device map: {devs}')

prompts = {
    'EN': 'The capital of Kazakhstan is',
    'KZ': 'Қазақстан — Орталық Азиядағы',
    'RU': 'Казахстан является крупнейшей страной',
    'CODE': 'def fibonacci(n):\n',
}

for lang, prompt in prompts.items():
    inputs = tok(prompt, return_tensors='pt').to(model.device)
    with torch.no_grad():
        gen = model.generate(**inputs, max_new_tokens=80, do_sample=False)
    text = tok.decode(gen[0], skip_special_tokens=True)
    print(f'\n=== {lang} ===')
    print(f'PROMPT: {prompt}')
    print(f'OUTPUT: {text}')

print('\nFULL_MOE_INFERENCE_OK')
del model
import gc; gc.collect()
torch.cuda.empty_cache()
"

echo ""
echo "=== Phase 1+2: exp041 frequency-weighted merge ==="
mkdir -p outputs/exp041_freq_weighted logs
python -m slm.moe_merge_weighted \
    --model "$MODEL_DIR" \
    --local \
    --output-dir ./outputs/exp041_freq_weighted \
    --push-to-hub stukenov/sozkz-core-gptoss-2b-mul-freq-merge-v1 \
    --test \
    2>&1 | tee -a logs/exp041_freq_merge.log

echo "=== exp041 finished at $(date) ==="
