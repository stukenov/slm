#!/bin/bash
set -e
source /root/slm/.venv/bin/activate
cd /root/slm

echo "=== Fixing deps ==="
pip install -q "huggingface_hub<1.0,>=0.34"
python3 -c "import transformers; print('transformers', transformers.__version__)"

echo "=== Testing full MoE inference ==="
python3 << 'PYEOF'
import torch, time
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "/root/.cache/huggingface/hub/models--openai--gpt-oss-20b/snapshots/6cee5e81ee83917806bbde320786a8fb61efebee"

tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, local_files_only=True)
print("tok OK, vocab:", tok.vocab_size)

t0 = time.time()
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    device_map="auto",
    trust_remote_code=True,
    local_files_only=True,
)
print(f"loaded in {time.time()-t0:.1f}s, type={type(model).__name__}")

total = sum(p.numel() for p in model.parameters())
print(f"params: {total/1e9:.2f}B")

if hasattr(model, "hf_device_map"):
    devs = {}
    for k, v in model.hf_device_map.items():
        v = str(v)
        devs[v] = devs.get(v, 0) + 1
    print(f"device map: {devs}")

prompts = {
    "EN": "The capital of Kazakhstan is",
    "KZ": "Қазақстан — Орталық Азиядағы",
    "RU": "Казахстан является крупнейшей страной",
    "CODE": "def fibonacci(n):\n",
}

for lang, prompt in prompts.items():
    inputs = tok(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        gen = model.generate(**inputs, max_new_tokens=80, do_sample=False)
    text = tok.decode(gen[0], skip_special_tokens=True)
    print(f"\n=== {lang} ===")
    print(f"PROMPT: {prompt}")
    print(f"OUTPUT: {text}")

print("\nFULL_MOE_WORKS")
PYEOF
