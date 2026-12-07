"""exp041: Frequency-weighted MoE merge for GPT-OSS-20B.

Instead of uniform averaging, weight each expert by how often the router
activates it on calibration data. Experts that fire more often contribute
more to the merged FFN.

Steps:
  1. Load full MoE model (MXFP4, runs on single A10)
  2. Run calibration prompts, hook router to collect activation counts
  3. Compute per-layer expert frequency weights
  4. Dequantize MXFP4 experts and merge with frequency weights
  5. Save, test, push to HF

Usage:
    python -m slm.moe_merge_weighted \
        --model openai/gpt-oss-20b \
        --output-dir ./outputs/exp041_freq_weighted \
        --push-to-hub stukenov/sozkz-core-gptoss-2b-mul-freq-merge-v1 \
        --test
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import re
import shutil
from collections import defaultdict
from pathlib import Path

import torch
from huggingface_hub import HfApi, snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file

log = logging.getLogger("moe_merge_weighted")

FP4_E2M1_LUT = torch.tensor([
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
], dtype=torch.float32)


CALIBRATION_PROMPTS = [
    # English
    "The theory of relativity was developed by Albert Einstein in the early 20th century.",
    "Machine learning is a subset of artificial intelligence that enables computers to learn from data.",
    "The United Nations was established after World War II to promote international cooperation.",
    "Photosynthesis is the process by which green plants convert sunlight into chemical energy.",
    "The stock market experienced significant volatility during the global financial crisis of 2008.",
    "Quantum computing promises to revolutionize fields such as cryptography and drug discovery.",
    "Climate change poses one of the greatest challenges facing humanity in the 21st century.",
    "The human genome project successfully mapped all genes in human DNA by 2003.",
    # Kazakh
    "Қазақстан — Орталық Азиядағы ең үлкен мемлекет, оның аумағы 2,7 миллион шаршы километрді құрайды.",
    "Абай Құнанбайұлы — қазақ халқының ұлы ақыны, ойшылы және қоғам қайраткері.",
    "Қазақ тілі — түркі тілдер тобына жататын тіл, оны 18 миллионнан астам адам сөйлейді.",
    "Астана қаласы 1997 жылы Қазақстанның астанасы болып жарияланды.",
    "Жасанды интеллект технологиялары қазіргі заманда барлық салаларда кеңінен қолданылуда.",
    "Қазақстанның экономикасы мұнай мен газ өнеркәсібіне негізделген.",
    "Ұлттық валюта — теңге 1993 жылы 15 қарашада айналымға енгізілді.",
    "Қазақстан Республикасының Конституциясы 1995 жылы 30 тамызда қабылданды.",
    # Russian
    "Казахстан является крупнейшей страной Центральной Азии с богатой историей и культурой.",
    "Искусственный интеллект стремительно развивается и находит применение во многих отраслях.",
    "Москва — столица Российской Федерации и крупнейший город страны.",
    "Космическая программа Советского Союза достигла выдающихся результатов в освоении космоса.",
    "Русская литература XIX века считается одной из величайших в мировой культуре.",
    "Нефтегазовая промышленность является основой экономики многих стран Центральной Азии.",
    "Образование играет ключевую роль в развитии современного общества.",
    "Экологические проблемы требуют совместных усилий всего мирового сообщества.",
    # Code
    "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr) // 2]",
    "class BinarySearchTree:\n    def __init__(self):\n        self.root = None\n    def insert(self, val):",
    "import numpy as np\nimport pandas as pd\n\ndf = pd.read_csv('data.csv')\nprint(df.describe())",
    "async function fetchData(url) {\n    const response = await fetch(url);\n    return response.json();\n}",
    "SELECT u.name, COUNT(o.id) as order_count\nFROM users u\nLEFT JOIN orders o ON u.id = o.user_id\nGROUP BY u.name",
    "func fibonacci(n int) int {\n    if n <= 1 { return n }\n    return fibonacci(n-1) + fibonacci(n-2)\n}",
    "#include <iostream>\nusing namespace std;\nint main() {\n    cout << \"Hello World\" << endl;\n    return 0;\n}",
    "from typing import List, Optional\n\ndef merge_sorted_lists(l1: List[int], l2: List[int]) -> List[int]:",
]


def collect_router_frequencies(model, tokenizer, prompts, device):
    """Run calibration prompts through MoE, hook routers to collect activation counts."""
    num_layers = model.config.num_hidden_layers
    num_experts = model.config.num_local_experts
    top_k = model.config.num_experts_per_tok

    counts = {i: torch.zeros(num_experts) for i in range(num_layers)}
    hooks = []

    def make_router_hook(layer_idx):
        def hook_fn(module, input_args, output):
            logits = output if isinstance(output, torch.Tensor) else output[0]
            if logits.dim() == 2:
                topk_indices = torch.topk(logits, top_k, dim=-1).indices
            elif logits.dim() == 3:
                topk_indices = torch.topk(logits, top_k, dim=-1).indices
            else:
                return
            for idx in topk_indices.flatten():
                counts[layer_idx][idx.item()] += 1
        return hook_fn

    for i in range(num_layers):
        layer = model.model.layers[i]
        if hasattr(layer.mlp, 'router'):
            router = layer.mlp.router
            h = router.register_forward_hook(make_router_hook(i))
            hooks.append(h)

    log.info("Running %d calibration prompts...", len(prompts))
    total_tokens = 0
    model.eval()
    with torch.no_grad():
        for j, prompt in enumerate(prompts):
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to(device)
            total_tokens += inputs.input_ids.shape[1]
            model(**inputs)
            if (j + 1) % 8 == 0:
                log.info("  Processed %d/%d prompts (%d tokens)", j + 1, len(prompts), total_tokens)

    for h in hooks:
        h.remove()

    log.info("Total calibration tokens: %d", total_tokens)

    for i in counts:
        total = counts[i].sum()
        if total > 0:
            counts[i] = counts[i] / total
        else:
            counts[i] = torch.ones(num_experts) / num_experts

    return counts


def dequant_mxfp4(blocks, scales):
    low = (blocks & 0x0F).long()
    high = ((blocks >> 4) & 0x0F).long()
    paired = torch.stack([low, high], dim=-1)
    vals = paired.reshape(*blocks.shape[:-1], 32)
    fp4 = FP4_E2M1_LUT[vals]
    scale_f = torch.pow(2.0, scales.float() - 127.0).unsqueeze(-1)
    dequantized = fp4 * scale_f
    *prefix, num_blocks, block_size = dequantized.shape
    return dequantized.reshape(*prefix, num_blocks * block_size).to(torch.bfloat16)


def load_state_dict(model_dir):
    sf_files = sorted(model_dir.glob("model*.safetensors"))
    if not sf_files:
        sf_files = sorted(model_dir.glob("*.safetensors"))
    state_dict = {}
    for sf_file in sf_files:
        log.info("Loading %s", sf_file.name)
        with safe_open(str(sf_file), framework="pt", device="cpu") as f:
            for key in f.keys():
                state_dict[key] = f.get_tensor(key)
    log.info("Loaded %d tensors", len(state_dict))
    return state_dict


def discover_mxfp4_experts(state_dict):
    pattern = re.compile(
        r"model\.layers\.(\d+)\.mlp\.experts\.(\w+)_(blocks|scales|bias)"
    )
    layers = defaultdict(lambda: defaultdict(dict))
    for key in state_dict:
        m = pattern.match(key)
        if m:
            layer_idx, param_name, suffix = m.groups()
            layers[int(layer_idx)][param_name][suffix] = key
    return dict(layers)


def find_router_keys(state_dict):
    return [
        k for k in state_dict
        if ("router" in k.lower() or (
            "gate" in k.lower()
            and "gate_up" not in k
            and "gate_proj" not in k
            and "experts" not in k
        ))
    ]


def merge_mxfp4_experts_weighted(state_dict, mxfp4_info, freq_weights):
    """Merge MXFP4 experts using frequency weights."""
    new_sd = {}
    consumed_keys = set()
    router_keys = set(find_router_keys(state_dict))

    for layer_idx in sorted(mxfp4_info):
        weights = freq_weights.get(layer_idx)
        if weights is None:
            log.warning("No frequency weights for layer %d, using uniform", layer_idx)
            weights = torch.ones(32) / 32

        for param_name, parts in mxfp4_info[layer_idx].items():
            blocks_key = parts.get("blocks")
            scales_key = parts.get("scales")
            bias_key = parts.get("bias")

            if blocks_key and scales_key:
                blocks = state_dict[blocks_key]
                scales = state_dict[scales_key]
                consumed_keys.update([blocks_key, scales_key])
                num_experts = blocks.shape[0]

                log.info("  Layer %d %s: dequantizing %d experts (freq-weighted)...",
                         layer_idx, param_name, num_experts)

                dequantized = dequant_mxfp4(blocks, scales)
                dequantized = dequantized.transpose(-2, -1)

                w = weights[:num_experts].float().to(dequantized.device)
                w = w / w.sum()
                w_broad = w.view(num_experts, 1, 1)
                merged = (dequantized.float() * w_broad).sum(dim=0, keepdim=True).to(torch.bfloat16)

                del dequantized
                gc.collect()

                out_key = f"model.layers.{layer_idx}.mlp.experts.{param_name}"
                new_sd[out_key] = merged
                log.info("    -> merged %s: %s", out_key, list(merged.shape))

            if bias_key:
                bias = state_dict[bias_key]
                consumed_keys.add(bias_key)
                num_experts = bias.shape[0]
                w = weights[:num_experts].float()
                w = w / w.sum()
                w_broad = w.view(num_experts, 1)
                merged_bias = (bias.float() * w_broad).sum(dim=0, keepdim=True).to(torch.bfloat16)
                out_key = f"model.layers.{layer_idx}.mlp.experts.{param_name}_bias"
                new_sd[out_key] = merged_bias
                log.info("    -> merged bias: %s", list(merged_bias.shape))

    for key, tensor in state_dict.items():
        if key not in consumed_keys and key not in router_keys:
            if tensor.is_floating_point() and tensor.dtype != torch.bfloat16:
                new_sd[key] = tensor.to(torch.bfloat16)
            else:
                new_sd[key] = tensor

    for rkey in router_keys:
        old = state_dict[rkey]
        consumed_keys.add(rkey)
        if old.dim() == 2:
            new_sd[rkey] = torch.zeros(1, old.shape[-1], dtype=torch.bfloat16)
        elif old.dim() == 1:
            new_sd[rkey] = torch.zeros(1, dtype=torch.bfloat16)
        log.info("  Router %s: %s -> %s", rkey, list(old.shape), list(new_sd[rkey].shape))

    return new_sd


def update_config(config, num_experts_original):
    config = config.copy()
    config["num_local_experts"] = 1
    config["num_experts_per_tok"] = 1
    if "quantization_config" in config:
        del config["quantization_config"]
    config["_merge_info"] = {
        "method": "frequency_weighted_mxfp4_dequant",
        "original_num_experts": num_experts_original,
        "source": config.get("_name_or_path", "openai/gpt-oss-20b"),
    }
    return config


def test_generation(model_dir):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    prompts = [
        ("EN", "The capital of Kazakhstan is"),
        ("EN", "Machine learning is a branch of"),
        ("KZ", "Қазақстан — Орталық Азиядағы ең үлкен мемлекет."),
        ("KZ", "Жасанды интеллект болашағы"),
        ("RU", "Казахстан является крупнейшей страной"),
        ("RU", "Искусственный интеллект в будущем"),
        ("CODE", "def fibonacci(n):\n"),
        ("CODE", "class DataProcessor:\n    def __init__(self"),
    ]

    log.info("Loading merged model for test from %s", model_dir)
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    log.info("Model loaded on %s", next(model.parameters()).device)
    total = sum(p.numel() for p in model.parameters())
    log.info("Total params: %d (%.2fB)", total, total / 1e9)

    log.info("=" * 60)
    log.info("GENERATION TEST")
    log.info("=" * 60)
    for lang, prompt in prompts:
        inputs = tokenizer(prompt, return_tensors="pt").to(next(model.parameters()).device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=80,
                temperature=0.7,
                do_sample=True,
                top_p=0.9,
            )
        text = tokenizer.decode(out[0], skip_special_tokens=True)
        log.info("[%s] PROMPT: %s", lang, prompt.strip())
        log.info("[%s] OUTPUT: %s", lang, text.strip())
        log.info("-" * 40)

    return True


def main():
    parser = argparse.ArgumentParser(description="Frequency-weighted MoE merge")
    parser.add_argument("--model", default="openai/gpt-oss-20b")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--push-to-hub", default=None)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--freq-weights-file", type=Path, default=None,
                        help="Pre-computed frequency weights JSON (skip calibration)")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s [%(levelname)s] %(message)s",
    )

    if args.local:
        model_dir = Path(args.model)
    else:
        log.info("Downloading %s ...", args.model)
        model_dir = Path(snapshot_download(args.model))
    log.info("Model directory: %s", model_dir)

    # Phase 1: Collect frequency weights
    if args.freq_weights_file and args.freq_weights_file.exists():
        log.info("Loading pre-computed frequency weights from %s", args.freq_weights_file)
        with open(args.freq_weights_file) as f:
            raw = json.load(f)
        freq_weights = {int(k): torch.tensor(v) for k, v in raw.items()}
    else:
        log.info("=== Phase 1: Collecting router frequencies ===")
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True, local_files_only=True)
        moe_model = AutoModelForCausalLM.from_pretrained(
            str(model_dir),
            device_map="auto",
            trust_remote_code=True,
            local_files_only=True,
        )
        log.info("Full MoE loaded for calibration")

        device = next(moe_model.parameters()).device
        freq_weights = collect_router_frequencies(
            moe_model, tok, CALIBRATION_PROMPTS, device
        )

        freq_path = args.output_dir / "freq_weights.json"
        args.output_dir.mkdir(parents=True, exist_ok=True)
        with open(freq_path, "w") as f:
            json.dump({str(k): v.tolist() for k, v in freq_weights.items()}, f, indent=2)
        log.info("Saved frequency weights to %s", freq_path)

        for layer_idx in sorted(freq_weights):
            w = freq_weights[layer_idx]
            top5 = torch.topk(w, 5)
            log.info("  Layer %d: top-5 experts %s weights %s",
                     layer_idx, top5.indices.tolist(), [f"{x:.3f}" for x in top5.values.tolist()])

        del moe_model
        gc.collect()
        torch.cuda.empty_cache()

    # Phase 2: Weighted merge
    log.info("=== Phase 2: Frequency-weighted merge ===")
    with open(model_dir / "config.json") as f:
        config = json.load(f)

    state_dict = load_state_dict(model_dir)
    mxfp4_info = discover_mxfp4_experts(state_dict)

    if not mxfp4_info:
        raise ValueError("No MXFP4 expert weights found")

    first_layer = next(iter(mxfp4_info.values()))
    first_param = next(iter(first_layer.values()))
    blocks_key = first_param.get("blocks", "")
    num_experts = state_dict[blocks_key].shape[0] if blocks_key else 32

    log.info("Merging %d layers, %d experts with frequency weights", len(mxfp4_info), num_experts)
    merged_sd = merge_mxfp4_experts_weighted(state_dict, mxfp4_info, freq_weights)

    del state_dict
    gc.collect()

    # Save
    args.output_dir.mkdir(parents=True, exist_ok=True)

    merged_config = update_config(config, num_experts)
    with open(args.output_dir / "config.json", "w") as f:
        json.dump(merged_config, f, indent=2)

    for fname in [
        "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
        "tokenizer.model", "vocab.json", "merges.txt", "generation_config.json",
    ]:
        src = model_dir / fname
        if src.exists():
            shutil.copy2(src, args.output_dir / fname)

    total_params = sum(t.numel() for t in merged_sd.values())
    total_bytes = sum(t.numel() * t.element_size() for t in merged_sd.values())
    log.info("Saving merged model: %d params (%.2fB), %.2f GB",
             total_params, total_params / 1e9, total_bytes / 1e9)

    save_file(merged_sd, str(args.output_dir / "model.safetensors"))
    log.info("Saved: model.safetensors")

    del merged_sd
    gc.collect()

    # Test
    if args.test:
        try:
            test_generation(args.output_dir)
        except Exception as e:
            log.error("Generation test failed: %s", e)

    # Push
    if args.push_to_hub:
        log.info("Pushing to %s ...", args.push_to_hub)
        api = HfApi()
        api.create_repo(args.push_to_hub, exist_ok=True)
        api.upload_folder(
            folder_path=str(args.output_dir),
            repo_id=args.push_to_hub,
            commit_message="exp041: Frequency-weighted MoE merge (MXFP4 dequant)",
        )
        log.info("Published: https://huggingface.co/%s", args.push_to_hub)


if __name__ == "__main__":
    main()
