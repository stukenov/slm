"""exp046: Expert selection -- pick best single expert per layer.

Prior experiments averaged all 32 experts, destroying specialization.
Gradient-based distillation (exp044/045) struggles: 33M FFN params
per layer cant approximate routing-weighted mixture of 32 experts.

Alternative: for each layer, try each of 32 experts individually,
measure MSE vs teacher MLP output, pick best. If one expert is a
good generalist, this preserves its weights perfectly -- zero optimization.

Approach:
1. Load teacher MoE, collect per-layer MLP I/O on calibration data
2. For each layer, dequant each expert, run calibration through it,
   measure MSE vs teacher MLP output
3. Pick expert with lowest MSE per layer
4. Build dense model using selected experts

Usage:
    python -m slm.expert_select \\
        --model /path/to/gpt-oss-20b \\
        --output-dir ./outputs/exp046_expert_select \\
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
import torch.nn.functional as F
from huggingface_hub import HfApi
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

log = logging.getLogger("expert_select")

FP4_E2M1_LUT = torch.tensor([
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
], dtype=torch.float32)

CALIBRATION_TEXTS = [
    "The theory of relativity was developed by Albert Einstein in the early 20th century. It fundamentally changed our understanding of space, time, and gravity. The special theory of relativity introduced the famous equation E equals mc squared.",
    "Machine learning enables computers to learn from data without being explicitly programmed. Supervised learning uses labeled data for predictions. Deep learning uses neural networks with many layers.",
    "Climate change poses major challenges for humanity. Global temperatures have risen by about 1.1 degrees since pre-industrial times. Fossil fuel burning is the primary cause.",
    "Quantum computing uses qubits in superposition rather than classical bits. Entanglement enables correlated qubit states. These properties allow exponentially faster solutions.",
    "The Renaissance began in 14th century Italy as a cultural rebirth. Artists like Leonardo da Vinci and Michelangelo created iconic masterpieces.",
    "Neural networks model computation like biological brains with interconnected nodes in layers. Backpropagation adjusts connection weights during training.",
    "The Industrial Revolution transformed Britain from agricultural to industrial economy. Steam power mechanized textile production. Railways connected cities.",
    "Photosynthesis converts sunlight, water, and carbon dioxide into glucose and oxygen. Chlorophyll absorbs light energy. This process sustains virtually all life on Earth.",
    "Qazaqstan Ortalyq Aziyadaghy eng ulken memleket, aumaqy 2,7 million sharshy kilometr. Tabighaty aluan turli: Kaspiy tengizi, Altay taulary.",
    "Abay Qunanbayuly qazaq khalqynyng uly aqyny, oyshyly. 1845 zhyly Semeyge tuyldy. Qazaq adebiyetining irgetasyn qalady.",
    "Zhasandy intellekt barlyq salalarda qoldanyluda. Mashinalyq oqytu derekterden zandylyqtar tabady. Teren oqytu neyronddyq zhelilerdi qoldanady.",
    "Qazaq tili turki tilderdeng biri, 18 millionnan astam adam soyleydi. Grammatikasy agglyutinativti.",
    "Bayqongyr garysh aylagy alemdegi eng iri. 1957 zhyly alghashqy serigi ushyryldy. 1961 zhyly Gagarin garyshqa ushty.",
    "Kazahstan krupneyshaya strana Tsentralnoy Azii s bogatoy istoriey. Kochevye plemena zhili tysyacheletiyami. Shelkovyy put prohodil cherez stepi.",
    "Iskusstvennyy intellekt razvivaetsya bystro. Glubokoe obuchenie sozdaet modeli raspoznavaniya. Bolshie yazykovye modeli ponimayut tekst.",
    "Kosmicheskaya programma SSSR dostigla vydayushchihsya rezultatov. Pervyy sputnik 1957. Gagarin v kosmose 1961.",
    "Russkaya literatura XIX veka velichayshaya v mire. Pushkin sozdal sovremennyy literaturnyy yazyk. Dostoevskiy issledoval psihologiyu.",
    "Matematika fundamentalnaya nauka. Lineynaya algebra opisyvaet sistemy uravneniy. Analiz izuchaet predely i integraly.",
    "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr) // 2]\n    left = [x for x in arr if x < pivot]\n    return quicksort(left) + [pivot] + quicksort(right)",
    "import torch\nimport torch.nn as nn\n\nclass MLP(nn.Module):\n    def __init__(self, d_in, d_h, d_out):\n        super().__init__()\n        self.fc1 = nn.Linear(d_in, d_h)\n        self.fc2 = nn.Linear(d_h, d_out)",
    "SELECT u.name, COUNT(o.id) as orders\nFROM users u\nJOIN orders o ON u.id = o.user_id\nGROUP BY u.id\nORDER BY orders DESC;",
    "func fibonacci(n int) int {\n    if n <= 1 { return n }\n    a, b := 0, 1\n    for i := 2; i <= n; i++ {\n        a, b = b, a+b\n    }\n    return b\n}",
]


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


def collect_teacher_mlp_io(model, tokenizer, texts, max_length=256):
    """Collect MLP inputs and outputs from teacher for each layer."""
    num_layers = model.config.num_hidden_layers
    layer_data = {i: {"inputs": [], "outputs": []} for i in range(num_layers)}
    hooks = []

    def make_hook(idx):
        def hook_fn(module, args, output):
            inp = args[0] if isinstance(args, tuple) else args
            out = output[0] if isinstance(output, tuple) else output
            if isinstance(inp, torch.Tensor):
                layer_data[idx]["inputs"].append(inp.detach().cpu())
            if isinstance(out, torch.Tensor):
                layer_data[idx]["outputs"].append(out.detach().cpu())
        return hook_fn

    for i in range(num_layers):
        h = model.model.layers[i].mlp.register_forward_hook(make_hook(i))
        hooks.append(h)

    model.eval()
    device = next(model.parameters()).device
    total_tokens = 0

    with torch.no_grad():
        for j, text in enumerate(texts):
            enc = tokenizer(text, return_tensors="pt", truncation=True,
                            max_length=max_length).to(device)
            total_tokens += enc.input_ids.shape[1]
            model(**enc)

    for h in hooks:
        h.remove()

    log.info("Collected I/O: %d texts, %d tokens", len(texts), total_tokens)

    for i in range(num_layers):
        layer_data[i]["inputs"] = torch.cat(layer_data[i]["inputs"], dim=1).squeeze(0)
        layer_data[i]["outputs"] = torch.cat(layer_data[i]["outputs"], dim=1).squeeze(0)

    return layer_data


def try_single_expert(gate_up_w, gate_up_bias, down_w, down_bias, X, Y):
    """Run calibration through a single expert SwiGLU FFN, return MSE vs target."""
    gate_up_w_bf16 = gate_up_w.to(torch.bfloat16)
    gate_up_bias_bf16 = gate_up_bias.to(torch.bfloat16) if gate_up_bias is not None else None
    down_w_bf16 = down_w.to(torch.bfloat16)
    down_bias_bf16 = down_bias.to(torch.bfloat16) if down_bias is not None else None

    X_bf16 = X.to(torch.bfloat16)
    Y_bf16 = Y.to(torch.bfloat16)

    gate_up_out = X_bf16 @ gate_up_w_bf16
    if gate_up_bias_bf16 is not None:
        gate_up_out = gate_up_out + gate_up_bias_bf16

    intermediate_size = gate_up_out.shape[-1] // 2
    gate = gate_up_out[..., :intermediate_size]
    up = gate_up_out[..., intermediate_size:]

    hidden = F.silu(gate) * up

    out = hidden @ down_w_bf16
    if down_bias_bf16 is not None:
        out = out + down_bias_bf16

    mse = F.mse_loss(out.float(), Y_bf16.float()).item()
    return mse


def select_best_experts(state_dict, mxfp4_info, mlp_io):
    """For each layer, try all experts and pick lowest MSE one."""
    selected = {}

    for layer_idx in sorted(mxfp4_info):
        log.info("=== Layer %d ===", layer_idx)
        X = mlp_io[layer_idx]["inputs"]
        Y = mlp_io[layer_idx]["outputs"]

        gate_up_parts = mxfp4_info[layer_idx].get("gate_up_proj", {})
        down_parts = mxfp4_info[layer_idx].get("down_proj", {})

        if "blocks" not in gate_up_parts or "blocks" not in down_parts:
            log.warning("  Layer %d missing MXFP4 parts, skipping", layer_idx)
            continue

        gate_up_blocks = state_dict[gate_up_parts["blocks"]]
        gate_up_scales = state_dict[gate_up_parts["scales"]]
        gate_up_bias_key = gate_up_parts.get("bias")
        gate_up_bias = state_dict[gate_up_bias_key] if gate_up_bias_key else None
        down_blocks = state_dict[down_parts["blocks"]]
        down_scales = state_dict[down_parts["scales"]]
        down_bias_key = down_parts.get("bias")
        down_bias = state_dict[down_bias_key] if down_bias_key else None

        num_experts = gate_up_blocks.shape[0]
        log.info("  Testing %d experts...", num_experts)

        best_expert = 0
        best_mse = float("inf")
        expert_mses = []

        for expert_idx in range(num_experts):
            gu_w = dequant_mxfp4(
                gate_up_blocks[expert_idx:expert_idx+1],
                gate_up_scales[expert_idx:expert_idx+1]
            ).squeeze(0).transpose(-2, -1)
            d_w = dequant_mxfp4(
                down_blocks[expert_idx:expert_idx+1],
                down_scales[expert_idx:expert_idx+1]
            ).squeeze(0).transpose(-2, -1)

            gu_b = gate_up_bias[expert_idx] if gate_up_bias is not None else None
            d_b = down_bias[expert_idx] if down_bias is not None else None

            mse = try_single_expert(gu_w, gu_b, d_w, d_b, X, Y)
            expert_mses.append(mse)

            if mse < best_mse:
                best_mse = mse
                best_expert = expert_idx

            del gu_w, d_w

        selected[layer_idx] = {
            "expert": best_expert,
            "mse": best_mse,
            "all_mses": expert_mses,
        }

        top3 = sorted(range(num_experts), key=lambda i: expert_mses[i])[:3]
        log.info("  Best: expert %d (MSE=%.4f)", best_expert, best_mse)
        log.info("  Top 3: %s", [(i, f"{expert_mses[i]:.4f}") for i in top3])
        log.info("  Worst: expert %d (MSE=%.4f)",
                 max(range(num_experts), key=lambda i: expert_mses[i]),
                 max(expert_mses))

    return selected


def build_selected_model(state_dict, mxfp4_info, selected_experts):
    """Build dense model using selected expert per layer."""
    new_sd = {}
    consumed_keys = set()
    router_keys = set(find_router_keys(state_dict))

    for layer_idx in sorted(mxfp4_info):
        sel = selected_experts.get(layer_idx)
        if sel is None:
            continue
        expert_idx = sel["expert"]

        for param_name, parts in mxfp4_info[layer_idx].items():
            blocks_key = parts.get("blocks")
            scales_key = parts.get("scales")
            bias_key = parts.get("bias")

            if blocks_key and scales_key:
                blocks = state_dict[blocks_key]
                scales = state_dict[scales_key]
                consumed_keys.update([blocks_key, scales_key])

                dequantized = dequant_mxfp4(
                    blocks[expert_idx:expert_idx+1],
                    scales[expert_idx:expert_idx+1]
                )
                dequantized = dequantized.transpose(-2, -1)

                out_key = f"model.layers.{layer_idx}.mlp.experts.{param_name}"
                new_sd[out_key] = dequantized.to(torch.bfloat16).contiguous()
                log.info("  Layer %d %s: expert %d -> %s",
                         layer_idx, param_name, expert_idx, list(new_sd[out_key].shape))

            if bias_key:
                consumed_keys.add(bias_key)
                out_key = f"model.layers.{layer_idx}.mlp.experts.{param_name}_bias"
                new_sd[out_key] = state_dict[bias_key][expert_idx:expert_idx+1].to(torch.bfloat16).contiguous()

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

    new_sd = {k: v.contiguous() for k, v in new_sd.items()}
    return new_sd


def update_config(config, num_experts_original, selected_experts):
    config = config.copy()
    config["num_local_experts"] = 1
    config["num_experts_per_tok"] = 1
    if "quantization_config" in config:
        del config["quantization_config"]
    config["_merge_info"] = {
        "method": "expert_selection_per_layer",
        "original_num_experts": num_experts_original,
        "source": config.get("_name_or_path", "openai/gpt-oss-20b"),
        "selected_experts": {str(k): v["expert"] for k, v in selected_experts.items()},
    }
    return config


def test_generation(model_dir):
    log.info("=== GENERATION TEST ===")
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir), dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)

    prompts = [
        ("EN", "The capital of Kazakhstan is"),
        ("EN", "Machine learning is a branch of"),
        ("EN", "The president of the United States"),
        ("KZ", "Qazaqstan Ortalyq Aziyadaghy eng ulken memleket."),
        ("KZ", "Zhasandy intellekt bolashagy"),
        ("KZ", "Abay Qunanbayuly qazaq khalqynyng"),
        ("RU", "Kazahstan yavlyaetsya krupneishey stranoy"),
        ("RU", "Iskusstvennyy intellekt"),
        ("RU", "Moskva stolitsa Rossii"),
        ("CODE", "def fibonacci(n):\n"),
        ("CODE", "class DataProcessor:\n    def __init__(self"),
        ("CODE", "import torch\nimport torch.nn as nn\n\nclass Transformer"),
    ]

    for lang, prompt in prompts:
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=100, do_sample=False)
        text = tokenizer.decode(out[0], skip_special_tokens=True)
        log.info("[%s] %s", lang, text.strip())
        log.info("-" * 60)

    del model
    gc.collect()
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description="Expert selection per layer")
    parser.add_argument("--model", required=True, help="Path to MoE model")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--push-to-hub", default=None)
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(name)s [%(levelname)s] %(message)s")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_path = Path(args.model)

    # Phase 1: Load teacher and collect MLP I/O
    log.info("=== Phase 1: Collecting teacher MLP I/O ===")
    tokenizer = AutoTokenizer.from_pretrained(
        str(model_path), trust_remote_code=True, local_files_only=args.local)
    teacher = AutoModelForCausalLM.from_pretrained(
        str(model_path), device_map={"": "cuda:0"},
        trust_remote_code=True, local_files_only=args.local)
    teacher.requires_grad_(False)
    log.info("Teacher loaded on cuda:0")

    mlp_io = collect_teacher_mlp_io(
        teacher, tokenizer, CALIBRATION_TEXTS, max_length=args.max_length)

    del teacher
    gc.collect()
    torch.cuda.empty_cache()
    log.info("Teacher unloaded")

    # Phase 2: Load raw state dict and select experts
    log.info("=== Phase 2: Expert selection ===")
    state_dict = load_state_dict(model_path)
    mxfp4_info = discover_mxfp4_experts(state_dict)
    log.info("Found MXFP4 experts in %d layers", len(mxfp4_info))

    selected = select_best_experts(state_dict, mxfp4_info, mlp_io)

    # Phase 3: Build model with selected experts
    log.info("=== Phase 3: Building model ===")
    merged_sd = build_selected_model(state_dict, mxfp4_info, selected)

    config_path = model_path / "config.json"
    with open(config_path) as f:
        config = json.load(f)
    num_experts_original = config.get("num_local_experts", 32)
    new_config = update_config(config, num_experts_original, selected)
    with open(args.output_dir / "config.json", "w") as f:
        json.dump(new_config, f, indent=2)

    total_size = sum(t.numel() * t.element_size() for t in merged_sd.values())
    log.info("Total size: %.2f GB", total_size / 1e9)

    if total_size > 5e9:
        keys = list(merged_sd.keys())
        mid = len(keys) // 2
        part1 = {k: merged_sd[k] for k in keys[:mid]}
        part2 = {k: merged_sd[k] for k in keys[mid:]}
        save_file(part1, str(args.output_dir / "model-00000-of-00002.safetensors"))
        save_file(part2, str(args.output_dir / "model-00001-of-00002.safetensors"))
    else:
        save_file(merged_sd, str(args.output_dir / "model.safetensors"))

    for fname in ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"]:
        src = model_path / fname
        if src.exists():
            shutil.copy2(str(src), str(args.output_dir / fname))

    del state_dict, merged_sd
    gc.collect()

    stats = {}
    for layer_idx in sorted(selected):
        s = selected[layer_idx]
        stats[str(layer_idx)] = {
            "selected_expert": s["expert"],
            "selected_mse": s["mse"],
            "all_expert_mses": s["all_mses"],
        }
    with open(args.output_dir / "expert_selection_stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    if args.test:
        test_generation(args.output_dir)

    if args.push_to_hub:
        log.info("Pushing to %s ...", args.push_to_hub)
        api = HfApi()
        api.create_repo(args.push_to_hub, exist_ok=True, private=True)
        api.upload_folder(
            folder_path=str(args.output_dir),
            repo_id=args.push_to_hub,
            commit_message="exp046: Expert selection (best single expert per layer)",
        )
        log.info("Published: https://huggingface.co/%s", args.push_to_hub)

    log.info("=== Summary ===")
    for layer_idx in sorted(selected):
        s = selected[layer_idx]
        log.info("  Layer %2d: expert %2d (MSE=%.4f)", layer_idx, s["expert"], s["mse"])


if __name__ == "__main__":
    main()
