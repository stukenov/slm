"""Merge GPT-OSS-20B MoE experts into a dense model.

Handles MXFP4 block-quantized expert weights (uint8 blocks + E8M0 scales)
by dequantizing to bf16 before averaging.

Weight format on disk:
  experts.{param}_blocks: [num_experts, out_features, num_blocks, 16] uint8
  experts.{param}_scales: [num_experts, out_features, num_blocks] uint8 (E8M0)
  experts.{param}_bias:   [num_experts, out_features] bf16

Usage:
    python -m slm.moe_merge \
        --model openai/gpt-oss-20b \
        --output-dir ./outputs/exp040_gptoss_dense \
        --push-to-hub stukenov/sozkz-core-gptoss-2b-mul-dense-merge-v1 \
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

log = logging.getLogger("moe_merge")

# FP4 E2M1 lookup table (OCP MX spec)
# 4-bit: sign(1) | exponent(2) | mantissa(1)
FP4_E2M1_LUT = torch.tensor([
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
], dtype=torch.float32)


def dequant_mxfp4(blocks: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Dequantize MXFP4 block-quantized tensor to float.

    Args:
        blocks: [..., num_blocks, 16] uint8, each byte = 2 packed FP4 values
        scales: [..., num_blocks] uint8, E8M0 format (exponent-only)

    Returns:
        [..., num_blocks * 32] bf16 tensor (16 bytes * 2 values/byte = 32 per block)
    """
    low = (blocks & 0x0F).long()
    high = ((blocks >> 4) & 0x0F).long()

    # Interleave: [low_0, high_0, low_1, high_1, ...] -> [..., num_blocks, 32]
    paired = torch.stack([low, high], dim=-1)
    vals = paired.reshape(*blocks.shape[:-1], 32)

    fp4 = FP4_E2M1_LUT[vals]

    # E8M0 scale: value = 2^(e - 127)
    scale_f = torch.pow(2.0, scales.float() - 127.0).unsqueeze(-1)

    dequantized = fp4 * scale_f  # [..., num_blocks, 32]

    *prefix, num_blocks, block_size = dequantized.shape
    return dequantized.reshape(*prefix, num_blocks * block_size).to(torch.bfloat16)


def load_state_dict(model_dir: Path) -> dict[str, torch.Tensor]:
    """Load all safetensors shards from model directory."""
    sf_files = sorted(model_dir.glob("model*.safetensors"))
    if not sf_files:
        sf_files = sorted(model_dir.glob("*.safetensors"))
    if not sf_files:
        raise FileNotFoundError(f"No safetensors files in {model_dir}")

    state_dict = {}
    for sf_file in sf_files:
        log.info("Loading %s", sf_file.name)
        with safe_open(str(sf_file), framework="pt", device="cpu") as f:
            for key in f.keys():
                state_dict[key] = f.get_tensor(key)

    log.info("Loaded %d tensors, sample keys: %s",
             len(state_dict), list(state_dict.keys())[:5])
    return state_dict


def to_bf16(t: torch.Tensor) -> torch.Tensor:
    if not t.is_floating_point():
        return t
    if t.dtype == torch.bfloat16:
        return t
    return t.to(torch.bfloat16)


def discover_mxfp4_experts(state_dict: dict) -> dict:
    """Find MXFP4 quantized expert weights grouped by layer and param.

    Returns: {layer_idx: {param_name: {"blocks": key, "scales": key, "bias": key}}}
    """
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


def discover_fused_float_experts(state_dict: dict) -> dict:
    """Find fused float expert tensors: [num_experts, ...] with 3+ dims."""
    pattern = re.compile(
        r"(model\.layers\.(\d+)\.(\w+(?:\.\w+)*)\.experts)\.(\w+)"
    )
    fused = defaultdict(dict)
    for key in state_dict:
        m = pattern.match(key)
        if m:
            prefix, layer_idx, block_name, param_name = m.groups()
            shape = state_dict[key].shape
            if len(shape) == 3 and shape[0] > 1 and state_dict[key].is_floating_point():
                fused[int(layer_idx)][param_name] = key
    return dict(fused)


def find_router_keys(state_dict: dict) -> list[str]:
    """Find router/gate weight keys."""
    return [
        k for k in state_dict
        if ("router" in k.lower() or (
            "gate" in k.lower()
            and "gate_up" not in k
            and "gate_proj" not in k
            and "experts" not in k
        ))
    ]


def merge_mxfp4_experts(state_dict: dict, mxfp4_info: dict) -> dict[str, torch.Tensor]:
    """Dequantize MXFP4 experts and merge by averaging."""
    new_sd = {}
    consumed_keys = set()
    router_keys = set(find_router_keys(state_dict))

    for layer_idx in sorted(mxfp4_info):
        for param_name, parts in mxfp4_info[layer_idx].items():
            blocks_key = parts.get("blocks")
            scales_key = parts.get("scales")
            bias_key = parts.get("bias")

            if blocks_key and scales_key:
                blocks = state_dict[blocks_key]
                scales = state_dict[scales_key]
                consumed_keys.update([blocks_key, scales_key])

                num_experts = blocks.shape[0]
                log.info("  Layer %d %s: dequantizing %d experts from MXFP4...",
                         layer_idx, param_name, num_experts)

                # Dequantize: [num_experts, out, num_blocks, 16] -> [num_experts, out, in]
                dequantized = dequant_mxfp4(blocks, scales)

                # MXFP4 stores as [experts, out_features, in_features] but
                # GptOssExperts expects [experts, in_features, out_features]
                dequantized = dequantized.transpose(-2, -1)

                # Average across experts: [num_experts, in, out] -> [1, in, out]
                merged = dequantized.float().mean(dim=0, keepdim=True).to(torch.bfloat16)
                del dequantized
                gc.collect()

                # Save as regular fused weight (not MXFP4)
                out_key = f"model.layers.{layer_idx}.mlp.experts.{param_name}"
                new_sd[out_key] = merged
                log.info("    -> merged %s: %s", out_key, list(merged.shape))

            if bias_key:
                bias = state_dict[bias_key]
                consumed_keys.add(bias_key)
                merged_bias = bias.float().mean(dim=0, keepdim=True).to(torch.bfloat16)
                out_bias_key = f"model.layers.{layer_idx}.mlp.experts.{param_name}_bias"
                new_sd[out_bias_key] = merged_bias
                log.info("    -> merged bias: %s", list(merged_bias.shape))

    # Copy non-expert, non-router keys
    for key, tensor in state_dict.items():
        if key not in consumed_keys and key not in router_keys:
            new_sd[key] = to_bf16(tensor)

    # Trivial router for single expert
    for rkey in router_keys:
        old = state_dict[rkey]
        consumed_keys.add(rkey)
        if old.dim() == 2:
            new_sd[rkey] = torch.zeros(1, old.shape[-1], dtype=torch.bfloat16)
        elif old.dim() == 1:
            new_sd[rkey] = torch.zeros(1, dtype=torch.bfloat16)
        log.info("  Router %s: %s -> %s", rkey, list(old.shape), list(new_sd[rkey].shape))

    return new_sd


def merge_fused_float(state_dict: dict, fused_info: dict) -> dict[str, torch.Tensor]:
    """Merge fused float expert tensors by averaging dim 0."""
    new_sd = {}
    fused_keys = set()
    router_keys = set(find_router_keys(state_dict))

    for layer_idx in sorted(fused_info):
        for param_name, key in fused_info[layer_idx].items():
            tensor = to_bf16(state_dict[key])
            merged = tensor.float().mean(dim=0, keepdim=True).to(torch.bfloat16)
            new_sd[key] = merged
            fused_keys.add(key)
            log.info("  Layer %d %s: [%d, ...] -> [1, ...]",
                     layer_idx, param_name, tensor.shape[0])

    for key, tensor in state_dict.items():
        if key not in fused_keys and key not in router_keys:
            new_sd[key] = to_bf16(tensor)

    for rkey in router_keys:
        old = state_dict[rkey]
        if old.dim() == 2:
            new_sd[rkey] = torch.zeros(1, old.shape[-1], dtype=torch.bfloat16)
        elif old.dim() == 1:
            new_sd[rkey] = torch.zeros(1, dtype=torch.bfloat16)

    return new_sd


def update_config(config: dict, num_experts_original: int) -> dict:
    config = config.copy()
    config["num_local_experts"] = 1
    config["num_experts_per_tok"] = 1
    if "quantization_config" in config:
        del config["quantization_config"]
    config["_merge_info"] = {
        "method": "uniform_average_mxfp4_dequant",
        "original_num_experts": num_experts_original,
        "source": config.get("_name_or_path", "openai/gpt-oss-20b"),
    }
    return config


def test_generation(model_dir: Path):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    prompts = [
        "The capital of Kazakhstan is",
        "Kazakh National University was founded in",
        "def fibonacci(n):\n",
        "In 2025, artificial intelligence",
    ]

    log.info("Loading merged model for test from %s", model_dir)
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    log.info("Model loaded on %s", next(model.parameters()).device)

    total = sum(p.numel() for p in model.parameters())
    log.info("Total params: %d (%.2fB)", total, total / 1e9)

    log.info("=" * 60)
    log.info("GENERATION TEST")
    log.info("=" * 60)
    for prompt in prompts:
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
        log.info("PROMPT: %s", prompt.strip())
        log.info("OUTPUT: %s", text.strip())
        log.info("-" * 40)

    return True


def main():
    parser = argparse.ArgumentParser(description="Merge MoE to dense via expert averaging")
    parser.add_argument("--model", default="openai/gpt-oss-20b",
                        help="HF model ID or local path")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--push-to-hub", default=None,
                        help="HF repo to upload merged model")
    parser.add_argument("--test", action="store_true",
                        help="Run generation test after merge")
    parser.add_argument("--local", action="store_true",
                        help="Model is already at --model path (skip download)")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s [%(levelname)s] %(message)s",
    )

    # --- Download / locate model ---
    if args.local:
        model_dir = Path(args.model)
    else:
        log.info("Downloading %s ...", args.model)
        model_dir = Path(snapshot_download(args.model))
    log.info("Model directory: %s", model_dir)

    # --- Load config ---
    with open(model_dir / "config.json") as f:
        config = json.load(f)
    num_experts_cfg = config.get("num_local_experts", config.get("num_experts", 0))
    log.info("Config: model_type=%s, layers=%d, experts=%d, hidden=%d",
             config.get("model_type", "?"),
             config.get("num_hidden_layers", 0),
             num_experts_cfg,
             config.get("hidden_size", 0))

    # --- Load state dict ---
    state_dict = load_state_dict(model_dir)

    # --- Discover expert structure ---
    mxfp4_info = discover_mxfp4_experts(state_dict)
    if mxfp4_info:
        first_layer = next(iter(mxfp4_info.values()))
        first_param = next(iter(first_layer.values()))
        blocks_key = first_param.get("blocks", "")
        num_experts = state_dict[blocks_key].shape[0] if blocks_key else num_experts_cfg
        log.info("Detected MXFP4 expert layout: %d layers, %d experts",
                 len(mxfp4_info), num_experts)
        merged_sd = merge_mxfp4_experts(state_dict, mxfp4_info)
    else:
        fused_info = discover_fused_float_experts(state_dict)
        if fused_info:
            first_key = next(iter(next(iter(fused_info.values())).values()))
            num_experts = state_dict[first_key].shape[0]
            log.info("Detected FUSED float expert layout: %d layers, %d experts",
                     len(fused_info), num_experts)
            merged_sd = merge_fused_float(state_dict, fused_info)
        else:
            raise ValueError("No MoE expert weights found!")

    del state_dict
    gc.collect()

    # --- Save ---
    args.output_dir.mkdir(parents=True, exist_ok=True)

    merged_config = update_config(config, num_experts)
    with open(args.output_dir / "config.json", "w") as f:
        json.dump(merged_config, f, indent=2)

    # Copy README
    readme_src = Path(__file__).resolve().parent.parent.parent / "outputs" / "exp040_readme" / "README.md"
    if readme_src.exists():
        shutil.copy2(readme_src, args.output_dir / "README.md")
        log.info("Copied README.md model card")

    for fname in [
        "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
        "tokenizer.model", "vocab.json", "merges.txt", "generation_config.json",
    ]:
        src = model_dir / fname
        if src.exists():
            shutil.copy2(src, args.output_dir / fname)
            log.info("Copied %s", fname)

    total_params = sum(t.numel() for t in merged_sd.values())
    log.info("Saving merged model: %d params (%.2fB) to %s",
             total_params, total_params / 1e9, args.output_dir)

    # Save as single file or sharded
    total_bytes = sum(t.numel() * t.element_size() for t in merged_sd.values())
    if total_bytes < 5 * 1024**3:
        save_file(merged_sd, str(args.output_dir / "model.safetensors"))
        log.info("Saved as single file: model.safetensors (%.2f GB)", total_bytes / 1e9)
    else:
        shard_size = 5 * 1024**3
        current_shard = {}
        current_size = 0
        shard_idx = 0
        shard_files = []
        weight_map = {}

        for key in sorted(merged_sd.keys()):
            tensor = merged_sd[key]
            tensor_bytes = tensor.numel() * tensor.element_size()

            if current_size + tensor_bytes > shard_size and current_shard:
                shard_name = f"model-{shard_idx + 1:05d}-of-PLACEHOLDER.safetensors"
                save_file(current_shard, str(args.output_dir / shard_name))
                for k in current_shard:
                    weight_map[k] = shard_name
                shard_files.append(shard_name)
                current_shard = {}
                current_size = 0
                shard_idx += 1

            current_shard[key] = tensor
            current_size += tensor_bytes

        if current_shard:
            shard_name = f"model-{shard_idx + 1:05d}-of-PLACEHOLDER.safetensors"
            save_file(current_shard, str(args.output_dir / shard_name))
            for k in current_shard:
                weight_map[k] = shard_name
            shard_files.append(shard_name)

        # Rename with correct total count
        total_shards = len(shard_files)
        for i, old_name in enumerate(shard_files):
            new_name = f"model-{i + 1:05d}-of-{total_shards:05d}.safetensors"
            (args.output_dir / old_name).rename(args.output_dir / new_name)
            for k, v in weight_map.items():
                if v == old_name:
                    weight_map[k] = new_name

        index = {
            "metadata": {"total_size": total_bytes},
            "weight_map": weight_map,
        }
        with open(args.output_dir / "model.safetensors.index.json", "w") as f:
            json.dump(index, f, indent=2)
        log.info("Saved as %d shards (%.2f GB total)", total_shards, total_bytes / 1e9)

    del merged_sd
    gc.collect()

    # --- Test ---
    if args.test:
        try:
            test_generation(args.output_dir)
        except Exception as e:
            log.error("Generation test failed: %s", e)
            log.info("Model saved successfully but could not run inference test.")
            log.info("This may happen if the model architecture requires MXFP4-aware loading.")

    # --- Push to Hub ---
    if args.push_to_hub:
        log.info("Pushing to %s ...", args.push_to_hub)
        api = HfApi()
        api.create_repo(args.push_to_hub, exist_ok=True)
        api.upload_folder(
            folder_path=str(args.output_dir),
            repo_id=args.push_to_hub,
            commit_message="exp040: GPT-OSS-20B MoE merged to dense via uniform expert averaging (MXFP4 dequantized)",
        )
        log.info("Published: https://huggingface.co/%s", args.push_to_hub)


if __name__ == "__main__":
    main()
