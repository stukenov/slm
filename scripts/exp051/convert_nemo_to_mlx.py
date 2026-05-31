#!/usr/bin/env python3
"""exp051 — convert the NVIDIA KK-RU FastConformer `.nemo` to an MLX-loadable repo.

The `.nemo` file is a tar of:
  - model_config.yaml   (architecture)
  - model_weights.ckpt  (torch state_dict)
  - tokenizer artifacts (SentencePiece .model / vocab)

parakeet-mlx mirrors NeMo's module names, so the conversion is mostly mechanical:
dump the torch weights to safetensors (keeping NeMo names), translate the yaml
config to the json parakeet-mlx expects, and copy the tokenizer. No NeMo install
needed on the Mac (only torch + pyyaml + safetensors), which keeps the env lean.

This targets the CTC head first (simplest decode path); the RNNT/joint weights are
also dumped so an RNNT loader can be wired later.

Usage: convert_nemo_to_mlx.py [--repo nvidia/stt_kk_ru_fastconformer_hybrid_large] [--out DIR]
Run in .venv_mac.
"""
import os, sys, json, argparse, tarfile, tempfile, glob

HERE = os.path.dirname(__file__)
DEFAULT_OUT = os.path.join(HERE, "models", "stt_kk_ru_fastconformer_mlx")


def fetch_nemo(repo):
    from huggingface_hub import hf_hub_download, list_repo_files
    files = list_repo_files(repo)
    nemo = [f for f in files if f.endswith(".nemo")]
    if not nemo:
        sys.exit(f"[convert] no .nemo in {repo}; files={files}")
    print(f"[convert] downloading {nemo[0]} from {repo}")
    return hf_hub_download(repo, nemo[0])


def remap_for_parakeet_mlx(sd):
    """parakeet-mlx mirrors NeMo names except: the RNNT prediction LSTM uses MLX
    layout (Wx/Wh/single bias), and the mel frontend buffers are recomputed, not
    stored. Translate those 6 tensors; everything else passes through unchanged."""
    drop = {"preprocessor.featurizer.fb", "preprocessor.featurizer.window"}
    out, bias_ih, bias_hh = {}, {}, {}
    for k, v in sd.items():
        if k in drop:
            continue
        if k.endswith("dec_rnn.lstm.weight_ih_l0"):
            out[k.replace("weight_ih_l0", "0.Wx")] = v
        elif k.endswith("dec_rnn.lstm.weight_hh_l0"):
            out[k.replace("weight_hh_l0", "0.Wh")] = v
        elif k.endswith("dec_rnn.lstm.bias_ih_l0"):
            bias_ih[k.rsplit(".", 1)[0]] = v
        elif k.endswith("dec_rnn.lstm.bias_hh_l0"):
            bias_hh[k.rsplit(".", 1)[0]] = v
        elif k.endswith(".weight") and v.dim() == 4:
            out[k] = v.permute(0, 2, 3, 1).contiguous()      # conv2d O,I,H,W -> MLX O,H,W,I
        elif k.endswith(".weight") and v.dim() == 3 and "conv" in k:
            out[k] = v.permute(0, 2, 1).contiguous()         # conv1d O,I,k -> MLX O,k,I
        else:
            out[k] = v
    for base, v in bias_ih.items():
        out[base + ".0.bias"] = v + bias_hh[base]  # MLX LSTM has one bias = ih + hh
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="nvidia/stt_kk_ru_fastconformer_hybrid_large")
    ap.add_argument("--nemo", default=None, help="local .nemo (skip download)")
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args()

    nemo_path = args.nemo or fetch_nemo(args.repo)
    os.makedirs(args.out, exist_ok=True)
    ex = tempfile.mkdtemp(prefix="nemo_")
    with tarfile.open(nemo_path) as t:
        t.extractall(ex)
    # .nemo sometimes nests; find the artifacts wherever they landed
    def find(pat):
        hits = glob.glob(os.path.join(ex, "**", pat), recursive=True)
        return hits[0] if hits else None

    cfg_yaml = find("*model_config.yaml") or find("*.yaml")
    ckpt = find("*model_weights.ckpt") or find("*.ckpt")
    print(f"[convert] config={cfg_yaml}\n[convert] ckpt={ckpt}")

    import yaml, torch
    from safetensors.torch import save_file
    cfg = yaml.safe_load(open(cfg_yaml))

    # report architecture so we can confirm parakeet-mlx compatibility
    enc = cfg.get("encoder", {})
    print(f"[convert] encoder._target_={enc.get('_target_')} d_model={enc.get('d_model')} "
          f"n_layers={enc.get('n_layers')} self_attn={enc.get('self_attention_model')}")
    print(f"[convert] decoder._target_={cfg.get('decoder', {}).get('_target_')}")
    print(f"[convert] aux_ctc={'aux_ctc' in cfg}")

    sd = torch.load(ckpt, map_location="cpu", weights_only=True)  # NeMo ckpt = pure tensors
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    sd = {k: v.contiguous() for k, v in sd.items() if hasattr(v, "contiguous")}
    print(f"[convert] {len(sd)} weight tensors")
    sd = remap_for_parakeet_mlx(sd)
    print(f"[convert] {len(sd)} tensors after parakeet-mlx remap")
    save_file(sd, os.path.join(args.out, "model.safetensors"))

    # tokenizer
    for tok in glob.glob(os.path.join(ex, "**", "*tokenizer*"), recursive=True) + \
               glob.glob(os.path.join(ex, "**", "*.model"), recursive=True):
        if os.path.isfile(tok):
            import shutil
            shutil.copy(tok, os.path.join(args.out, os.path.basename(tok)))

    json.dump(cfg, open(os.path.join(args.out, "config.json"), "w"), ensure_ascii=False, indent=2)
    print(f"[convert] wrote {args.out}")
    print("[convert] NEXT: load with parakeet-mlx; if key/shape mismatch, see printed arch above.")


if __name__ == "__main__":
    main()
