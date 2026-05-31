#!/usr/bin/env python3
"""exp051 — FastConformer ASR on Apple Silicon via MLX (Metal/ANE accelerated).

Loads a parakeet-mlx FastConformer model (the KK-RU checkpoint once converted to
MLX format, see convert_nemo_to_mlx.py) and transcribes audio. Same role as
exp050 asr_nemo.py, but Metal-accelerated instead of CUDA.

Usage:
    asr_mlx.py <wav_or_dir_of_wavs> <out_json> [--model MODEL]

MODEL is a parakeet-mlx HF id or a local converted dir. Defaults to the local
KK-RU conversion produced by convert_nemo_to_mlx.py.
Run in .venv_mac.
"""
import sys, os, json, argparse, glob

DEFAULT_MODEL = os.path.join(os.path.dirname(__file__), "models", "stt_kk_ru_fastconformer_mlx")


def transcribe_one(model, path):
    # parakeet-mlx chunks long audio internally; keep an explicit window for 8 GB RAM.
    res = model.transcribe(path, chunk_duration=28.0, overlap_duration=2.0)
    segs = []
    for s in getattr(res, "sentences", []) or []:
        segs.append({"start": float(s.start), "end": float(s.end), "text": s.text.strip()})
    return {"text": res.text.strip(), "segments": segs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("audio")
    ap.add_argument("out_json")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    args = ap.parse_args()

    from parakeet_mlx import from_pretrained
    print(f"[asr] loading {args.model}")
    model = from_pretrained(args.model)

    if os.path.isdir(args.audio):
        paths = sorted(glob.glob(os.path.join(args.audio, "*.wav")))
    else:
        paths = [args.audio]

    out = {}
    for p in paths:
        print(f"[asr] {os.path.basename(p)}")
        out[os.path.basename(p)] = transcribe_one(model, p)

    json.dump(out, open(args.out_json, "w"), ensure_ascii=False, indent=2)
    print(f"[asr] wrote {args.out_json}")


if __name__ == "__main__":
    main()
