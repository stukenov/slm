#!/usr/bin/env python3
"""exp051 diarization — pyannote/speaker-diarization-3.1 on Apple Silicon (MPS).

Port of exp050 diarize.py: same model/output, but moves the pipeline to the MPS
device. pyannote has a few ops MPS doesn't implement -> set
PYTORCH_ENABLE_MPS_FALLBACK=1 (done below) so they fall back to CPU instead of
crashing. On an 8 GB M1 this still beats pure CPU for the embedding/segmentation nets.

Usage: diarize_mac.py <wav_16k_mono> <out_json>
Run in .venv_mac. Needs HF token + accepted pyannote gates.
"""
import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import sys, json, time
import torch
from pyannote.audio import Pipeline

MODEL = "pyannote/speaker-diarization-3.1"


def pick_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main():
    wav, out = sys.argv[1], sys.argv[2]
    token = os.environ.get("HF_TOKEN") or open(os.path.expanduser("~/.cache/huggingface/token")).read().strip()
    try:
        pipe = Pipeline.from_pretrained(MODEL, token=token)
    except TypeError:
        pipe = Pipeline.from_pretrained(MODEL, use_auth_token=token)

    dev = pick_device()
    pipe.to(dev)
    print(f"[pyannote] device={dev}")

    t0 = time.time()
    diar = pipe(wav)
    dt = time.time() - t0

    ann = getattr(diar, "speaker_diarization", diar)  # pyannote 4.x DiarizeOutput vs 3.x Annotation
    turns = [{"start": round(seg.start, 2), "end": round(seg.end, 2), "speaker": spk}
             for seg, _, spk in ann.itertracks(yield_label=True)]
    speakers = sorted({t["speaker"] for t in turns})
    json.dump({"model": MODEL, "device": str(dev), "seconds": dt, "num_speakers": len(speakers),
               "speakers": speakers, "turns": turns},
              open(out, "w"), ensure_ascii=False, indent=2)
    print(f"[pyannote] {len(speakers)} speakers, {len(turns)} turns, {dt:.1f}s -> {out}")


if __name__ == "__main__":
    main()
