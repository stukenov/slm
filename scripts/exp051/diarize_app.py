#!/usr/bin/env python3
"""Диаризация для приложения QazSync.AI — pyannote/speaker-diarization-3.1 на Apple Silicon.

Аудио читается через soundfile и передаётся в pipeline как waveform-словарь, минуя
torchcodec (его dylib на этой машине не загружается в pyannote.audio 4.x). MPS с
CPU-fallback для операций, которых нет на MPS.

Usage: diarize_app.py <wav_mono> <out_json>
Needs: HF token (env HF_TOKEN или ~/.cache/huggingface/token) + accepted pyannote gates.
"""
import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import sys, json, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
import soundfile as sf
import torch
from pyannote.audio import Pipeline

MODEL = "pyannote/speaker-diarization-3.1"


def main():
    wav, out = sys.argv[1], sys.argv[2]
    token = os.environ.get("HF_TOKEN") or \
        open(os.path.expanduser("~/.cache/huggingface/token")).read().strip()
    try:
        pipe = Pipeline.from_pretrained(MODEL, token=token)
    except TypeError:
        pipe = Pipeline.from_pretrained(MODEL, use_auth_token=token)

    dev = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    pipe.to(dev)

    data, sr = sf.read(wav, dtype="float32")
    if data.ndim > 1:            # → mono
        data = data.mean(axis=1)
    waveform = torch.from_numpy(np.ascontiguousarray(data)).unsqueeze(0)  # (1, time)

    t0 = time.time()
    diar = pipe({"waveform": waveform, "sample_rate": sr})
    dt = time.time() - t0

    ann = getattr(diar, "speaker_diarization", diar)  # pyannote 4.x DiarizeOutput vs 3.x Annotation
    turns = [{"start": round(seg.start, 2), "end": round(seg.end, 2), "speaker": spk}
             for seg, _, spk in ann.itertracks(yield_label=True)]
    speakers = sorted({t["speaker"] for t in turns})
    json.dump({"model": MODEL, "device": str(dev), "seconds": dt,
               "num_speakers": len(speakers), "speakers": speakers, "turns": turns},
              open(out, "w"), ensure_ascii=False, indent=2)
    print(f"[pyannote] {len(speakers)} speakers, {len(turns)} turns, {dt:.1f}s -> {out}")


if __name__ == "__main__":
    main()
