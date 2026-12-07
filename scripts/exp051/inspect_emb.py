#!/usr/bin/env python3
"""Исследование embedding-модели pyannote 3.1 (wespeaker-voxceleb-resnet34-LM)."""
import os, warnings
warnings.filterwarnings("ignore")
import torch
from pyannote.audio import Model

tok = os.environ.get("HF_TOKEN") or open(os.path.expanduser("~/.cache/huggingface/token")).read().strip()
m = Model.from_pretrained("pyannote/wespeaker-voxceleb-resnet34-LM", token=tok).eval()
print("class:", type(m).__name__)
print("sample_rate:", m.audio.sample_rate)
try:
    print("dimension:", m.dimension)
except Exception as e:
    print("dimension:", e)

for dur in [2.0, 3.0, 5.0]:
    n = int(m.audio.sample_rate * dur)
    wav = torch.zeros(1, 1, n)
    try:
        with torch.no_grad():
            out = m(wav)
        print(f"dur={dur}s  input {tuple(wav.shape)} → output {tuple(out.shape)}")
    except Exception as e:
        print(f"dur={dur}s  ERROR: {type(e).__name__}: {str(e)[:120]}")
