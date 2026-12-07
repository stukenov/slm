#!/usr/bin/env python3
"""Исследование pyannote/segmentation-3.0: спецификации + форма входа/выхода + пробный forward.
Нужно для экспорта в CoreML (Фаза 2 QazSync)."""
import os, warnings
warnings.filterwarnings("ignore")
import torch
from pyannote.audio import Model

tok = os.environ.get("HF_TOKEN") or open(os.path.expanduser("~/.cache/huggingface/token")).read().strip()
m = Model.from_pretrained("pyannote/segmentation-3.0", token=tok)
m.eval()

print("class:", type(m).__name__)
print("sample_rate:", m.audio.sample_rate)
spec = m.specifications
print("specifications:", spec)
print("  duration:", getattr(spec, "duration", "?"))
print("  resolution:", getattr(spec, "resolution", "?"))
print("  classes:", getattr(spec, "classes", "?"))
try:
    print("  powerset_max_classes:", spec.powerset_max_classes)
    print("  num_powerset_classes:", spec.num_powerset_classes)
except Exception as e:
    print("  powerset info:", e)

dur = float(getattr(spec, "duration", 10.0))
n = int(m.audio.sample_rate * dur)
wav = torch.zeros(1, 1, n)
with torch.no_grad():
    out = m(wav)
print("INPUT shape:", tuple(wav.shape), "(1, 1, %d samples = %.2fs)" % (n, dur))
print("OUTPUT shape:", tuple(out.shape), "dtype:", out.dtype)
print("  → (batch, frames, powerset_classes). frames per chunk:", out.shape[1])
