#!/usr/bin/env python3
"""Экспорт pyannote/segmentation-3.0 (PyanNet) в CoreML для QazSync (Фаза 2).
Вход (1,1,160000)=10с@16k → выход (1,589,7) powerset-логиты. Численно сверяет с PyTorch."""
import os, warnings
warnings.filterwarnings("ignore")
import numpy as np
import torch

# pyannote-чекпоинт + torch 2.6+ (weights_only=True по умолчанию): доверяем официальному
# чекпоинту и грузим полностью, иначе UnpicklingError на TorchVersion global.
_orig_load = torch.load
def _patched_load(*a, **k):
    k["weights_only"] = False   # lightning передаёт True явно — переопределяем принудительно
    return _orig_load(*a, **k)
torch.load = _patched_load

import coremltools as ct
from pyannote.audio import Model

# pyannote Model — LightningModule; его `trainer`-property бросает при hasattr во время
# jit.trace (module_has_exports обходит все атрибуты). Глушим, чтобы трейсинг прошёл.
# trainer-property бросает при hasattr во время jit.trace. Глушим в обоих возможных
# пакетах (pyannote 3.x → pytorch_lightning, 4.x → lightning).
for _mod in ("lightning.pytorch.core.module", "pytorch_lightning.core.module"):
    try:
        import importlib
        importlib.import_module(_mod).LightningModule.trainer = property(lambda self: None)
    except Exception:
        pass

OUT = os.path.join(os.path.dirname(__file__), "models", "pyannote_segmentation.mlpackage")

tok = os.environ.get("HF_TOKEN") or open(os.path.expanduser("~/.cache/huggingface/token")).read().strip()
m = Model.from_pretrained("pyannote/segmentation-3.0", token=tok).eval()

N = 160000
example = torch.zeros(1, 1, N)
print("tracing…")
traced = torch.jit.trace(m, example, strict=False)

print("converting to CoreML (neuralnetwork frontend)…")
mlmodel = ct.convert(
    traced,
    inputs=[ct.TensorType(name="audio", shape=(1, 1, N), dtype=np.float32)],
    compute_units=ct.ComputeUnit.ALL,
    convert_to="neuralnetwork",
)
mlmodel.save(OUT)
print("saved:", OUT)

# ── численная проверка ──────────────────────────────────────────────────────
rng = np.random.default_rng(0)
x = (rng.standard_normal((1, 1, N)).astype(np.float32)) * 0.1
with torch.no_grad():
    ref = m(torch.from_numpy(x)).numpy()
pred = mlmodel.predict({"audio": x})
key = list(pred.keys())[0]
p = np.array(pred[key])
print("ref shape:", ref.shape, "coreml shape:", p.shape, "coreml out key:", key)
if p.shape == ref.shape:
    d = np.abs(ref - p)
    print("max abs diff: %.5f  mean abs diff: %.6f" % (d.max(), d.mean()))
    # argmax по powerset совпадает?
    agree = (ref.argmax(-1) == p.argmax(-1)).mean()
    print("powerset argmax agreement: %.4f" % agree)
else:
    print("SHAPE MISMATCH")
