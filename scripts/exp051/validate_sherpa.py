#!/usr/bin/env python3
"""Валидация sherpa-onnx offline speaker diarization (pyannote seg + wespeaker emb).
Подтверждает, что ONNX-модели совместимы и pipeline отрабатывает."""
import sys, numpy as np, sherpa_onnx

MDIR = sys.argv[1] if len(sys.argv) > 1 else "."
seg = MDIR + "/segmentation.onnx"
emb = MDIR + "/embedding.onnx"

config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
    segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
        pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(model=seg),
    ),
    embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=emb),
    clustering=sherpa_onnx.FastClusteringConfig(num_clusters=-1, threshold=0.5),
    min_duration_on=0.3,
    min_duration_off=0.5,
)
if not config.validate():
    print("CONFIG INVALID"); sys.exit(1)

sd = sherpa_onnx.OfflineSpeakerDiarization(config)
print("OK: OfflineSpeakerDiarization создан. sample_rate:", sd.sample_rate)

# 8с синтетики: две частоты подряд. pyannote вернёт мало/ноль (не речь), но pipeline
# должен отработать без ошибок — это валидация совместимости моделей.
sr = sd.sample_rate
t = np.linspace(0, 8, sr * 8, endpoint=False)
w = np.where(t < 4, 0.3 * np.sin(2 * np.pi * 140 * t), 0.3 * np.sin(2 * np.pi * 240 * t)).astype(np.float32)
res = sd.process(w).sort_by_start_time()
print("segments:", len(res))
for s in res[:10]:
    print(f"  {s.start:.2f}-{s.end:.2f}  speaker_{s.speaker}")
print("PIPELINE OK")
