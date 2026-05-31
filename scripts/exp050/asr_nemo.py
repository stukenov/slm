#!/usr/bin/env python3
"""exp050 ASR candidate A — NVIDIA stt_kk_ru_fastconformer_hybrid_large (joint KK+RU).

FastConformer-Hybrid (Transducer). Chunks long audio into windows for transcription.
Usage: asr_nemo.py <wav_16k_mono> <out_json>
Run in the NEMO venv (.venv_nemo).
"""
import sys, json, time, tempfile, os
import numpy as np
import soundfile as sf
import nemo.collections.asr as nemo_asr

MODEL = "nvidia/stt_kk_ru_fastconformer_hybrid_large"
SR = 16000
WIN = 28.0          # seconds per chunk
HOP = 28.0          # non-overlapping windows

def main():
    wav, out = sys.argv[1], sys.argv[2]
    audio, sr = sf.read(wav)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != SR:
        raise SystemExit(f"expected 16kHz, got {sr}")

    model = nemo_asr.models.EncDecHybridRNNTCTCBPEModel.from_pretrained(MODEL)
    try:
        model = model.cuda()
    except Exception:
        pass

    win = int(WIN * SR)
    starts = list(range(0, len(audio), win))
    paths, spans = [], []
    tmp = tempfile.mkdtemp(prefix="nemo_chunks_")
    for i, s in enumerate(starts):
        seg = audio[s:s + win]
        if len(seg) < SR * 0.2:
            continue
        p = os.path.join(tmp, f"c{i:04d}.wav")
        sf.write(p, seg, SR, subtype="PCM_16")
        paths.append(p)
        spans.append((s / SR, min((s + win), len(audio)) / SR))

    t0 = time.time()
    hyps = model.transcribe(paths, batch_size=8)
    dt = time.time() - t0
    # NeMo may return list[str] or list[Hypothesis]
    def text_of(h):
        return h.text if hasattr(h, "text") else (h[0] if isinstance(h, (list, tuple)) else str(h))
    texts = [text_of(h) for h in hyps]

    segments = [{"start": round(a, 2), "end": round(b, 2), "text": t.strip()}
                for (a, b), t in zip(spans, texts)]
    full = " ".join(s["text"] for s in segments if s["text"])
    json.dump({"model": MODEL, "rtf_seconds": dt, "text": full, "segments": segments},
              open(out, "w"), ensure_ascii=False, indent=2)
    print(f"[nemo] {len(segments)} chunks, {dt:.1f}s -> {out}")
    print(full[:500])

if __name__ == "__main__":
    main()
