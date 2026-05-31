#!/usr/bin/env python3
"""exp050 diarization — pyannote/speaker-diarization-3.1 (baseline; DiariZen v2 is the exp051 upgrade).

Usage: diarize.py <wav_16k_mono> <out_json>
Run in MAIN venv (.venv). Needs HF token + accepted pyannote gates.
"""
import sys, json, os, time
import torch
from pyannote.audio import Pipeline

MODEL = "pyannote/speaker-diarization-3.1"

def main():
    wav, out = sys.argv[1], sys.argv[2]
    token = os.environ.get("HF_TOKEN") or open(os.path.expanduser("~/.cache/huggingface/token")).read().strip()
    try:
        pipe = Pipeline.from_pretrained(MODEL, token=token)
    except TypeError:
        pipe = Pipeline.from_pretrained(MODEL, use_auth_token=token)
    if torch.cuda.is_available():
        pipe.to(torch.device("cuda"))

    t0 = time.time()
    diar = pipe(wav)
    dt = time.time() - t0

    # pyannote 4.x returns DiarizeOutput; 3.x returns an Annotation directly
    ann = getattr(diar, "speaker_diarization", diar)
    turns = [{"start": round(seg.start, 2), "end": round(seg.end, 2), "speaker": spk}
             for seg, _, spk in ann.itertracks(yield_label=True)]
    speakers = sorted({t["speaker"] for t in turns})
    json.dump({"model": MODEL, "seconds": dt, "num_speakers": len(speakers),
               "speakers": speakers, "turns": turns},
              open(out, "w"), ensure_ascii=False, indent=2)
    print(f"[pyannote] {len(speakers)} speakers, {len(turns)} turns, {dt:.1f}s -> {out}")

if __name__ == "__main__":
    main()
