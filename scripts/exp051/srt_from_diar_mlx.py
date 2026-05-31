#!/usr/bin/env python3
"""exp051 — diarize-then-ASR-per-turn on Apple Silicon (MLX FastConformer).

Port of exp050 srt_from_diar.py. Reads diarization turns, merges consecutive
same-speaker turns, slices the audio per merged turn, transcribes each with the
MLX FastConformer (Metal-accelerated), writes a speaker-labeled SRT + plain TXT.
No normalization (raw ASR -> codex handles the rest).

Usage: srt_from_diar_mlx.py <wav_16k_mono> <diar_json> <out_srt> <out_txt> [--model MODEL]
Run in .venv_mac.
"""
import sys, os, json, tempfile, argparse
import numpy as np
import soundfile as sf

DEFAULT_MODEL = os.path.join(os.path.dirname(__file__), "models", "stt_kk_ru_fastconformer_mlx")
SR = 16000
GAP_MERGE = 0.8     # merge same-speaker turns if gap < this
MAX_CUE = 15.0      # split a merged turn longer than this
MIN_DUR = 0.30      # skip turns shorter than this


def ts(sec):
    if sec < 0:
        sec = 0
    h = int(sec // 3600); m = int((sec % 3600) // 60); s = int(sec % 60)
    ms = int(round((sec - int(sec)) * 1000))
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def merge_turns(turns):
    turns = sorted(turns, key=lambda t: t["start"])
    out = []
    for t in turns:
        if out and t["speaker"] == out[-1]["speaker"] \
           and t["start"] - out[-1]["end"] < GAP_MERGE \
           and (t["end"] - out[-1]["start"]) <= MAX_CUE:
            out[-1]["end"] = t["end"]
        else:
            out.append({"start": t["start"], "end": t["end"], "speaker": t["speaker"]})
    return [t for t in out if t["end"] - t["start"] >= MIN_DUR]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wav"); ap.add_argument("diar_json")
    ap.add_argument("out_srt"); ap.add_argument("out_txt")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    args = ap.parse_args()

    audio, sr = sf.read(args.wav)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    assert sr == SR, f"need 16kHz, got {sr}"
    turns = merge_turns(json.load(open(args.diar_json))["turns"])

    from parakeet_mlx import from_pretrained
    print(f"[srt] loading {args.model}")
    model = from_pretrained(args.model)

    tmp = tempfile.mkdtemp(prefix="srt_turns_")
    srt, plain = [], []
    n = 0
    for i, t in enumerate(turns):
        seg = audio[int(t["start"] * SR):int(t["end"] * SR)]
        p = os.path.join(tmp, f"t{i:04d}.wav")
        sf.write(p, seg, SR, subtype="PCM_16")
        txt = model.transcribe(p).text.strip()
        if not txt:
            continue
        n += 1
        srt.append(f"{n}\n{ts(t['start'])} --> {ts(t['end'])}\n[{t['speaker']}] {txt}\n")
        plain.append(f"[{ts(t['start'])}] {t['speaker']}: {txt}")
        os.remove(p)

    open(args.out_srt, "w", encoding="utf-8").write("\n".join(srt))
    open(args.out_txt, "w", encoding="utf-8").write("\n".join(plain) + "\n")
    print(f"[srt] {n} cues -> {args.out_srt} / {args.out_txt}")


if __name__ == "__main__":
    main()
