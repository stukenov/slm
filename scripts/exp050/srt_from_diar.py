#!/usr/bin/env python3
"""exp050 — diarize-then-ASR-per-turn -> SRT (+ simple txt). No normalization, no summary.

Reads diarization turns, merges consecutive same-speaker turns (small gaps), slices the
audio per merged turn, transcribes each with NVIDIA FastConformer, writes a speaker-labeled
SRT and a plain txt. Speaker<->text alignment is exact (one ASR pass per speaker turn).

Usage: srt_from_diar.py <wav_16k_mono> <diar_json> <out_srt> <out_txt>
Run in the NEMO venv (.venv_nemo).
"""
import sys, json, os, tempfile
import numpy as np
import soundfile as sf
import nemo.collections.asr as nemo_asr

MODEL = "nvidia/stt_kk_ru_fastconformer_hybrid_large"
SR = 16000
GAP_MERGE = 0.8     # merge same-speaker turns if gap < this
MAX_CUE = 15.0      # split a merged turn longer than this
MIN_DUR = 0.30      # skip turns shorter than this

def ts(sec):
    if sec < 0: sec = 0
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
    wav, diar_json, out_srt, out_txt = sys.argv[1:5]
    audio, sr = sf.read(wav)
    if audio.ndim > 1: audio = audio.mean(axis=1)
    assert sr == SR, f"need 16kHz, got {sr}"
    turns = merge_turns(json.load(open(diar_json))["turns"])

    model = nemo_asr.models.EncDecHybridRNNTCTCBPEModel.from_pretrained(MODEL)
    try: model = model.cuda()
    except Exception: pass

    tmp = tempfile.mkdtemp(prefix="srt_turns_")
    paths = []
    for i, t in enumerate(turns):
        seg = audio[int(t["start"] * SR):int(t["end"] * SR)]
        p = os.path.join(tmp, f"t{i:04d}.wav")
        sf.write(p, seg, SR, subtype="PCM_16")
        paths.append(p)

    hyps = model.transcribe(paths, batch_size=16)
    def text_of(h): return h.text if hasattr(h, "text") else (h[0] if isinstance(h, (list, tuple)) else str(h))
    texts = [text_of(h).strip() for h in hyps]

    srt, plain = [], []
    n = 0
    for t, txt in zip(turns, texts):
        if not txt: continue
        n += 1
        srt.append(f"{n}\n{ts(t['start'])} --> {ts(t['end'])}\n[{t['speaker']}] {txt}\n")
        plain.append(f"[{ts(t['start'])}] {t['speaker']}: {txt}")
    open(out_srt, "w", encoding="utf-8").write("\n".join(srt))
    open(out_txt, "w", encoding="utf-8").write("\n".join(plain) + "\n")
    print(f"[srt] {n} cues -> {out_srt} / {out_txt}")

if __name__ == "__main__":
    main()
