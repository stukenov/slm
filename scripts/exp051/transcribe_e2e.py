#!/usr/bin/env python3
"""Standalone transcription with the exp051 CoreML e2e FastConformer (KK-RU).

No NeMo at inference: the e2e .mlpackage bakes the mel frontend into the graph,
so it takes raw 16 kHz mono audio [1, n_samp] directly. Greedy CTC decode with
per-frame timing -> plain .txt + timestamped .srt.

Usage: transcribe_e2e.py <audio_16k_mono.wav> <out_basepath>
Run in .venv_export.
"""
import os, sys, json
import numpy as np
import soundfile as sf
import coremltools as ct

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, "models")
SR = 16000


def fmt_ts(t):
    h = int(t // 3600); m = int((t % 3600) // 60); s = int(t % 60); ms = int(round((t - int(t)) * 1000))
    if ms == 1000:
        s += 1; ms = 0
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def greedy_ctc_timed(logp, vocab, blank, frame_dur, t_offset):
    """Collapse CTC, returning words with (start_s, text)."""
    ids = logp.argmax(-1).reshape(-1).tolist()
    words = []           # list of [start_s, text]
    prev = -1
    for f, i in enumerate(ids):
        if i == prev:
            continue
        prev = i
        if i == blank or i >= len(vocab):
            continue
        tok = vocab[i]
        t = t_offset + f * frame_dur
        if tok.startswith("▁"):
            words.append([t, tok[1:]])
        else:
            if not words:
                words.append([t, tok])
            else:
                words[-1][1] += tok
    return [w for w in words if w[1]]


def group_segments(words, max_span=6.0, max_chars=90):
    """Group words into subtitle segments by time span / length."""
    segs = []
    cur = []
    start = None
    for t, w in words:
        if not cur:
            start = t
        span = t - start
        clen = sum(len(x[1]) + 1 for x in cur)
        if cur and (span > max_span or clen > max_chars):
            segs.append((start, cur[-1][0], " ".join(x[1] for x in cur)))
            cur = []
            start = t
        cur.append([t, w])
    if cur:
        segs.append((start, cur[-1][0], " ".join(x[1] for x in cur)))
    return segs


def main():
    audio_path, out_base = sys.argv[1], sys.argv[2]
    vocab = open(os.path.join(MODELS, "vocab.txt"), encoding="utf-8").read().split("\n")
    blank = len(vocab)
    meta = json.load(open(os.path.join(MODELS, "coreml_meta.json")))
    chunk_s = meta["chunk_s"]
    step = int(chunk_s * SR)

    mlpath = os.path.join(MODELS, "stt_kk_ru_fastconformer_ctc_e2e.mlpackage")
    try:
        mlm = ct.models.MLModel(mlpath, compute_units=ct.ComputeUnit.ALL)
    except Exception:
        mlm = ct.models.MLModel(mlpath, compute_units=ct.ComputeUnit.CPU_ONLY)
    out_name = mlm.get_spec().description.output[0].name

    audio, sr = sf.read(audio_path)
    if audio.ndim > 1:
        audio = audio.mean(1)
    assert sr == SR, f"need 16k, got {sr}"
    audio = audio.astype(np.float32)

    all_words = []
    n = max(1, (len(audio) + step - 1) // step)
    for ci in range(n):
        c = audio[ci * step:(ci + 1) * step]
        if len(c) < SR // 2:
            break
        cc = np.zeros(step, dtype=np.float32)
        cc[:len(c)] = c
        feats = {"audio_signal": cc[None, :], "length": np.array([step], dtype=np.int32)}
        logp = np.asarray(mlm.predict(feats)[out_name])
        T = logp.shape[1] if logp.ndim == 3 else logp.shape[0]
        frame_dur = chunk_s / T
        t_offset = ci * chunk_s
        # only keep words whose start is inside the real (non-padded) audio
        real_s = t_offset + len(c) / SR
        words = greedy_ctc_timed(logp, vocab, blank, frame_dur, t_offset)
        words = [w for w in words if w[0] < real_s + 0.5]
        all_words.extend(words)
        print(f"[chunk {ci+1}/{n}] {len(words)} words")

    text = " ".join(w[1] for w in all_words).strip()
    with open(out_base + ".txt", "w", encoding="utf-8") as f:
        f.write(text + "\n")

    segs = group_segments(all_words)
    with open(out_base + ".srt", "w", encoding="utf-8") as f:
        for i, (st, en, tx) in enumerate(segs, 1):
            en = max(en, st + 0.8)
            f.write(f"{i}\n{fmt_ts(st)} --> {fmt_ts(en)}\n{tx}\n\n")

    print(f"\n--- TXT ---\n{text}\n")
    print(f"wrote {out_base}.txt  ({len(text)} chars)")
    print(f"wrote {out_base}.srt  ({len(segs)} segments)")


if __name__ == "__main__":
    main()
