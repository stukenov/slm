#!/usr/bin/env python3
"""Word-level timestamps from NeMo FastConformer (KK-RU hybrid).

Uses NeMo's native timestamps=True -> per-word and per-segment start/end (sec).
Emits: <base>_words.json, <base>_words.srt (one cue/word), <base>_karaoke.ass
(segment cues with \\k karaoke tags for word-by-word highlight).

Usage: word_timestamps.py <audio_16k_mono.wav> <out_base>
Run in .venv_export.
"""
import os, sys, json
import nemo.collections.asr as nemo_asr

M = "nvidia/stt_kk_ru_fastconformer_hybrid_large"


def fmt_srt(t):
    h = int(t // 3600); m = int((t % 3600) // 60); s = int(t % 60); ms = int(round((t - int(t)) * 1000))
    if ms == 1000:
        s += 1; ms = 0
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def fmt_ass(t):
    h = int(t // 3600); m = int((t % 3600) // 60); s = t % 60
    return f"{h:d}:{m:02d}:{s:05.2f}"


def main():
    wav, base = sys.argv[1], sys.argv[2]
    print("[ts] loading NeMo")
    model = nemo_asr.models.EncDecHybridRNNTCTCBPEModel.from_pretrained(M, map_location="cpu")
    model.eval()

    print("[ts] transcribe w/ timestamps")
    out = model.transcribe([wav], timestamps=True, batch_size=1)
    h = out[0]
    ts = h.timestamp
    words = ts.get("word", [])
    segs = ts.get("segment", [])

    def g(d, *ks):
        for k in ks:
            if k in d:
                return d[k]
        return None

    W = [{"word": g(w, "word", "char"), "start": float(g(w, "start")), "end": float(g(w, "end"))}
         for w in words]
    S = [{"text": g(s, "segment"), "start": float(g(s, "start")), "end": float(g(s, "end"))}
         for s in segs] if segs else []

    json.dump({"text": h.text, "words": W, "segments": S},
              open(base + "_words.json", "w"), ensure_ascii=False, indent=2)

    # per-word SRT
    with open(base + "_words.srt", "w", encoding="utf-8") as f:
        for i, w in enumerate(W, 1):
            f.write(f"{i}\n{fmt_srt(w['start'])} --> {fmt_srt(w['end'])}\n{w['word']}\n\n")

    # karaoke ASS: group words into segments (use NeMo segments if present, else by gap)
    if not S:
        S, cur, st = [], [], None
        for w in W:
            if not cur:
                st = w["start"]
            if cur and (w["start"] - cur[-1]["end"] > 0.6 or w["end"] - st > 6):
                S.append({"start": st, "end": cur[-1]["end"], "_w": cur}); cur = []; st = w["start"]
            cur.append(w)
        if cur:
            S.append({"start": st, "end": cur[-1]["end"], "_w": cur})
    else:
        # bucket words into NeMo segments by time
        for s in S:
            s["_w"] = [w for w in W if w["start"] >= s["start"] - 0.05 and w["start"] < s["end"] + 0.05]

    head = (
        "[Script Info]\nScriptType: v4.00+\nPlayResX: 1280\nPlayResY: 720\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        "Style: Karaoke,Arial,48,&H00FFFFFF,&H0000C8FF,&H00000000,&H64000000,"
        "-1,0,0,0,100,100,0,0,1,3,1,2,40,40,60,1\n\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    with open(base + "_karaoke.ass", "w", encoding="utf-8") as f:
        f.write(head)
        for s in S:
            ws = s.get("_w", [])
            if not ws:
                continue
            parts = []
            for j, w in enumerate(ws):
                nxt = ws[j + 1]["start"] if j + 1 < len(ws) else w["end"]
                dur_cs = max(1, int(round((nxt - w["start"]) * 100)))  # \k in centiseconds
                parts.append(f"{{\\k{dur_cs}}}{w['word']} ")
            f.write(f"Dialogue: 0,{fmt_ass(s['start'])},{fmt_ass(s['end'])},Karaoke,,0,0,0,,{''.join(parts).strip()}\n")

    print(f"\ntext: {h.text}\n")
    print(f"words: {len(W)}  segments: {len(S)}")
    print(f"wrote {base}_words.json / _words.srt / _karaoke.ass")


if __name__ == "__main__":
    main()
