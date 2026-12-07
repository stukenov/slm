#!/usr/bin/env python3
"""Build a word-karaoke ASS from a (corrected) SRT.

Within each cue, spread the words across [start,end] weighted by char length,
then snap each word start to the nearest NeMo word-timestamp inside the window
if a *_words.json is given (keeps correct text, real timing). Output: ASS with
\\k karaoke tags so the highlight sweeps word-by-word.

Usage: karaoke_from_srt.py <in.srt> <out.ass> [words.json]
"""
import os, sys, re, json


def parse_srt(p):
    blocks = re.split(r"\n\s*\n", open(p, encoding="utf-8").read().strip())
    cues = []
    for b in blocks:
        lines = [l for l in b.splitlines() if l.strip()]
        if len(lines) < 2:
            continue
        tl = next((l for l in lines if "-->" in l), None)
        if not tl:
            continue
        a, c = tl.split("-->")
        txt = " ".join(lines[lines.index(tl) + 1:])
        cues.append((to_s(a), to_s(c), txt.strip()))
    return cues


def to_s(t):
    t = t.strip().replace(".", ",")
    h, m, rest = t.split(":")
    s, ms = rest.split(",")
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000


def fmt_ass(t):
    h = int(t // 3600); m = int((t % 3600) // 60); s = t % 60
    return f"{h:d}:{m:02d}:{s:05.2f}"


HEAD = (
    "[Script Info]\nScriptType: v4.00+\nPlayResX: 1280\nPlayResY: 720\nWrapStyle: 2\n\n"
    "[V4+ Styles]\n"
    "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
    "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
    "Alignment, MarginL, MarginR, MarginV, Encoding\n"
    "Style: Karaoke,Arial,52,&H00FFFFFF,&H00F0A000,&H00202020,&H80000000,"
    "-1,0,0,0,100,100,0,0,1,3,2,2,60,60,55,1\n\n"
    "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
)


def main():
    srt, out = sys.argv[1], sys.argv[2]
    wjson = sys.argv[3] if len(sys.argv) > 3 else None
    nemo = json.load(open(wjson))["words"] if wjson and os.path.exists(wjson) else []

    cues = parse_srt(srt)
    with open(out, "w", encoding="utf-8") as f:
        f.write(HEAD)
        for st, en, txt in cues:
            words = txt.split()
            if not words:
                continue
            span = max(0.2, en - st)
            # NeMo word starts inside this window (real timing anchors)
            anchors = [w["start"] for w in nemo if st - 0.15 <= w["start"] <= en + 0.15]
            n = len(words)
            # base char-weighted starts
            weights = [len(w) + 1 for w in words]
            tot = sum(weights)
            acc, starts = 0, []
            for w in weights:
                starts.append(st + span * acc / tot)
                acc += w
            starts.append(en)
            # if anchor count matches word count, use real timing
            if len(anchors) == n:
                anchors_sorted = sorted(anchors) + [en]
                starts = anchors_sorted
            parts = []
            for i, w in enumerate(words):
                dur_cs = max(1, int(round((starts[i + 1] - starts[i]) * 100)))
                parts.append(f"{{\\k{dur_cs}}}{w} ")
            f.write(f"Dialogue: 0,{fmt_ass(st)},{fmt_ass(en)},Karaoke,,0,0,0,,{''.join(parts).strip()}\n")
    print(f"wrote {out}  ({len(cues)} cues)")


if __name__ == "__main__":
    main()
