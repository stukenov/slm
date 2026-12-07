#!/usr/bin/env python3
"""Build a HyperFrames word-level transcript.json (correct words + real timing).

Reads the corrected SRT (8 cues, correct text, segment timing) and the raw NeMo
word-timestamps JSON. Within each cue, snaps corrected words to NeMo word starts
when counts match, else spreads char-weighted across the cue window.

Output: [{ "text": w, "start": s, "end": e }, ...]  (the format captions consume)

Usage: build_transcript.py <corrected.srt> <words.json> <out_transcript.json>
"""
import sys, re, json


def to_s(t):
    t = t.strip().replace(".", ",")
    h, m, rest = t.split(":")
    s, ms = rest.split(",")
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000


def parse_srt(p):
    blocks = re.split(r"\n\s*\n", open(p, encoding="utf-8").read().strip())
    cues = []
    for b in blocks:
        lines = [l for l in b.splitlines() if l.strip()]
        tl = next((l for l in lines if "-->" in l), None)
        if not tl:
            continue
        a, c = tl.split("-->")
        txt = " ".join(lines[lines.index(tl) + 1:]).strip()
        cues.append((to_s(a), to_s(c), txt))
    return cues


def main():
    srt, wjson, out = sys.argv[1], sys.argv[2], sys.argv[3]
    nemo = json.load(open(wjson))["words"]
    cues = parse_srt(srt)
    transcript = []
    for st, en, txt in cues:
        words = txt.split()
        if not words:
            continue
        span = max(0.3, en - st)
        anchors = sorted(w["start"] for w in nemo if st - 0.15 <= w["start"] <= en + 0.15)
        n = len(words)
        if len(anchors) == n:
            starts = anchors + [en]
        else:
            weights = [len(w) + 1 for w in words]
            tot = sum(weights)
            acc, starts = 0, []
            for w in weights:
                starts.append(st + span * acc / tot)
                acc += w
            starts.append(en)
        for i, w in enumerate(words):
            s = round(starts[i], 3)
            e = round(max(starts[i + 1], s + 0.12), 3)
            transcript.append({"text": w, "start": s, "end": e})
    json.dump(transcript, open(out, "w"), ensure_ascii=False, indent=2)
    print(f"wrote {out}: {len(transcript)} words, {len(cues)} cues")
    for t in transcript[:8]:
        print(f"  {t['start']:6.2f}-{t['end']:6.2f}  {t['text']}")


if __name__ == "__main__":
    main()
