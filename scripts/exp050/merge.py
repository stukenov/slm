#!/usr/bin/env python3
"""exp050 — merge ASR segments with diarization turns into a speaker-labeled transcript.

Each ASR segment is assigned to the speaker whose diarization turns overlap it most.
Usage: merge.py <asr_json> <diar_json> <out_json> <out_txt>
"""
import sys, json

def overlap(a0, a1, b0, b1):
    return max(0.0, min(a1, b1) - max(a0, b0))

def main():
    asr = json.load(open(sys.argv[1]))
    diar = json.load(open(sys.argv[2]))
    out_json, out_txt = sys.argv[3], sys.argv[4]
    turns = diar.get("turns", [])

    labeled = []
    for s in asr.get("segments", []):
        s0, s1 = s.get("start") or 0.0, s.get("end") or 0.0
        best, best_ov = None, 0.0
        for t in turns:
            ov = overlap(s0, s1, t["start"], t["end"])
            if ov > best_ov:
                best_ov, best = ov, t["speaker"]
        labeled.append({"start": s0, "end": s1, "speaker": best or "SPK?", "text": s.get("text", "").strip()})

    json.dump({"asr_model": asr.get("model"), "diar_model": diar.get("model"),
               "num_speakers": diar.get("num_speakers"), "segments": labeled},
              open(out_json, "w"), ensure_ascii=False, indent=2)

    lines = []
    cur = None
    for s in labeled:
        if not s["text"]:
            continue
        if s["speaker"] != cur:
            lines.append(f"\n[{s['speaker']} @ {s['start']:.1f}s]")
            cur = s["speaker"]
        lines.append(s["text"])
    open(out_txt, "w", encoding="utf-8").write(" ".join(lines).strip() + "\n")
    print(f"[merge] {len(labeled)} segments, {diar.get('num_speakers')} speakers -> {out_txt}")

if __name__ == "__main__":
    main()
