#!/usr/bin/env python3
"""exp063 — build HF audiofolder release from the Google-Drive "AUDIO CORPUS".

Source tree (downloaded via rclone to --src):

    AUDIO CORPUS/
      kitap_full_dataset/<book>/NN_chapter.mp3      <- audio
      shalqar_dataset_final/.../NN.mp3              <- audio
      transcriptions/
        kitap_full_dataset/<book>/NN_chapter.txt    <- transcript (mirrors audio path)
        shalqar_dataset_final/.../NN.txt

Pairing is by PATH MIRROR: audio at  <SRC>/<audio_rel>.mp3  pairs with
transcript at  <SRC>/transcriptions/<audio_rel>.txt .

Output (HF `audiofolder` layout, written to --out):

    metadata.jsonl                # one row per (audio, transcript) pair
    data/<audio_rel>.mp3          # hardlink to the source mp3 (free, same FS)

metadata.jsonl columns: file_name, transcription, source, book, chapter, duration_s

Audio is hardlinked (os.link) so the source tree is preserved and no bytes are
copied. Run on the same filesystem as --src.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

AUDIO_DIRS = ["kitap_full_dataset", "minber_audio", "shalqar_dataset_final"]
TRANSCRIPT_DIR = "transcriptions"
SOURCE_LABEL = {
    "kitap_full_dataset": "kitap",
    "minber_audio": "minber",
    "shalqar_dataset_final": "shalqar",
}


def ffprobe_duration(path: Path) -> float | None:
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
            capture_output=True, text=True, timeout=60,
        )
        val = out.stdout.strip()
        return round(float(val), 3) if val else None
    except Exception:
        return None


def read_transcript(path: Path) -> str | None:
    if not path.is_file():
        return None
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except Exception:
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True,
                    help="path to the 'AUDIO CORPUS' directory")
    ap.add_argument("--out", required=True,
                    help="output release dir (gets metadata.jsonl + data/)")
    ap.add_argument("--no-duration", action="store_true",
                    help="skip ffprobe duration probing")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    src = Path(args.src).resolve()
    out = Path(args.out).resolve()
    if not src.is_dir():
        print(f"ERR: src not found: {src}", file=sys.stderr)
        return 2
    (out / "data").mkdir(parents=True, exist_ok=True)

    # collect all audio files
    audio: list[Path] = []
    for d in AUDIO_DIRS:
        base = src / d
        if base.is_dir():
            audio.extend(sorted(base.rglob("*.mp3")))
    print(f"found {len(audio)} mp3 under {AUDIO_DIRS}")

    rows = []
    missing_tx = 0
    for ap_path in audio:
        rel = ap_path.relative_to(src)                       # kitap_full_dataset/<book>/NN.mp3
        tx_path = src / TRANSCRIPT_DIR / rel.with_suffix(".txt")
        text = read_transcript(tx_path)
        if text is None or not text:
            missing_tx += 1
            continue
        top = rel.parts[0]
        book = rel.parts[1] if len(rel.parts) > 2 else "(root)"
        rows.append({
            "audio_src": ap_path,
            "file_name": str(Path("data") / rel),
            "transcription": text,
            "source": SOURCE_LABEL.get(top, top),
            "book": book.replace("_", " ").strip(),
            "chapter": ap_path.stem.replace("_", " ").strip(),
        })

    print(f"paired: {len(rows)}   missing transcript: {missing_tx}")

    # durations (parallel ffprobe)
    if not args.no_duration:
        print("probing durations ...")
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            durs = list(ex.map(lambda r: ffprobe_duration(r["audio_src"]), rows))
        for r, d in zip(rows, durs):
            r["duration_s"] = d
    else:
        for r in rows:
            r["duration_s"] = None

    # hardlink audio into data/ and write metadata.jsonl
    meta_path = out / "metadata.jsonl"
    n_link = 0
    with meta_path.open("w", encoding="utf-8") as fh:
        for r in rows:
            dst = out / r["file_name"]
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists():
                try:
                    os.link(r["audio_src"], dst)
                    n_link += 1
                except OSError:
                    # cross-device or other -> fall back to copy
                    import shutil
                    shutil.copy2(r["audio_src"], dst)
                    n_link += 1
            rec = {k: r[k] for k in
                   ("file_name", "transcription", "source", "book", "chapter", "duration_s")}
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    total_s = sum(r["duration_s"] or 0 for r in rows)
    print(f"staged {n_link} audio files -> {out/'data'}")
    print(f"wrote {meta_path}  ({len(rows)} rows)")
    print(f"total audio: {total_s/3600:.1f} h   sources: "
          + ", ".join(sorted({r['source'] for r in rows})))
    # per-source breakdown
    from collections import Counter
    c = Counter(r["source"] for r in rows)
    for k, v in c.most_common():
        print(f"  {k}: {v} clips")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
