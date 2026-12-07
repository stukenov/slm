#!/usr/bin/env python3
"""exp063 — generate a polished HF dataset card (README.md) from metadata.jsonl.

Computes real stats (clips, hours, per-source hours, top works, avg clip length)
and writes a bilingual (kk/en) gated Kazakh-speech dataset card with explicit
provenance / copyright note.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

REPO = "TilQazyna/Til-Audio-Corpus-KK-v1"

SRC_DESC = {
    "kitap": "Көркем әдебиет аудиокітаптары — Kazakh-literature audiobooks "
             "(Abai Joly / M. Auezov, dastans, folk tales, poetry, …)",
    "shalqar": "«Шалқар» жинағы — Shalqar collection (kü/recitation, named reciters)",
    "minber": "«Мінбер» уағыздары — minbar sermons / lectures",
}


def hms(seconds: float) -> str:
    s = int(seconds)
    return f"{s//3600}h {s%3600//60}m"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", required=True, help="release dir with metadata.jsonl")
    args = ap.parse_args()
    rel = Path(args.release)
    rows = [json.loads(l) for l in (rel / "metadata.jsonl").read_text("utf-8").splitlines() if l.strip()]

    n = len(rows)
    total_s = sum(r.get("duration_s") or 0 for r in rows)
    chars = sum(len(r["transcription"]) for r in rows)
    words = sum(len(r["transcription"].split()) for r in rows)
    avg_s = total_s / n if n else 0

    by_src_n = Counter(r["source"] for r in rows)
    by_src_h = defaultdict(float)
    work_h = defaultdict(float)
    work_n = Counter()
    for r in rows:
        d = r.get("duration_s") or 0
        by_src_h[r["source"]] += d
        key = (r["source"], r["book"])
        work_h[key] += d
        work_n[key] += 1
    works = sorted(work_h, key=work_h.get, reverse=True)

    size_cat = "n<1K" if n < 1000 else "1K<n<10K" if n < 10000 else "10K<n<100K"

    src_rows = "\n".join(
        f"| `{s}` | {by_src_n[s]:,} | {by_src_h[s]/3600:.1f} | {SRC_DESC.get(s, '')} |"
        for s in sorted(by_src_n)
    )
    top_rows = "\n".join(
        f"| {w[1]} | `{w[0]}` | {work_n[w]} | {work_h[w]/3600:.1f} |"
        for w in works[:15]
    )

    card = f"""---
language:
- kk
license: other
license_name: source-available-gated
license_link: LICENSE
pretty_name: "Til Audio Corpus — Kazakh (Til-Audio-Corpus-KK)"
task_categories:
- automatic-speech-recognition
- text-to-speech
tags:
- kazakh
- kk
- speech
- audio
- audiobook
- sermon
- asr
- tts
- tilqazyna
size_categories:
- {size_cat}
extra_gated_prompt: >-
  This corpus contains narrations of third-party Kazakh works and is provided
  for research only, with no blanket redistribution license. By requesting
  access you agree to use it for non-commercial Kazakh speech-technology
  research and not to redistribute the audio.
extra_gated_fields:
  Name: text
  Affiliation: text
  Intended use: text
  I agree to use this dataset for research only: checkbox
---

# Til Audio Corpus — Kazakh 🇰🇿
### Тіл аудиокорпусы (қазақша)

A **{total_s/3600:.0f}-hour** Kazakh speech corpus of **narrated audio paired with
transcripts**: literature audiobooks, the *Shalqar* collection, and *minbar*
sermons. Each row = one chapter/segment (`mp3` + full Kazakh transcript).

Published by **[TilQazyna](https://huggingface.co/TilQazyna)** as part of the
**Til** foundation-model program for Kazakh.

> ⚠️ **Gated, manual approval. Source-available, not openly licensed** — see
> *Provenance & licensing* below.

## 📊 Overview / Шолу

| | |
|---|---|
| **Total audio** | **{total_s/3600:.1f} hours** ({hms(total_s)}) |
| **Clips** (audio+text pairs) | **{n:,}** |
| **Distinct works** | {len(work_h):,} |
| **Avg clip length** | {avg_s:.0f} s (~{avg_s/60:.1f} min) |
| **Transcript size** | {words:,} words · {chars:,} chars |
| **Language** | Kazakh (`kk`, Cyrillic) |
| **Audio** | MP3 |
| **On-disk size** | ~64 GB |

### By source / Дереккөз бойынша

| source | clips | hours | description |
|---|---|---|---|
{src_rows}

### Largest works / Ең үлкен туындылар

| work | source | clips | hours |
|---|---|---|---|
{top_rows}

## 🗂 Format / Құрылым

Hugging Face `audiofolder` layout:

```
metadata.jsonl                      # one JSON row per clip
data/<source>/<work>/<chapter>.mp3  # audio
```

`metadata.jsonl` fields:

| field | type | description |
|---|---|---|
| `file_name` | string | relative path to the mp3 (`data/...`) |
| `transcription` | string | full Kazakh transcript of the clip |
| `source` | string | `kitap` · `shalqar` · `minber` |
| `book` | string | work / book / story title |
| `chapter` | string | chapter / segment title |
| `duration_s` | float | audio duration in seconds (ffprobe) |

## 🚀 Usage / Қолдану

```python
from datasets import load_dataset

# request access first (gated); then authenticate with `hf auth login`
ds = load_dataset("{REPO}", split="train")
print(ds[0]["transcription"])
print(ds[0]["duration_s"], "s", "/", ds[0]["source"])
ds[0]["audio"]   # decoded waveform (needs `torchcodec` with datasets>=4)
```

Transcript-only (no audio backend needed):

```python
ds = load_dataset("{REPO}", split="train").remove_columns("audio")
```

## 🎯 Intended use

Research on **Kazakh ASR / TTS / speech representation**: long-form read-speech
acoustic modelling, audiobook alignment, TTS voice data, pre-training for
speech encoders. Pairs with the rest of the **Til** program.

## ⚠️ Limitations

- **Long-form clips** (chapter-level, avg ~{avg_s/60:.0f} min) — not utterance-segmented;
  segment/force-align before frame-level ASR training.
- Transcripts are **chapter-level text**, no word/phoneme timestamps.
- `minber` filenames are machine-scraped (noisy stems); content/pairing is intact.
- Single narrator per work in most cases → limited speaker diversity within a work.
- Light normalization only; expect occasional ASR-style transcript noise.

## 📜 Provenance & licensing

**Source-available, gated, manual-approval.** Recordings are narrations of
third-party Kazakh works (e.g. M. Auezov's *Abai Joly*, folk tales/dastans, the
*Shalqar* collection, *minbar* sermons), aggregated for Kazakh speech-technology
research. **No blanket redistribution license is granted.** Access is gated and
approved manually; intended for **non-commercial research**. Rights holders may
request removal of any clip via a repository discussion.

## 📚 Citation

```bibtex
@misc{{tilqazyna_audio_corpus_kk_2026,
  title  = {{Til Audio Corpus (Kazakh)}},
  author = {{TilQazyna}},
  year   = {{2026}},
  url    = {{https://huggingface.co/datasets/{REPO}}}
}}
```
"""
    (rel / "README.md").write_text(card, encoding="utf-8")
    print(f"wrote {rel/'README.md'}  ({n} clips, {total_s/3600:.1f} h, {len(work_h)} works)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
