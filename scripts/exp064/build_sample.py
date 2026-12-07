#!/usr/bin/env python3
"""exp064 — build the tokenizer training sample + held-out real texts.

Fixed char shares (not natural sizes — otherwise Turkish/Russian eat the vocab). Reads parquet
row groups over HTTP (HfFileSystem), never downloads whole files. Per language: the first
--heldout-mb go to heldout/, the rest to sample/. Any document sharing a 13-word n-gram with the
FLORES eval set is dropped. Small sources are repeated at most --max-upsample times.

  python3 build_sample.py --eval /work/outputs/eval --out /work/outputs/sample_v0 --total-mb 1000
"""
import argparse, json, re
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

from langs import ALL

FW2 = "datasets/HuggingFaceFW/fineweb-2/data/{}/train/000_00000.parquet"
# name: (parquet path, text column, share of total chars)
SOURCES = {lang: (FW2.format(lang), "text", 0.07) for lang in
           ["kaz_Cyrl", "tur_Latn", "uzn_Latn", "azj_Latn", "kir_Cyrl",
            "tuk_Latn", "tat_Cyrl", "bak_Cyrl", "uig_Arab"]}
SOURCES |= {
    "crh_Latn": (FW2.format("crh_Latn"), "text", 0.015),
    "azb_Arab": (FW2.format("azb_Arab"), "text", 0.015),
    "rus_Cyrl": (FW2.format("rus_Cyrl"), "text", 0.12),
    "eng_Latn": ("datasets/HuggingFaceFW/fineweb/sample/10BT/000_00000.parquet", "text", 0.12),
    "code": ("datasets/codeparrot/github-code-clean/data/train-00000-of-00880.parquet", "code", 0.10),
}
# alternative shares (run 2): more Turkic + code, less ru/en
CORE9 = ["kaz_Cyrl", "tur_Latn", "uzn_Latn", "azj_Latn", "kir_Cyrl",
         "tuk_Latn", "tat_Cyrl", "bak_Cyrl", "uig_Arab"]
MIXES = {
    "v0": {},
    "v1a": {**{l: 0.08 for l in CORE9}, "crh_Latn": 0.015, "azb_Arab": 0.015,
            "rus_Cyrl": 0.05, "eng_Latn": 0.05, "code": 0.15},
    "v1b": {**{l: 0.075 for l in CORE9}, "crh_Latn": 0.015, "azb_Arab": 0.015,
            "rus_Cyrl": 0.08, "eng_Latn": 0.08, "code": 0.135},
}
NGRAM = 13


def ngrams(text):
    w = text.split()
    return {" ".join(w[i:i + NGRAM]) for i in range(len(w) - NGRAM + 1)}


def docs(fs, path, column):
    pf = pq.ParquetFile(fs.open(path, block_size=8 << 20))
    for g in range(pf.num_row_groups):
        for text in pf.read_row_group(g, columns=[column]).column(column).to_pylist():
            if text:
                yield text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default="/work/outputs/eval")
    ap.add_argument("--out", default="/work/outputs/sample_v0")
    ap.add_argument("--total-mb", type=float, default=1000)
    ap.add_argument("--heldout-mb", type=float, default=1)
    ap.add_argument("--max-upsample", type=int, default=4)
    ap.add_argument("--mix", choices=MIXES, default="v0")
    a = ap.parse_args()
    shares = {name: MIXES[a.mix].get(name, share) for name, (_, _, share) in SOURCES.items()}
    assert abs(sum(shares.values()) - 1) < 1e-9, sum(shares.values())

    banned = set()
    for lang in ALL:
        for line in (Path(a.eval) / f"{lang}.txt").read_text().splitlines():
            banned |= ngrams(line)
    out = Path(a.out)
    (out / "sample").mkdir(parents=True, exist_ok=True)
    (out / "heldout").mkdir(parents=True, exist_ok=True)

    fs = HfFileSystem()
    report = {}
    for name, (path, column, _) in SOURCES.items():
        target = int(shares[name] * a.total_mb * 1e6)
        held_target = int(a.heldout_mb * 1e6) if name != "code" else 0
        kept, dropped, held = [], 0, 0
        with open(out / "heldout" / f"{name}.txt", "w") as hf:
            size = 0
            for text in docs(fs, path, column):
                text = re.sub(r"\n{3,}", "\n\n", text).strip()
                if ngrams(text) & banned:
                    dropped += 1
                    continue
                if held < held_target:
                    hf.write(text + "\n")
                    held += len(text)
                    continue
                kept.append(text)
                size += len(text)
                if size >= target:
                    break
        repeats = 1
        while size * repeats < target and repeats < a.max_upsample:
            repeats += 1
        with open(out / "sample" / f"{name}.txt", "w") as f:
            for _ in range(repeats):
                for text in kept:
                    f.write(text + "\n")
        report[name] = {"target_chars": target, "unique_chars": size, "repeats": repeats,
                        "docs": len(kept), "dropped_flores_overlap": dropped, "heldout_chars": held}
        print(name, report[name], flush=True)
    (out / "report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
