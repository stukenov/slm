#!/usr/bin/env python3
"""exp055 — clean + SENTENCE-LEVEL salvage + exact dedup over collected raw shards.

Directive: kk data is scarce → do NOT drop whole documents. Split into sentences,
drop only bad sentences, keep the doc if >= min_good_sents survive. Conservative
thresholds. Exact normalized-hash dedup (global). Near-dup minhash is a heavier
follow-up (repo's scripts/data/minhash_dedup.py). GEC normalization (exp055 config
`gec_clean`) is a separate optional pass, not applied here.

  python3 clean_salvage.py --in /root/til/exp053_kk_raw --out /root/til/exp055_clean/kk
"""
import argparse, gzip, hashlib, json, re, sys
from pathlib import Path

SENT_SPLIT = re.compile(r"(?<=[\.\!\?…\n])\s+")
LETTER = re.compile(r"[а-яёa-zәғқңөұүһі]", re.IGNORECASE)


def sentences(text):
    return [s.strip() for s in SENT_SPLIT.split(text.replace("\r", " ")) if s.strip()]


def good_sentence(s, min_chars, max_symbol_ratio):
    n = len(s)
    if n < min_chars or not LETTER.search(s):
        return False
    letters = sum(c.isalpha() for c in s)
    if letters / n < (1.0 - max_symbol_ratio):     # too much punctuation/markup
        return False
    words = s.split()
    if len(words) < 2:
        return False
    if len(words) > 6 and len(set(words)) / len(words) < 0.4:   # repetition spam
        return False
    return True


def salvage(text, min_chars, max_symbol_ratio, min_good):
    keep = [s for s in sentences(text) if good_sentence(s, min_chars, max_symbol_ratio)]
    return " ".join(keep) if len(keep) >= min_good else None


def norm_key(t):
    return hashlib.sha1(re.sub(r"\s+", " ", t.lower()).strip().encode("utf-8")).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-sent-chars", type=int, default=15)
    ap.add_argument("--max-symbol-ratio", type=float, default=0.5)
    ap.add_argument("--min-good-sents", type=int, default=1)   # salvage: keep doc if >=1 good sentence
    args = ap.parse_args()

    inp, out = Path(args.inp), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    seen = set()
    stats = {}
    for shard in sorted(inp.glob("*/*.jsonl.gz")):
        block = shard.parent.name
        odir = out / block
        odir.mkdir(parents=True, exist_ok=True)
        st = stats.setdefault(block, {"in": 0, "kept": 0, "dup": 0, "empty": 0, "chars": 0})
        with gzip.open(shard, "rt", encoding="utf-8") as r, \
             gzip.open(odir / shard.name, "wt", encoding="utf-8") as w:
            for line in r:
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                st["in"] += 1
                cleaned = salvage(d.get("text", ""), args.min_sent_chars,
                                  args.max_symbol_ratio, args.min_good_sents)
                if not cleaned:
                    st["empty"] += 1
                    continue
                k = norm_key(cleaned)
                if k in seen:
                    st["dup"] += 1
                    continue
                seen.add(k)
                d["text_clean"] = cleaned   # original d["text"] retained alongside
                w.write(json.dumps(d, ensure_ascii=False) + "\n")
                st["kept"] += 1
                st["chars"] += len(cleaned)
        print(f"[{block}] {shard.name}: in={st['in']:,} kept={st['kept']:,} "
              f"dup={st['dup']:,} empty={st['empty']:,}", flush=True)

    print("\n=== exp055 clean+salvage+dedup summary ===")
    for b, s in stats.items():
        print(f"  {b:<10} in={s['in']:>11,} kept={s['kept']:>11,} ({s['kept']/max(s['in'],1):.0%}) "
              f"dup={s['dup']:>10,} empty={s['empty']:>10,}  {s['chars']/1e9:.2f} Gchar")


if __name__ == "__main__":
    main()
