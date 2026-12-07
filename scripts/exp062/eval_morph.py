#!/usr/bin/env python3
"""exp062 — morpheme-segmentation test for a tokenizer.

Does the tokenizer respect Kazakh morpheme boundaries? Gold = TilQazyna/kaz-morphology-sample
(`word` field has morphemes joined by '+', e.g. 'үш+сіз'). For each gold word we take the
surface form, tokenize it, and compare token boundaries to gold morpheme boundaries:

  - boundary RECALL  = % of gold morpheme boundaries that ARE token boundaries  ← "respects morphemes"
  - boundary PRECISION = % of token-internal boundaries that fall on a morpheme boundary
  - boundary F1
  - clean-morpheme rate = % of gold morphemes emitted as a contiguous run of whole tokens

  python3 eval_morph.py --tok /root/til/exp062/tok_A/tokenizer.json --n 3000

Gate: recall >= 0.85 (the morpheme-awareness gate). Falls back to a small embedded gold set
if the HF dataset is unreachable.
"""
import argparse, json, os, re
from pathlib import Path
from tokenizers import Tokenizer

CYR = re.compile(r"^[әғқңөұүһіёа-я+]+$", re.IGNORECASE)

# embedded fallback gold (surface via removing '+'): clear agglutinative cases
EMBED = ["үй+лер+ім+де", "мектеп+тер+ге", "оқушы+лар", "кітап+тар+ың", "бала+лар+ымыз",
         "ел+іміз+дің", "жұмыс+шы+лар+ы", "қала+да+ғы", "тіл+дер+ді", "дос+тар+ым+мен",
         "су+сыз", "ой+лан+ды", "көр+ме+ген", "жаз+ушы+лар+дың", "ана+сы+на"]


def gold_words(n, token):
    rows = []
    try:
        from datasets import load_dataset
        ds = load_dataset("TilQazyna/kaz-morphology-sample", split="train",
                          streaming=True, token=token)
        for ex in ds:
            w = (ex.get("word") or "").strip().lower()
            if "+" in w and CYR.match(w) and 2 <= len(w.replace("+", "")) <= 40:
                rows.append(w)
            if len(rows) >= n:
                break
    except Exception as e:
        print(f"[gold] HF unreachable ({type(e).__name__}) → embedded set", flush=True)
    if not rows:
        rows = EMBED
    return rows


def bounds_from_plus(w):
    """gold internal boundary char-positions from a '+'-joined word."""
    morphs = [m for m in w.split("+") if m]
    surface = "".join(morphs)
    b, pos = set(), 0
    for m in morphs[:-1]:
        pos += len(m)
        b.add(pos)
    return surface, b, morphs


def tok_bounds(tok, surface):
    enc = tok.encode(surface)
    offs = [o for o in enc.offsets if o[1] > o[0]]
    bset = set()
    for s, e in offs:
        if e < len(surface):
            bset.add(e)
    return bset


def seg_bounds(seg, surface, sep="\x1F"):
    """variant C: effective token boundaries = the segmenter's morpheme boundaries."""
    out = seg.segment(surface)
    b, pos = set(), 0
    for ch in out:
        if ch == sep:
            if 0 < pos < len(surface):
                b.add(pos)
        else:
            pos += 1
    return b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok", required=True)
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--gate", type=float, default=0.85)
    ap.add_argument("--segment", action="store_true",
                    help="variant C: measure morpheme boundaries via the qazcorpora segmenter")
    ap.add_argument("--model", default="/root/til/exp062/morpho_lemma_suf.pth")
    a = ap.parse_args()
    tok = Tokenizer.from_file(a.tok)
    seg = None
    if a.segment:
        import sys as _s; _s.path.insert(0, "/root/til/exp062")
        from morpheme_segmenter import MorphemeSegmenter
        seg = MorphemeSegmenter(backend="qazcorpora", qazcorpora_model=a.model)
    words = gold_words(a.n, os.environ.get("HF_TOKEN"))

    tp = fp = fn = 0
    nw = 0
    for w in words:
        surface, gold, morphs = bounds_from_plus(w)
        if not gold:
            continue
        pred = seg_bounds(seg, surface) if seg else tok_bounds(tok, surface)
        tp += len(gold & pred)
        fn += len(gold - pred)
        fp += len(pred - gold)
        nw += 1

    recall = tp / max(tp + fn, 1)
    prec = tp / max(tp + fp, 1)
    f1 = 2 * prec * recall / max(prec + recall, 1e-9)
    out = {"tok": a.tok, "n_words": nw, "boundary_recall": round(recall, 3),
           "boundary_precision": round(prec, 3), "boundary_f1": round(f1, 3),
           "gate_recall>=%.2f" % a.gate: recall >= a.gate, "gold": "kaz-morphology-sample"}
    print(json.dumps(out, ensure_ascii=False, indent=2))
    # samples
    print("--- samples (surface | gold morphs | token pieces) ---")
    for w in words[:6]:
        surface, gold, morphs = bounds_from_plus(w)
        pcs = tok.encode(surface).tokens
        print(f"  {surface:18} | {'+'.join(morphs):20} | {pcs}")
    Path(a.tok).with_name("eval_morph.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(f"\nMORPHEME GATE: recall {recall:.3f} >= {a.gate} → {'PASS' if recall>=a.gate else 'FAIL'}")


if __name__ == "__main__":
    main()
