#!/usr/bin/env python3
"""exp056 — lightweight Kazakh morphological pre-segmenter (heuristic v0).

Greedy longest-suffix stripping over a curated Kazakh affix inventory. Inserts
morpheme boundaries so BPE can learn morpheme-aligned merges. This is a v0 proxy;
production target is a deterministic FST (apertium-kaz / own) per the exp056 config.

Imperfect by design (will sometimes over-segment); used for the morpho ablation
to measure whether morpheme pre-splitting lowers KK token-per-word fertility.
"""
import re

# Ordered (longest first) inventory: plural, possessive, case, verbal/derivational.
_SUFFIXES = [
    # possessive (longest first)
    "ымыз", "іміз", "ыңыз", "іңіз", "мыз", "міз", "ңыз", "ңіз",
    "ым", "ім", "ың", "ің", "сы", "сі",
    # plural
    "лар", "лер", "дар", "дер", "тар", "тер",
    # case — genitive/ablative/dative/locative/accusative/instrumental
    "ның", "нің", "дың", "дің", "тың", "тің",
    "нан", "нен", "дан", "ден", "тан", "тен",
    "нда", "нде", "ында", "інде",
    "ға", "ге", "қа", "ке", "на", "не",
    "ны", "ні", "ды", "ді", "ты", "ті",
    "да", "де", "та", "те",
    "мен", "бен", "пен",
    # verbal / derivational
    "ған", "ген", "қан", "кен",
    "дық", "дік", "тық", "тік", "лық", "лік",
    "дай", "дей", "тай", "тей",
    "сыз", "сіз", "ушы", "уші", "шы", "ші",
    "ма", "ме", "ба", "бе", "па", "пе",
    "лы", "лі", "ды", "ді",
]
_SUFFIXES = sorted(set(_SUFFIXES), key=len, reverse=True)
_KK_WORD = re.compile(r"[а-яёәғқңөұүһі]+", re.IGNORECASE)


def segment(word):
    """Return list of morphs [stem, suf, suf, ...] (best-effort)."""
    w = word
    morphs = []
    guard = 0
    while len(w) > 3 and guard < 6:
        for s in _SUFFIXES:
            if w.endswith(s) and len(w) - len(s) >= 2:
                morphs.append(s)
                w = w[: -len(s)]
                break
        else:
            break
        guard += 1
    return [w] + morphs[::-1]


def morpho_line(line):
    """Replace each KK word with its space-joined morphemes (for BPE pre-split)."""
    return _KK_WORD.sub(lambda m: " ".join(segment(m.group(0))), line)


if __name__ == "__main__":
    for w in ["кітаптарымыздан", "бармағандықтан", "мектептердегі", "достарыма"]:
        print(w, "→", " + ".join(segment(w)))
