"""Produce frequency evidence for manual ordering; never edit the tokenizer grammar."""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path

import yaml

from slm.uzbek_tokenizer import CANONICAL, LATIN_WORD, UzbekMorphology, load_uzbek_bpe


def _key(surface: str, parser: UzbekMorphology) -> tuple[str, str]:
    lower = surface.lower()
    if parser.cyrillic and lower and all(letter in parser.cyrillic.letters for letter in lower):
        return "cyrillic", parser.cyrillic.lookup(lower)[0]
    reformed = parser.reformed.lookup(surface) if parser.reformed else None
    if reformed and set(reformed[0]) <= LATIN_WORD:
        return "reformed", reformed[0]
    latin = surface.translate(CANONICAL)
    return ("latin", latin) if set(latin) <= LATIN_WORD else ("other", surface)


def main() -> None:
    """Read exact corpus frequencies and emit a small review queue and observed counts."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--counts", type=Path, required=True)
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=150000)
    args = ap.parse_args()
    grammar = yaml.safe_load((args.bundle / "grammar.yaml").read_text(encoding="utf-8"))
    parser = UzbekMorphology(grammar)
    tokenizer = load_uzbek_bpe(args.bundle)
    roots = defaultdict(Counter)
    suffixes = defaultdict(Counter)
    unknown = defaultdict(Counter)
    waste = defaultdict(Counter)
    examples = defaultdict(dict)
    counts = Counter()
    token_counts = Counter()
    failed_roundtrips = Counter()
    with gzip.open(args.counts, "rt", encoding="utf-8") as handle:
        rows = [line.rstrip("\n").rsplit("\t", 1) for line in islice(handle, args.limit)]
    encoded = tokenizer.encode_batch([row[0] for row in rows], add_special_tokens=False)
    decoded = tokenizer.decode_batch([word.ids for word in encoded], skip_special_tokens=False)
    inverse_alternations = {surface: base for base, surface in parser.possessive_stems.items()}
    for (word, raw_count), encoded_word, reconstruction in zip(rows, encoded, decoded):
        script, _ = _key(word, parser)
        if script == "other":
            continue
        count = int(raw_count)
        counts[script] += count
        token_counts[script] += count * len(encoded_word.ids)
        if reconstruction != word:
            failed_roundtrips[script] += count
        head, *tail = parser.segment(word)
        _, head_key = _key(head, parser)
        canonical = inverse_alternations.get(head_key, head_key)
        if canonical in parser.stems or canonical in parser.fixed:
            roots[script][canonical] += count
        else:
            unknown[script][canonical] += count
            left = len(head)
            stem_pieces = sum(start < left for start, _ in encoded_word.offsets)
            if stem_pieces > 1:
                waste[script][canonical] += count * (stem_pieces - 1)
                examples[script].setdefault(canonical, (word, encoded_word.tokens))
        for part in tail:
            _, form = _key(part, parser)
            suffixes[script][form] += count
    result = {
        "word_types_read": len(rows),
        "classified_occurrences": counts,
        "weighted_isolated_tokens_per_word": {script: token_counts[script] / value for script, value in counts.items()},
        "weighted_roundtrip_failures": failed_roundtrips,
        "known_root_frequency": {script: c.most_common(120) for script, c in roots.items()},
        "segmented_suffix_frequency": {script: c.most_common(100) for script, c in suffixes.items()},
        "unlisted_root_queue": {
            script: [
                {
                    "key": word,
                    "observed_count": unknown[script][word],
                    "extra_stem_tokens": number,
                    "example": examples[script][word],
                }
                for word, number in data.most_common(120)
            ]
            for script, data in waste.items()
        },
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
