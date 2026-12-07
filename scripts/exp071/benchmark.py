"""Ablate the three hand-authored SozUZ v3 changes on pinned evaluation texts."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import yaml
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from scripts.exp066.benchmark import _digitaluz_cyrillic, _flores
from slm.uzbek_tokenizer import APOSTROPHES, build_uzbek_bpe, load_uzbek_bpe

ORTHOGRAPHY_FEATURES = {"leading_space", "reformed_latin", "lexicon_extension"}


def _paired_reform(text: str, letters: dict[str, str]) -> str:
    pattern = rf"[og][{re.escape(APOSTROPHES)}]|sh|ch"

    def match_letter(match: re.Match) -> str:
        form = match[0]
        canonical = form.lower()
        if canonical[1] in APOSTROPHES:
            canonical = canonical[0] + "'"
        rendered = letters[canonical]
        return rendered.upper() if form[0].isupper() else rendered

    return re.sub(pattern, match_letter, text, flags=re.IGNORECASE)


def _external_rows(config: dict) -> list[tuple[str, int]]:
    with urlopen(config["url"], timeout=30) as response:
        content = response.read()
    if hashlib.sha256(content).hexdigest() != config["sha256"]:
        raise ValueError("External morphology checksum mismatch")
    pairs = set()
    for row in csv.DictReader(content.decode("utf-8-sig").splitlines()):
        word, stem, ending = (row[name].strip() for name in ("word", "lemma", "ending"))
        if stem and ending and word == stem + ending and not any(ch.isspace() for ch in word):
            pairs.add((word, len(stem)))
    if not pairs:
        raise ValueError("External morphology dataset has no aligned stem/ending entries")
    return sorted(pairs)


def _stats(tokenizer: Tokenizer, lines: list[str]) -> dict:
    result = tokenizer.encode_batch(lines, add_special_tokens=False)
    ids = [row.ids for row in result]
    restored = tokenizer.decode_batch(ids, skip_special_tokens=False)
    total = sum(map(len, ids))
    return {
        "lines": len(lines),
        "words": sum(len(line.split()) for line in lines),
        "tokens": total,
        "tokens_per_word": total / sum(len(line.split()) for line in lines),
        "standalone_spaces": sum(row.tokens.count(" ") for row in result),
        "roundtrip_mismatches": sum(left != right for left, right in zip(lines, restored)),
    }


def _boundaries(tokenizer: Tokenizer, annotation: list[tuple[str, int]]) -> dict:
    encoded = tokenizer.encode_batch([word for word, _ in annotation], add_special_tokens=False)
    hits = sum(
        boundary in {end for _, end in word.offsets[:-1]}
        and not any(start < boundary < end for start, end in word.offsets)
        for (_, boundary), word in zip(annotation, encoded)
    )
    return {"matches": hits, "annotated_boundaries": len(annotation)}


def main() -> None:
    """Compile successive variants and evaluate identical text for every tokenizer."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--grammar", type=Path, required=True)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    grammar = yaml.safe_load(args.grammar.read_text(encoding="utf-8"))
    latin = _flores(config["paired_latin"], args.archive)
    letters = grammar["reformed_latin"]["letters"]
    samples = {
        "latin": latin,
        "reformed_parallel": [_paired_reform(text, letters) for text in latin],
        "cyrillic": _digitaluz_cyrillic(config["cyrillic"]),
    }
    gold = _external_rows(config["external_boundary"])

    def evaluate(tokenizer: Tokenizer) -> dict:
        return {
            "vocab_size": tokenizer.get_vocab_size(),
            "text": {script: _stats(tokenizer, texts) for script, texts in samples.items()},
            "external_latin_stem_ending_boundary": _boundaries(tokenizer, gold),
        }

    variants = {}
    hashes = {}
    with TemporaryDirectory() as temp:
        for name, features in config["variants"].items():
            subset = {key: value for key, value in grammar.items() if key not in ORTHOGRAPHY_FEATURES - set(features)}
            target = Path(temp) / name
            target.mkdir()
            source = target / "grammar.yaml"
            source.write_text(yaml.safe_dump(subset, allow_unicode=True, sort_keys=False), encoding="utf-8")
            build_uzbek_bpe(source, target)
            hashes[name] = hashlib.sha256((target / "bpe.json").read_bytes()).hexdigest()
            variants[name] = evaluate(load_uzbek_bpe(target))

    baselines = {}
    for name, spec in config["baselines"].items():
        file = hf_hub_download(spec["repo"], "tokenizer.json", revision=spec["revision"])
        baselines[name] = evaluate(Tokenizer.from_file(file))
    result = {
        "experiment_name": config["experiment_name"],
        "variant_bpe_sha256": hashes,
        "variants": variants,
        "baselines": baselines,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for group in (variants, baselines):
        for name, metrics in group.items():
            scores = {script: round(row["tokens_per_word"], 3) for script, row in metrics["text"].items()}
            print(name, metrics["vocab_size"], scores, metrics["external_latin_stem_ending_boundary"], flush=True)


if __name__ == "__main__":
    main()
