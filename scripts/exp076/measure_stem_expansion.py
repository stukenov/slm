"""Compare added Uzbek stems with the same expected boundaries for both bundles."""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path

import yaml

from scripts.exp076.inspect_words import _key
from slm.uzbek_tokenizer import UzbekMorphology, load_uzbek_bpe


def _grammar(bundle: Path) -> dict:
    return yaml.safe_load((bundle / "grammar.yaml").read_text(encoding="utf-8"))


def _occurrences(counts: Path, candidate: UzbekMorphology, added: set[str], limit: int) -> dict:
    groups = defaultdict(list)
    alternations = {surface: lemma for lemma, surface in candidate.possessive_stems.items()}
    with gzip.open(counts, "rt", encoding="utf-8") as source:
        for row in islice(source, limit):
            surface, number = row.rstrip("\n").rsplit("\t", 1)
            script, _ = _key(surface, candidate)
            if script not in {"latin", "cyrillic"}:
                continue
            head, *suffixes = candidate.segment(surface)
            _, key = _key(head, candidate)
            lemma = alternations.get(key, key)
            if lemma in added:
                groups[script].append((surface, head, lemma, int(number), bool(suffixes)))
    return groups


def _measure(tokenizer, words: list[tuple], prefix: str) -> dict:
    texts = [prefix + entry[0] for entry in words]
    encoded = tokenizer.encode_batch(texts, add_special_tokens=False)
    decoded = tokenizer.decode_batch([item.ids for item in encoded], skip_special_tokens=False)
    results = Counter(word_types=len(words))
    for (word, head, _, number, inflected), code, reconstructed in zip(words, encoded, decoded):
        end = len(prefix) + len(head)
        results["occurrences"] += number
        results["occurrence_tokens"] += number * len(code.ids)
        results["whole_stem_occurrences"] += number * any(
            token_end == end and token_start <= len(prefix) for token_start, token_end in code.offsets
        )
        if inflected:
            results["inflected_occurrences"] += number
            results["boundary_occurrences"] += number * any(token_end == end for _, token_end in code.offsets[:-1])
        if prefix + word != reconstructed:
            results["mismatches"] += 1
    return dict(results)


def _audit(tokenizer, rows: list[dict]) -> list[dict]:
    texts = [" " + row["form"] for row in rows]
    encodings = tokenizer.encode_batch(texts, add_special_tokens=False)
    return [
        {
            "form": row["form"],
            "expected": row["expected"],
            "tokens": [token.removeprefix(" ") for token in code.tokens if token != " "],
        }
        for row, code in zip(rows, encodings)
    ]


def main() -> None:
    """Check the vocabulary prefix, curated examples and Digitaluz frequency coverage."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--counts", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    old = UzbekMorphology(_grammar(args.reference))
    new = UzbekMorphology(_grammar(args.candidate))
    added = set(new.stems) - set(old.stems)
    bundles = {"published_42k": args.reference, "expanded": args.candidate}
    tokenizers = {name: load_uzbek_bpe(path) for name, path in bundles.items()}
    vocab = tokenizers["published_42k"].get_vocab()
    preserved = sum(tokenizers["expanded"].token_to_id(token) == token_id for token, token_id in vocab.items())
    merges = (args.candidate / "merges.txt").read_bytes().startswith((args.reference / "merges.txt").read_bytes())
    if preserved != len(vocab) or not merges:
        raise ValueError("The expanded vocabulary has changed existing token IDs or BPE ranks")
    rows = json.loads(args.audit.read_text(encoding="utf-8"))["manual_review"]["word_form_checks"]
    forms = {
        name: _audit(tokenizer, rows)
        for name, tokenizer in tokenizers.items()
    }
    groups = _occurrences(args.counts, new, added, config["frequency_word_types"])
    totals = Counter()
    for group in groups.values():
        for _, _, lemma, weight, _ in group:
            totals[lemma] += weight
    output = {
        "experiment_name": config["experiment_name"],
        "dataset_revision": config["dataset_revision"],
        "frequency_word_types": config["frequency_word_types"],
        "new_lexical_stems": len(added),
        "published_ids_preserved": preserved,
        "published_merges_preserved": merges,
        "observed_new_stems": sorted(totals),
        "stem_occurrence_examples": totals.most_common(30),
        "paired_corpus_measurement": {
            name: {
                script: {label: _measure(tokenizer, words, prefix) for label, prefix in {"isolated": "", "after_space": " "}.items()}
                for script, words in groups.items()
            }
            for name, tokenizer in tokenizers.items()
        },
        "manual_audit": {
            name: {
                "exact": sum(row["tokens"] == row["expected"] for row in report),
                "total": len(report),
                "rows": report,
            }
            for name, report in forms.items()
        },
    }
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"New stems: {len(added)}; observed in frequency list: {len(totals)}; earlier IDs: {preserved}")


if __name__ == "__main__":
    main()
