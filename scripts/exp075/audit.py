"""Measure the SozUZ runtime, gold stem boundaries, and exact decoding."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import tokenizers
import yaml
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from scripts.exp066.benchmark import _digitaluz_cyrillic, _flores
from scripts.exp071.benchmark import _external_rows, _paired_reform
from slm.uzbek_tokenizer import build_uzbek_bpe, load_uzbek_bpe


def _sample_metrics(tokenizer: Tokenizer, lines: list[str], rounds: int) -> tuple[list[list[int]], dict]:
    times = []
    for _ in range(rounds):
        start = perf_counter()
        encoded = tokenizer.encode_batch(lines, add_special_tokens=False)
        times.append(perf_counter() - start)
    ids = [entry.ids for entry in encoded]
    decoded = tokenizer.decode_batch(ids, skip_special_tokens=False)
    count = sum(map(len, ids))
    text_bytes = sum(len(line.encode("utf-8")) for line in lines)
    item_ids = {token for row in ids for token in row}
    return ids, {
        "lines": len(lines),
        "text_bytes": text_bytes,
        "tokens": count,
        "tokens_per_word": count / sum(len(line.split()) for line in lines),
        "distinct_ids": len(item_ids),
        "exact_roundtrips": sum(a == b for a, b in zip(lines, decoded)),
        "cold_seconds": times[0],
        "warm_median_seconds": median(times[1:]),
        "warm_input_mib_per_second": text_bytes / 2**20 / median(times[1:]),
    }


def _gold_metrics(tokenizer: Tokenizer, items: list[tuple[str, int]]) -> dict:
    ranges = tokenizer.encode_batch([word for word, _ in items], add_special_tokens=False)
    has_boundary = whole_stem = 0
    for (_, end), code in zip(items, ranges):
        if any(left < end < right for left, right in code.offsets):
            continue
        has_boundary += any(right == end for _, right in code.offsets[:-1])
        whole_stem += (0, end) in code.offsets
    return {"items": len(items), "correct_boundary": has_boundary, "whole_stem": whole_stem}


def main() -> None:
    """Compile the audited artifacts and write the observed metrics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--grammar", required=True, type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    grammar = yaml.safe_load(args.grammar.read_text(encoding="utf-8"))
    latin = _flores(config["latin"], args.archive)
    samples = {
        "latin": latin,
        "cyrillic": _digitaluz_cyrillic(config["cyrillic"]),
        "reformed_parallel": [_paired_reform(text, grammar["reformed_latin"]["letters"]) for text in latin],
    }
    gold = _external_rows(config["external_boundary"])

    with TemporaryDirectory() as scratch:
        output = Path(scratch)
        build_uzbek_bpe(args.grammar, output / "current")
        v3 = output / "current"
        old_grammar = {
            k: v for k, v in grammar.items() if k not in {"leading_space", "reformed_latin", "lexicon_extension"}
        }
        old = output / "old.yaml"
        old.write_text(yaml.safe_dump(old_grammar, sort_keys=False, allow_unicode=True), encoding="utf-8")
        build_uzbek_bpe(old, output / "old")

        compared = {
            "SozUZ 38K": load_uzbek_bpe(v3),
            "SozUZ 38K without grammar": Tokenizer.from_file(str(v3 / "bpe.json")),
            "SozUZ 10K": load_uzbek_bpe(output / "old"),
        }
        for row in config["baselines"]:
            file = hf_hub_download(row["repo"], "tokenizer.json", revision=row["revision"])
            compared[row["name"]] = Tokenizer.from_file(file)
        summary = {}
        encode_results = {}
        for name, tokenizer in compared.items():
            encode_results[name] = {}
            text = {}
            for script, lines in samples.items():
                ids, metrics = _sample_metrics(tokenizer, lines, config["encoding_rounds"])
                encode_results[name][script] = ids
                text[script] = metrics
            summary[name] = {
                "vocab": tokenizer.get_vocab_size(),
                "text": text,
                "external_stems": _gold_metrics(tokenizer, gold),
            }
        full = encode_results["SozUZ 38K"]
        core = encode_results["SozUZ 38K without grammar"]
        result = {
            "experiment_name": config["experiment_name"],
            "runtime": {
                "python": platform.python_version(),
                "platform": platform.machine(),
                "tokenizers": tokenizers.__version__,
                "tokenizers_parallelism": os.environ.get("TOKENIZERS_PARALLELISM"),
                "rounds": config["encoding_rounds"],
            },
            "bpe_sha256": hashlib.sha256((v3 / "bpe.json").read_bytes()).hexdigest(),
            "different_grammar_and_core_lines": {
                script: sum(a != b for a, b in zip(full[script], core[script])) for script in samples
            },
            "results": summary,
        }
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for name, row in summary.items():
        scores = {k: round(v["tokens_per_word"], 3) for k, v in row["text"].items()}
        rates = {k: round(v["warm_input_mib_per_second"], 2) for k, v in row["text"].items()}
        print(name, scores, rates, row["external_stems"], flush=True)


if __name__ == "__main__":
    main()
