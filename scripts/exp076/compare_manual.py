"""Compare a manually edited Uzbek grammar against the published 38K tokenizer."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import yaml

from scripts.exp066.benchmark import _digitaluz_cyrillic, _flores
from scripts.exp071.benchmark import _external_rows, _paired_reform
from scripts.exp075.audit import _gold_metrics, _sample_metrics
from slm.uzbek_tokenizer import build_uzbek_bpe, load_uzbek_bpe


def _devtest(config: dict, path: Path | None) -> list[str]:
    if path is None:
        with urlopen(config["url"], timeout=30) as source:
            data = source.read()
    else:
        data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != config["sha256"]:
        raise ValueError("FLORES-200 devtest checksum mismatch")
    return data.decode("utf-8").splitlines()


def main() -> None:
    """Measure the manual candidate on fixed comparison samples."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--grammar", required=True, type=Path)
    parser.add_argument("--reference-grammar", required=True, type=Path)
    parser.add_argument("--reference-name", default="published_38k")
    parser.add_argument("--previous-grammar", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--devtest", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    grammar = yaml.safe_load(args.grammar.read_text(encoding="utf-8"))
    latin = _flores(config["latin"], args.archive)
    samples = {
        "latin": latin,
        "cyrillic_reference": _digitaluz_cyrillic(config["cyrillic"]),
        "reformed_parallel": [_paired_reform(word, grammar["reformed_latin"]["letters"]) for word in latin],
    }
    if "latin_devtest" in config:
        devtest = _devtest(config["latin_devtest"], args.devtest)
        samples["latin_devtest"] = devtest
        samples["reformed_devtest_parallel"] = [_paired_reform(word, grammar["reformed_latin"]["letters"]) for word in devtest]
    external = _external_rows(config["external_boundary"])
    with TemporaryDirectory() as scratch:
        result = {}
        grammars = {args.reference_name: args.reference_grammar, "manual_candidate": args.grammar}
        if args.previous_grammar:
            grammars["manual_prototype"] = args.previous_grammar
        for name, source in grammars.items():
            folder = Path(scratch) / name
            metadata = build_uzbek_bpe(source, folder)
            tokenizer = load_uzbek_bpe(folder)
            result[name] = {
                **metadata,
                "bpe_sha256": hashlib.sha256((folder / "bpe.json").read_bytes()).hexdigest(),
                "grammar_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "external_latin": _gold_metrics(tokenizer, external),
                "text": {
                    script: _sample_metrics(tokenizer, sentences, config["encoding_rounds"])[1]
                    for script, sentences in samples.items()
                },
            }
        if config.get("include_external_tokenizers"):
            from huggingface_hub import hf_hub_download
            from tokenizers import Tokenizer

            for row in config["baselines"]:
                path = hf_hub_download(row["repo"], "tokenizer.json", revision=row["revision"])
                baseline = Tokenizer.from_file(path)
                result[row["name"]] = {
                    "vocab_size": baseline.get_vocab_size(),
                    "external_latin": _gold_metrics(baseline, external),
                    "text": {
                        script: _sample_metrics(baseline, sentences, config["encoding_rounds"])[1]
                        for script, sentences in samples.items()
                    },
                }
        args.output.write_text(
            json.dumps(
                {
                    "experiment_name": config["experiment_name"],
                    "data_sha256": {name: hashlib.sha256("\n".join(lines).encode()).hexdigest() for name, lines in samples.items()},
                    "results": result,
                },
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )
        for key, value in result.items():
            print(
                key,
                value["external_latin"],
                {script: round(row["tokens_per_word"], 3) for script, row in value["text"].items()},
                flush=True,
            )


if __name__ == "__main__":
    main()
