"""Draw a bounded Digitaluz sentence sample and check exact SozUZ decoding."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import unicodedata
from pathlib import Path

import yaml

# Dots inside a number or word do not end a sentence.
_SENTENCE = re.compile(r"""[^\r\n.!?…]+(?:[.!?…](?=\w)[^\r\n.!?…]+)*[.!?…]+[»”’"')\]]*(?=\s|$)""")


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _file_hash(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _selected_shards(config: dict, manifest: dict) -> list[int]:
    if manifest["commit"] != config["dataset"]["revision"]:
        raise ValueError("Manifest revision differs from the configured corpus")
    spec = config["sampling"]
    return sorted(random.Random(spec["seed"]).sample(range(len(manifest["shards"])), spec["shard_count"]))


def _sample_rows(corpus, requested: list[int]) -> dict[int, dict]:
    wanted = sorted(requested)
    position = start = 0
    selected = {}
    for index in range(corpus.num_row_groups):
        end = start + corpus.metadata.row_group(index).num_rows
        group = []
        while position < len(wanted) and wanted[position] < end:
            group.append(wanted[position])
            position += 1
        if group:
            table = corpus.read_row_group(index, columns=["text", "script", "id"], use_threads=False)
            for row, values in zip(group, table.take([row - start for row in group]).to_pylist()):
                selected[row] = values
        if position == len(wanted):
            break
        start = end
    return selected


def _sentences(text: str, spec: dict) -> list[tuple[int, str]]:
    selected = []
    for match in _SENTENCE.finditer(text):
        raw = match[0]
        sentence = raw.strip(" \t")
        start = match.start() + len(raw) - len(raw.lstrip(" \t"))
        initial = sentence.lstrip('«“"‘—-(')
        if (
            spec["min_chars"] <= len(sentence) <= spec["max_chars"]
            and len(sentence.split()) >= spec["min_words"]
            and initial
            and initial[0].isupper()
        ):
            selected.append((start, sentence))
    return selected


def _script(text: str) -> str:
    letters = [unicodedata.name(char, "") for char in text if char.isalpha()]
    for name in ("LATIN", "CYRILLIC"):
        if sum(letter.startswith(name) for letter in letters) > len(letters) / 2:
            return name.title()
    return "Mixed"


def _draw(config: dict, manifest: dict, index: int, parquet: Path) -> list[dict]:
    import pyarrow.parquet as pq

    if index not in _selected_shards(config, manifest):
        raise ValueError(f"Shard {index} is outside the random selection")
    shard = manifest["shards"][index]
    if parquet.stat().st_size != shard["size"] or _file_hash(parquet) != shard["sha256"]:
        raise ValueError(f"Parquet integrity check failed for {shard['file']}")
    spec = config["sampling"]
    rng = random.Random(f"{spec['seed']}:{index}")
    corpus = pq.ParquetFile(parquet)
    requested = rng.sample(range(corpus.metadata.num_rows), min(spec["row_pool_per_shard"], corpus.metadata.num_rows))
    rows = _sample_rows(corpus, requested)
    drawn = []
    seen = set()
    for row_index in requested:
        row = rows[row_index]
        candidates = [(offset, sentence) for offset, sentence in _sentences(row["text"] or "", spec) if sentence not in seen]
        if candidates:
            offset, sentence = rng.choice(candidates)
            drawn.append(
                {
                    "shard": index,
                    "row": row_index,
                    "offset": offset,
                    "document_id": row["id"],
                    "script": _script(sentence),
                    "text": sentence,
                }
            )
            seen.add(sentence)
        if len(drawn) == spec["sentences_per_shard"]:
            return drawn
    raise ValueError(f"Insufficient complete sentences in shard {index}: {len(drawn)}")


def _check(config: dict, manifest: dict, paths: list[Path], bundle: Path) -> dict:
    from slm.uzbek_tokenizer import SPECIALS, load_uzbek_bpe

    sample = [row for path in paths for row in json.loads(path.read_text(encoding="utf-8"))]
    indices = _selected_shards(config, manifest)
    quota = config["sampling"]["sentences_per_shard"]
    if len(sample) != 100 or set(row["shard"] for row in sample) != set(indices):
        raise ValueError("The audit requires exactly 100 sentences from the selected shards")
    if len({row["text"] for row in sample}) != 100 or any(sum(row["shard"] == i for row in sample) != quota for i in indices):
        raise ValueError("Unexpected count or repeated sentence in the sample")
    sample.sort(key=lambda row: row["shard"])
    tokenizer = load_uzbek_bpe(bundle)
    special_ids = {tokenizer.token_to_id(token) for token in SPECIALS}
    texts = [row["text"] for row in sample]
    encodings = tokenizer.encode_batch(texts, add_special_tokens=False)
    decoded = tokenizer.decode_batch([encoding.ids for encoding in encodings], skip_special_tokens=True)
    results = [
        {
            **row,
            "number": number,
            "decoded": restored,
            "exact": row["text"].encode("utf-8") == restored.encode("utf-8"),
            "source_sha256": _hash(row["text"]),
            "decoded_sha256": _hash(restored),
            "tokens": encoding.tokens,
            "token_count": len(encoding.ids),
            "special_ids_in_text": sorted(set(encoding.ids) & special_ids),
        }
        for number, (row, restored, encoding) in enumerate(zip(sample, decoded, encodings), 1)
    ]
    return {
        "experiment_name": config["experiment_name"],
        "dataset": config["dataset"],
        "seed": config["sampling"]["seed"],
        "shards": indices,
        "grammar_sha256": _file_hash(bundle / "grammar.yaml"),
        "bpe_sha256": _file_hash(bundle / "bpe.json"),
        "total": len(results),
        "exact": sum(row["exact"] for row in results),
        "sentences_with_special_ids": sum(bool(row["special_ids_in_text"]) for row in results),
        "results": results,
    }


def main() -> None:
    """Select sentences on farm workers or verify the assembled sample."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, required=True)
    cli.add_argument("--manifest", type=Path, required=True)
    sub = cli.add_subparsers(dest="command", required=True)
    draw = sub.add_parser("draw")
    draw.add_argument("--index", type=int, required=True)
    draw.add_argument("--parquet", type=Path, required=True)
    draw.add_argument("--output", type=Path, required=True)
    check = sub.add_parser("check")
    check.add_argument("--samples", type=Path, nargs="+", required=True)
    check.add_argument("--bundle", type=Path, required=True)
    check.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if args.command == "draw":
        result = _draw(config, manifest, args.index, args.parquet)
        print(f"Shard {args.index}: {len(result)} sentences")
    else:
        result = _check(config, manifest, args.samples, args.bundle)
        print(f"{result['exact']}/{result['total']} exact round trips")
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
