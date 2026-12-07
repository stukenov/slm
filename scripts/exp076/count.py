"""Preserve exact per-shard word counts for a pinned Digitaluz corpus."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.compute as pc
import pyarrow.parquet as pq
import yaml
from huggingface_hub import hf_hub_download

WORD_SEPARATORS = r"[^\p{L}\p{M}'ʻʼ‘’`]+"
LETTER = r"\p{L}"


def _write_counts(path: Path, counts: Counter[str], minimum: int) -> None:
    part = path.with_suffix(path.suffix + ".part")
    with gzip.open(part, "wt", encoding="utf-8", compresslevel=1) as output:
        output.writelines(f"{word}\t{count}\n" for word, count in counts.items() if count >= minimum)
    part.replace(path)


def _publish_native(raw: Path, words: Path, candidates: Path, minimum: int) -> int:
    paths = [words.with_suffix(".gz.part"), candidates.with_suffix(".gz.part")]
    types = 0
    with (
        raw.open("rb") as source,
        gzip.open(paths[0], "wb", compresslevel=1) as complete,
        gzip.open(paths[1], "wb", compresslevel=1) as shortlist,
    ):
        for row in source:
            complete.write(row)
            if int(row.rsplit(b"\t", 1)[1]) >= minimum:
                shortlist.write(row)
            types += 1
    paths[0].replace(words)
    paths[1].replace(candidates)
    return types


def _count_file(path: Path, batch_rows: int, max_word_chars: int) -> tuple[Counter[str], dict]:
    counts: Counter[str] = Counter()
    corpus = pq.ParquetFile(path)
    total_bytes = rows = valid_words = overflow_words = metadata_words = 0
    for batch in corpus.iter_batches(columns=["text", "word_count"], batch_size=batch_rows, use_threads=False):
        rows += batch.num_rows
        raw, source_word_counts = batch.columns
        metadata_words += pc.sum(source_word_counts).as_py() or 0
        total_bytes += pc.sum(pc.binary_length(raw)).as_py() or 0
        words = pc.list_flatten(pc.split_pattern_regex(raw, pattern=WORD_SEPARATORS))
        words = pc.filter(words, pc.match_substring_regex(words, pattern=LETTER))
        keep = pc.less_equal(pc.utf8_length(words), max_word_chars)
        valid = pc.filter(words, keep)
        valid_words += len(valid)
        overflow_words += len(words) - len(valid)
        values = pc.value_counts(valid)
        for word, number in zip(values.field("values").to_pylist(), values.field("counts").to_pylist()):
            counts[word] += number
    if rows != corpus.metadata.num_rows or sum(counts.values()) != valid_words:
        raise ValueError(f"Scan count mismatch: {path.name}")
    return counts, {
        "rows": rows,
        "utf8_bytes": total_bytes,
        "counted_word_occurrences": valid_words,
        "overlong_word_occurrences": overflow_words,
        "dataset_word_count": metadata_words,
        "distinct_word_types": len(counts),
    }


def _run(shard: dict, config: dict, output: Path) -> dict:
    name = Path(shard["file"]).stem
    words = output / f"{name}.tsv.gz"
    candidates = output / f"{name}.candidates.tsv.gz"
    status = output / f"{name}.json"
    if words.is_file() and candidates.is_file() and status.is_file():
        previous = json.loads(status.read_text(encoding="utf-8"))
        if previous["sha256"] == shard["sha256"]:
            return previous
    start = time.monotonic()
    data, scan = config["dataset"], config["scan"]
    native = bool(os.environ.get("SOZUZ_WORDCOUNT_LIB"))
    error = None
    for attempt in range(3):
        try:
            with TemporaryDirectory(prefix="download-", dir=output) as cache:
                local = Path(
                    hf_hub_download(
                        data["dataset_id"],
                        shard["file"],
                        repo_type="dataset",
                        revision=data["dataset_revision"],
                        cache_dir=cache,
                        token=False,
                    )
                )
                if local.stat().st_size != shard["size"]:
                    raise ValueError(f"Unexpected size: {local.name}")
                with local.open("rb") as source:
                    if hashlib.file_digest(source, "sha256").hexdigest() != shard["sha256"]:
                        raise ValueError(f"SHA-256 mismatch: {local.name}")
                if native:
                    from scripts.exp076.accelerate import native_count

                    raw = Path(cache) / "native.tsv"
                    metrics = native_count(local, scan["batch_rows"], scan["max_word_chars"], raw)
                    metrics["distinct_word_types"] = _publish_native(
                        raw, words, candidates, scan["candidate_min_per_shard"]
                    )
                else:
                    counts, metrics = _count_file(local, scan["batch_rows"], scan["max_word_chars"])
                break
        except (OSError, ValueError) as exc:
            error = exc
            if attempt < 2:
                time.sleep(2**attempt)
    else:
        raise RuntimeError(f"Failed to scan {shard['file']}") from error
    if not native:
        _write_counts(words, counts, 1)
        _write_counts(candidates, counts, scan["candidate_min_per_shard"])
    result = {**shard, **metrics, "seconds": round(time.monotonic() - start, 2)}
    temp = status.with_suffix(".json.part")
    temp.write_text(json.dumps(result, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(status)
    return result


def main() -> None:
    """Scan one worker's assignment using at most the configured number of processes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--shard-start", required=True, type=int)
    parser.add_argument("--shard-step", required=True, type=int)
    parser.add_argument("--first-index", type=int, default=0)
    parser.add_argument("--last-index", type=int)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.shard_step < 1 or not 0 <= args.shard_start < args.shard_step or args.workers < 1:
        parser.error("Invalid shard assignment or worker count")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    data = config["dataset"]
    assert manifest["commit"] == data["dataset_revision"]
    assert len(manifest["shards"]) == data["shards"]
    assert sum(shard["size"] for shard in manifest["shards"]) == data["bytes"]
    args.output.mkdir(parents=True, exist_ok=True)
    end = len(manifest["shards"]) if args.last_index is None else args.last_index
    if not 0 <= args.first_index < end <= len(manifest["shards"]):
        parser.error("Shard index bounds must fall inside the manifest")
    assignments = [
        shard for index, shard in enumerate(manifest["shards"])
        if args.first_index <= index < end and index % args.shard_step == args.shard_start
    ]
    with ProcessPoolExecutor(max_workers=min(args.workers, os.cpu_count() or 1)) as executor:
        for row in executor.map(_run, assignments, [config] * len(assignments), [args.output] * len(assignments)):
            print(json.dumps(row, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
