"""Merge all shards and recover exact counts for the frequent word candidates."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

import yaml


def _rows(path: Path) -> Iterator[tuple[str, int]]:
    with gzip.open(path, "rt", encoding="utf-8") as source:
        for line in source:
            word, number = line.rstrip("\n").rsplit("\t", 1)
            yield word, int(number)


def _save_counts(path: Path, counts: Counter[str]) -> None:
    with gzip.open(path, "wt", encoding="utf-8", compresslevel=1) as output:
        for word, count in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
            output.write(f"{word}\t{count}\n")


def _local(data: Path, files: list[dict], output: Path) -> None:
    counts: Counter[str] = Counter()
    statuses = []
    for shard in files:
        name = Path(shard["file"]).stem
        info = json.loads((data / f"{name}.json").read_text(encoding="utf-8"))
        if info["sha256"] != shard["sha256"]:
            raise ValueError(f"Wrong count revision: {name}")
        statuses.append(info)
        counts.update(dict(_rows(data / f"{name}.candidates.tsv.gz")))
    _save_counts(output / "local_lower.tsv.gz", counts)
    (output / "local_status.json").write_text(json.dumps(statuses, indent=2) + "\n", encoding="utf-8")


def _candidates(args: argparse.Namespace, config: dict, shards: list[dict]) -> None:
    counts: Counter[str] = Counter()
    statuses = []
    for home in sorted(args.data.glob("host-*")):
        counts.update(dict(_rows(home / "local_lower.tsv.gz")))
        statuses.extend(json.loads((home / "local_status.json").read_text(encoding="utf-8")))
    expected = {row["file"]: row["sha256"] for row in shards}
    actual = {row["file"]: row["sha256"] for row in statuses}
    if expected != actual or len(statuses) != len(expected):
        raise ValueError("The global scan is incomplete or contains duplicate shard results")
    metrics = {
        column: sum(row[column] for row in statuses)
        for column in (
            "rows",
            "utf8_bytes",
            "counted_word_occurrences",
            "overlong_word_occurrences",
            "dataset_word_count",
        )
    }
    if metrics["rows"] != config["dataset"]["expected_rows"]:
        raise ValueError(f"Corpus rows: {metrics['rows']}")
    # A word omitted from every shard has at most this many occurrences corpus-wide.
    unseen_upper = (config["scan"]["candidate_min_per_shard"] - 1) * len(shards)
    limit = config["scan"]["approved_word_types"]
    observed_cutoff = counts.most_common(limit)[-1][1] if counts else 0
    if len(counts) < limit or observed_cutoff <= unseen_upper:
        # Keep every candidate and report which part of the result is provably complete.
        candidate = counts
    else:
        candidate = Counter({word: value for word, value in counts.items() if value + unseen_upper >= observed_cutoff})
    omitted_upper = max(unseen_upper, observed_cutoff - 1) if len(candidate) < len(counts) else unseen_upper
    _save_counts(args.output / "global_candidates.tsv.gz", candidate)
    (args.output / "scan.json").write_text(
        json.dumps(
            {
                **metrics,
                "shards": len(shards),
                "revision": config["dataset"]["dataset_revision"],
                "observed_candidates": len(counts),
                "exact_candidate_types": len(candidate),
                "max_occurrences_of_a_never_seen_word": unseen_upper,
                "max_occurrences_of_an_omitted_word": omitted_upper,
                "shard_results": sorted(statuses, key=lambda row: row["file"]),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def _exact(data: Path, files: list[dict], shortlist: Path, output: Path) -> None:
    wanted = {word for word, _ in _rows(shortlist)}
    counts: Counter[str] = Counter()
    for shard in files:
        name = Path(shard["file"]).stem
        counts.update({word: number for word, number in _rows(data / f"{name}.tsv.gz") if word in wanted})
    _save_counts(output / "exact.tsv.gz", counts)


def _combine(data: Path, output: Path, hosts: int) -> None:
    counts: Counter[str] = Counter()
    files = [data / f"host-{index}" / "exact.tsv.gz" for index in range(hosts)]
    for name in files:
        counts.update(dict(_rows(name)))
    shortlist = {word for word, _ in _rows(output / "global_candidates.tsv.gz")}
    if counts.keys() != shortlist:
        raise ValueError("Some shortlisted words lack exact global counts")
    _save_counts(output / "global_exact.tsv.gz", counts)
    status = output / "scan.json"
    metrics = json.loads(status.read_text(encoding="utf-8"))
    omitted_upper = metrics["max_occurrences_of_an_omitted_word"]
    metrics["provably_complete_top_types"] = sum(count > omitted_upper for count in counts.values())
    metrics["shortlisted_occurrences"] = sum(counts.values())
    status.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    with (output / "top_words.tsv").open("w", encoding="utf-8") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(("word", "count"))
        writer.writerows(counts.most_common(300))


def main() -> None:
    """Run one reduction phase with the same corpus manifest as the scanner."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("local", "candidates", "exact", "combine"))
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--shortlist", type=Path)
    parser.add_argument("--shard-start", type=int, default=0)
    parser.add_argument("--shard-step", type=int, default=4)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    shards = json.loads(args.manifest.read_text(encoding="utf-8"))["shards"]
    own = shards[args.shard_start :: args.shard_step]
    if args.phase == "local":
        _local(args.data, own, args.output)
    elif args.phase == "candidates":
        _candidates(args, config, shards)
    elif args.phase == "exact":
        if args.shortlist is None:
            parser.error("--shortlist is needed for the exact phase")
        _exact(args.data, own, args.shortlist, args.output)
    else:
        _combine(args.data, args.output, len(config["farm"]["hosts"]))


if __name__ == "__main__":
    main()
