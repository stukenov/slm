"""Compare tokenizer lengths and annotated affix spans on the same Uzbek input."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import yaml
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

try:
    from sozuz_tokenizer import load_uzbek_bpe
except ModuleNotFoundError as exc:
    if exc.name != "sozuz_tokenizer":
        raise
    from slm.uzbek_tokenizer import load_uzbek_bpe


def _flores(config: dict, archive: Path | None) -> list[str]:
    with TemporaryDirectory() as tmp:
        if archive is None:
            archive = Path(tmp) / "flores200.tar.gz"
            with urlopen(config["url"], timeout=60) as response, archive.open("wb") as output:
                shutil.copyfileobj(response, output)
        with tarfile.open(archive) as source:
            with source.extractfile(config["member"]) as member:
                data = member.read()
    if hashlib.sha256(data).hexdigest() != config["sha256"]:
        raise ValueError("FLORES-200 member checksum mismatch")
    return data.decode("utf-8").splitlines()


def _digitaluz_cyrillic(config: dict) -> list[str]:
    import pyarrow.parquet as pq

    path = hf_hub_download(config["repo"], config["filename"], repo_type="dataset", revision=config["revision"])
    sentences = []
    for batch in pq.ParquetFile(path).iter_batches(columns=["script", "text"]):
        for row in batch.to_pylist():
            if row["script"] != "Cyrillic" or not row["text"]:
                continue
            for line in row["text"].splitlines():
                line = line.strip()
                letters = [c for c in line if c.isalpha()]
                if (
                    config["min_words"] <= len(line.split())
                    and len(line) <= config["max_chars"]
                    and letters
                    and sum("Ѐ" <= c <= "ӿ" for c in letters) / len(letters) >= 0.95
                    and any(c in line for c in "ўқғҳЎҚҒҲ")
                ):
                    sentences.append(line)
                    if len(sentences) == config["rows"]:
                        return sentences
    raise ValueError(f"Only {len(sentences)} Cyrillic rows matched the configured selection")


def _affix_spans(annotations: dict):
    for word, segments in annotations.items():
        stem, *suffixes = segments.split()
        if not suffixes:
            continue
        start = len(stem)
        spans = set()
        for suffix in suffixes:
            end = start + len(suffix)
            spans.add((start, end))
            start = end
        yield word, spans


def _measure(tokenizer: Tokenizer, sentences: list[str], annotations: dict) -> dict:
    encoded = tokenizer.encode_batch(sentences, add_special_tokens=False)
    total_tokens = sum(len(row.ids) for row in encoded)
    decoded = tokenizer.decode_batch([row.ids for row in encoded], skip_special_tokens=False)
    hits = total_spans = words_annotated = 0
    for word, spans in _affix_spans(annotations):
        encoding = tokenizer.encode(word, add_special_tokens=False)
        hits += len(spans.intersection(encoding.offsets))
        total_spans += len(spans)
        words_annotated += 1
    return {
        "vocab_size": tokenizer.get_vocab_size(),
        "total_tokens": total_tokens,
        "tokens_per_whitespace_word": total_tokens / sum(len(text.split()) for text in sentences),
        "unicode_chars_per_token": sum(map(len, sentences)) / total_tokens,
        "roundtrip_mismatches": sum(first != second for first, second in zip(sentences, decoded)),
        "affix_spans_matched": hits,
        "affix_spans_total": total_spans,
        "annotated_words": words_annotated,
    }


def main() -> None:
    """Run the comparison with pinned data and tokenizer versions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--cyrillic-fixture", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--local-baseline", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    tokenizers = {"SozUZ Manual 6K": load_uzbek_bpe(args.bundle)}
    if "cyrillic_data" in config:
        tokenizers = {"SozUZ Manual v2": tokenizers["SozUZ Manual 6K"]}
    if args.local_baseline:
        local = config["local_baseline"]
        if hashlib.sha256(args.local_baseline.read_bytes()).hexdigest() != local["sha256"]:
            raise ValueError("Local EXP-065 baseline checksum mismatch")
        tokenizers[local["name"]] = Tokenizer.from_file(str(args.local_baseline))
    for name, repo in config["remote_baselines"].items():
        path = hf_hub_download(repo["repo"], "tokenizer.json", revision=repo["revision"])
        tokenizers[name] = Tokenizer.from_file(path)

    def compare(data: dict, texts: list[str], fixture: Path) -> dict:
        annotations = yaml.safe_load(fixture.read_text(encoding="utf-8"))["segment"]
        return {
            "data": data,
            "sentences": len(texts),
            "whitespace_words": sum(len(text.split()) for text in texts),
            "sample_sha256": hashlib.sha256("\n".join(texts).encode()).hexdigest(),
            "results": {name: _measure(tokenizer, texts, annotations) for name, tokenizer in tokenizers.items()},
        }

    latin = compare(config["data"], _flores(config["data"], args.archive), args.fixture)
    if "cyrillic_data" in config:
        if not args.cyrillic_fixture:
            parser.error("--cyrillic-fixture is required for the two-script benchmark")
        cyrillic_data = config["cyrillic_data"]
        cyrillic = compare(cyrillic_data, _digitaluz_cyrillic(cyrillic_data), args.cyrillic_fixture)
        result = {"experiment_name": config["experiment_name"], "latin": latin, "cyrillic": cyrillic}
    else:
        result = {"experiment_name": config["experiment_name"], **latin}
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
