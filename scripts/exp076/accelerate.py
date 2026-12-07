"""Optional native implementation of the scanner's existing Unicode policy."""

from __future__ import annotations

import argparse
import ctypes as ct
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

APOSTROPHES = "'ʻʼ‘’`"


def make_class_table(output: Path) -> None:
    """Derive the exact letter and mark classes from the Arrow scanner's regex engine."""
    table = bytearray()
    for low in range(0, 0x110000, 16384):
        block = pa.array(
            [chr(cp) if not 0xD800 <= cp <= 0xDFFF else "\0" for cp in range(low, min(0x110000, low + 16384))]
        )
        letters = pc.match_substring_regex(block, pattern=r"\p{L}").to_pylist()
        words = pc.match_substring_regex(block, pattern=rf"[\p{{L}}\p{{M}}{APOSTROPHES}]").to_pylist()
        table.extend(int(a) + 2 * int(b) for a, b in zip(letters, words))
    output.write_bytes(table)


def _library(path: Path) -> ct.CDLL:
    lib = ct.CDLL(str(path))
    lib.sozuz_counter_new.restype = ct.c_void_p
    lib.sozuz_counter_free.argtypes = [ct.c_void_p]
    lib.sozuz_counter_add.argtypes = [ct.c_void_p] * 5 + [ct.c_size_t, ct.c_size_t, ct.c_uint]
    lib.sozuz_counter_dump.argtypes = [ct.c_void_p, ct.c_char_p]
    for name in ("sozuz_counter_valid", "sozuz_counter_overlong"):
        method = getattr(lib, name)
        method.argtypes = [ct.c_void_p]
        method.restype = ct.c_uint64
    return lib


def native_count(path: Path, batch_rows: int, max_word_chars: int, dump: Path) -> dict:
    """Scan a shard with zero-copy Arrow buffers and write unsorted lines of counts."""
    lib = _library(Path(os.environ["SOZUZ_WORDCOUNT_LIB"]))
    table = Path(os.environ["SOZUZ_WORDCOUNT_CLASSES"]).read_bytes()
    if len(table) != 0x110000:
        raise ValueError("Invalid Unicode class table")
    classes = ct.create_string_buffer(table)
    counter = lib.sozuz_counter_new()
    if not counter:
        raise MemoryError("Native word counter allocation failed")
    corpus = pq.ParquetFile(path)
    size = rows = metadata_words = 0
    try:
        for batch in corpus.iter_batches(columns=["text", "word_count"], batch_size=batch_rows, use_threads=False):
            text, words = batch.columns
            if text.type != pa.string():
                text = text.cast(pa.string())
            rows += batch.num_rows
            size += pc.sum(pc.binary_length(text)).as_py() or 0
            metadata_words += pc.sum(words).as_py() or 0
            validity, offsets, data = text.buffers()
            if data.size and not lib.sozuz_counter_add(
                counter,
                data.address,
                offsets.address,
                validity.address if validity else None,
                ct.addressof(classes),
                text.offset,
                len(text),
                max_word_chars,
            ):
                raise MemoryError("Native word counting failed")
        if rows != corpus.metadata.num_rows:
            raise ValueError("Native scan did not read every row")
        if not lib.sozuz_counter_dump(counter, os.fsencode(dump)):
            raise OSError("Native word count export failed")
        return {
            "rows": rows,
            "utf8_bytes": size,
            "counted_word_occurrences": lib.sozuz_counter_valid(counter),
            "overlong_word_occurrences": lib.sozuz_counter_overlong(counter),
            "dataset_word_count": metadata_words,
        }
    finally:
        lib.sozuz_counter_free(counter)


def main() -> None:
    """Make the Unicode classifier or verify native equivalence on a Parquet file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--classes", type=Path)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if args.classes:
        make_class_table(args.classes)
    if args.verify:
        from scripts.exp076.count import _count_file

        with TemporaryDirectory() as scratch:
            output = Path(scratch) / "counts.tsv"
            native = native_count(args.verify, 256, 96, output)
            expected_count, expected = _count_file(args.verify, 256, 96)
            with output.open(encoding="utf-8") as source:
                rows = (row.rstrip("\n").rsplit("\t", 1) for row in source)
                actual = {word: int(count) for word, count in rows}
            assert actual == expected_count
            assert native == {k: v for k, v in expected.items() if k != "distinct_word_types"}
            print("Native scanner matches Arrow counts:", expected, flush=True)


if __name__ == "__main__":
    main()
