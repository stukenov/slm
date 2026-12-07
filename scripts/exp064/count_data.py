#!/usr/bin/env python3
"""exp064 — how much Turkic text exists in open corpora, in tokens of our tokenizer.

Per language and source: compressed size from metadata (HF tree / HTTP HEAD), text-to-compressed
ratio and tokens-per-byte from a small sample (first ~4 MB of one file, 2M chars tokenized). Overlap between corpora is
NOT removed here: FineWeb2, MADLAD, HPLT all come from Common Crawl and overlap heavily.

  python3 count_data.py --tok /work/outputs/tok/bpe128k_f0.25 --out /work/outputs/data_count.json
"""
import argparse, json, urllib.request, zlib
from pathlib import Path

import pyarrow.parquet as pq
import zstandard
from huggingface_hub import HfFileSystem
from tokenizers import Tokenizer

# flores-style code: (fineweb2/hplt code, madlad code, wikipedia code)
LANGS = {
    "kaz_Cyrl": ("kaz_Cyrl", "kk", "kk"), "tur_Latn": ("tur_Latn", "tr", "tr"),
    "uzn_Latn": ("uzn_Latn", "uz", "uz"), "uzn_Cyrl": ("uzn_Cyrl", None, None),
    "azj_Latn": ("azj_Latn", "az", "az"), "azb_Arab": ("azb_Arab", "azb", "azb"),
    "kir_Cyrl": ("kir_Cyrl", "ky", "ky"), "tuk_Latn": ("tuk_Latn", "tk", "tk"),
    "tat_Cyrl": ("tat_Cyrl", "tt", "tt"), "bak_Cyrl": ("bak_Cyrl", "ba", "ba"),
    "uig_Arab": ("uig_Arab", "ug", "ug"), "crh_Latn": ("crh_Latn", "crh", "crh"),
    "kaa_Latn": ("kaa_Latn", "kaa", "kaa"), "sah_Cyrl": ("sah_Cyrl", "sah", "sah"),
    "chv_Cyrl": ("chv_Cyrl", "cv", "cv"), "tyv_Cyrl": ("tyv_Cyrl", "tyv", "tyv"),
    "kjh_Cyrl": ("kjh_Cyrl", None, None), "gag_Latn": ("gag_Latn", "gag", "gag"),
    "nog_Cyrl": ("nog_Cyrl", "nog", None), "kum_Cyrl": ("kum_Cyrl", "kum", None),
    "krc_Cyrl": ("krc_Cyrl", "krc", "krc"), "alt_Cyrl": ("alt_Cyrl", "alt", "alt"),
}
SAMPLE = 4 << 20        # compressed bytes read per source
SAMPLE_TEXT = 2_000_000  # chars tokenized per source; one huge string blows tokenizer memory
fs = HfFileSystem()


def hf_files(prefix, suffix):
    try:
        return [f for f in fs.find(prefix, detail=True).values() if f["name"].endswith(suffix)]
    except FileNotFoundError:
        return []


def http(url, head=False, nbytes=None):
    req = urllib.request.Request(url, method="HEAD" if head else "GET")
    if nbytes:
        req.add_header("Range", f"bytes=0-{nbytes - 1}")
    return urllib.request.urlopen(req, timeout=60)


def parquet_source(files, column):
    total = sum(f["size"] for f in files)
    pf = pq.ParquetFile(fs.open(files[0]["name"], block_size=8 << 20))
    md = pf.metadata
    idx = pf.schema_arrow.get_field_index(column)
    comp = sum(md.row_group(g).column(idx).total_compressed_size for g in range(md.num_row_groups))
    raw = sum(md.row_group(g).column(idx).total_uncompressed_size for g in range(md.num_row_groups))
    docs = [t for t in pf.read_row_group(0, columns=[column]).column(column).to_pylist()[:2000] if t]
    return total, raw / comp, docs


def stream_source(sizes, first_url, codec):
    data = http(first_url, nbytes=SAMPLE).read()
    if codec == "gz":
        out = zlib.decompressobj(16 + zlib.MAX_WBITS).decompress(data)
    else:
        out = zstandard.ZstdDecompressor().decompressobj().decompress(data)
    lines = out.decode("utf-8", "ignore").splitlines()[:-1]
    docs = [json.loads(l).get("text", "") for l in lines[:2000]]
    return sum(sizes), len(out) / len(data), docs


def tokens_per_byte(tok, docs):
    picked, size = [], 0
    for d in docs:
        if size >= SAMPLE_TEXT:
            break
        d = d[:SAMPLE_TEXT - size]
        picked.append(d)
        size += len(d)
    ntok = sum(len(e.ids) for e in tok.encode_batch(picked))
    return ntok / max(sum(len(d.encode()) for d in picked), 1)


def sources(lang, fw, madlad, wiki):
    if fw:
        files = hf_files(f"datasets/HuggingFaceFW/fineweb-2/data/{fw}/train", ".parquet")
        if files:
            yield "fineweb2", lambda: parquet_source(files, "text")
        try:
            urls = http(f"https://data.hplt-project.org/three/sorted/{fw}.map").read().decode().split()
        except Exception:
            urls = []
        if urls:
            yield "hplt3", lambda: stream_source(
                [int(http(u, head=True).headers["Content-Length"]) for u in urls], urls[0], "zst")
    if madlad:
        files = hf_files(f"datasets/allenai/MADLAD-400/data/{madlad}", ".jsonl.gz")
        files = [f for f in files if "_clean_" in f["name"]]
        if files:
            yield "madlad_clean", lambda: stream_source(
                [f["size"] for f in files],
                "https://huggingface.co/datasets/allenai/MADLAD-400/resolve/main/"
                + files[0]["name"].split("MADLAD-400/", 1)[1], "gz")
    if wiki:
        files = hf_files(f"datasets/wikimedia/wikipedia/20231101.{wiki}", ".parquet")
        if files:
            yield "wikipedia", lambda: parquet_source(files, "text")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok", default="/work/outputs/tok/bpe128k_f0.25")
    ap.add_argument("--out", default="/work/outputs/data_count.json")
    a = ap.parse_args()
    tok = Tokenizer.from_file(str(Path(a.tok) / "tokenizer.json"))
    result = {}
    for lang, (fw, madlad, wiki) in LANGS.items():
        result[lang] = {}
        for name, fetch in sources(lang, fw, madlad, wiki):
            try:
                compressed, ratio, docs = fetch()
                tpb = tokens_per_byte(tok, docs)
                text_bytes = compressed * ratio
                result[lang][name] = {"compressed_gb": round(compressed / 1e9, 3),
                                      "text_gb": round(text_bytes / 1e9, 3),
                                      "tokens_b": round(text_bytes * tpb / 1e9, 3),
                                      "tokens_per_byte": round(tpb, 4)}
            except Exception as e:  # one broken source must not stop the count
                result[lang][name] = {"error": repr(e)[:200]}
            print(lang, name, result[lang][name], flush=True)
        Path(a.out).write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
