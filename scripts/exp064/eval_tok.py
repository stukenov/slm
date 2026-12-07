#!/usr/bin/env python3
"""exp064 — measure tokenizers on the frozen eval set.

Fertility = tokens / whitespace words per line (same definition as the Pan-Turkic card).
Parity = worst / best fertility over CORE9. Round-trip = decode(encode(line)) == line, byte-exact.

  python3 eval_tok.py --eval outputs/exp064/eval --out outputs/exp064/results \
      ArinUmut/pan-turkic-tokenizer tiktoken:o200k_base outputs/exp064/tok/bpe128k

A spec is an HF repo id, a local dir with tokenizer.json, or tiktoken:<encoding>.
"""
import argparse, json, re
from pathlib import Path

from langs import ALL, CORE9


def load(spec):
    if spec.startswith("tiktoken:"):
        import tiktoken
        enc = tiktoken.get_encoding(spec.split(":", 1)[1])
        return enc.encode_ordinary, enc.decode, None
    path = Path(spec)
    if (path / "tokenizer.json").exists() and not (path / "tokenizer_config.json").exists():
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(path / "tokenizer.json"))
        unk = tok.token_to_id("<unk>")
        return (lambda s: tok.encode(s, add_special_tokens=False).ids,
                lambda ids: tok.decode(ids, skip_special_tokens=False), unk)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(spec)
    return (lambda s: tok.encode(s, add_special_tokens=False),
            lambda ids: tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False),
            tok.unk_token_id)


def measure(encode, decode, unk, lines):
    tokens = words = chars = unks = broken = 0
    for line in lines:
        ids = encode(line)
        tokens += len(ids)
        words += len(line.split())
        chars += len(line)
        unks += sum(1 for i in ids if unk is not None and i == unk)
        broken += decode(ids) != line
    return {"tokens": tokens, "words": words, "fertility": round(tokens / words, 4),
            "chars_per_token": round(chars / tokens, 3), "unk": unks,
            "roundtrip": round(1 - broken / len(lines), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("specs", nargs="+")
    ap.add_argument("--eval", default="outputs/exp064/eval")
    ap.add_argument("--out", default="outputs/exp064/results")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    for spec in a.specs:
        encode, decode, unk = load(spec)
        res = {}
        for name in ALL + ["stress", "code"]:
            text = (Path(a.eval) / f"{name}.txt").read_text()
            lines = text.split("\n") if name == "code" else text.splitlines()
            res[name] = measure(encode, decode, unk, [l for l in lines if l])
        core = [res[l]["fertility"] for l in CORE9]
        res["summary"] = {"core9_avg": round(sum(core) / len(core), 4),
                          "core9_parity": round(max(core) / min(core), 3),
                          "roundtrip_min": min(r["roundtrip"] for k, r in res.items() if k != "summary")}
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", spec)
        (out / f"{safe}.json").write_text(json.dumps({"spec": spec, **res}, indent=2))
        s = res["summary"]
        print(f"{spec}: core9 {s['core9_avg']} parity {s['core9_parity']} "
              f"ru {res['rus_Cyrl']['fertility']} en {res['eng_Latn']['fertility']} "
              f"code c/t {res['code']['chars_per_token']} roundtrip_min {s['roundtrip_min']}", flush=True)


if __name__ == "__main__":
    main()
