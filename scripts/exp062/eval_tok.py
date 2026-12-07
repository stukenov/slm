#!/usr/bin/env python3
"""exp062 — evaluate tokenizer vs targets. Prints metrics + PASS/FAIL gates, dumps JSON.

  python3 eval_tok.py --tok /root/til/exp062/tok_v2/tokenizer.json --sample /root/til/exp062/sample
"""
import argparse, json, glob, gzip
from pathlib import Path
from tokenizers import Tokenizer

# char/tok gates (higher = better)
FERT_GATE = {"kk": 4.5, "ru": 4.5, "en": 4.5, "code": 3.3, "math": 3.3}
STRUCT = {
    "diff_hunk": "@@ -1,3 +1,4 @@\n-old = 1\n+new = 2\n",
    "md_table": "| col | val |\n|---|---|\n| x | 1 |\n",
    "json_nested": '{"user": {"name": "A", "id": 5, "tags": ["x", "y"]}}',
    "json_toolargs": '{"name": "get_weather", "arguments": {"city": "Astana"}}',
    "url": "https://github.com/org/repo/src/main.py",
    "code_fence": "```python\ndef f(n):\n    return n*2\n```",
    "path": "/src/main.py ./lib/util.js",
    "md_headlist": "### Title\n\n- a\n- b\n",
    "toolcall_xml": "<tool_call>{\"name\": \"f\"}</tool_call>",
}
STRUCT_GATE = {"diff_hunk": 3.0, "md_table": 3.0, "json_nested": 3.5, "json_toolargs": 3.5,
               "url": 3.0, "code_fence": 3.5, "path": 3.0, "md_headlist": 3.0, "toolcall_xml": 4.0}
DIGIT_PROBES = ["12345", "2024", "3.14159", "1000000"]
SPECIAL_1TOK = ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|fim_prefix|>",
                "<|tool_call|>", "<thinking>", "<|python_tag|>"]
UNICODE_PROBES = ["🇰🇿 сәлем", "日本語テスト", "emoji 😀🔥", "ҳәмзә"]


def fert_domain(tok, txtfile, max_chars=8_000_000):
    nc = nt = 0
    with open(txtfile, encoding="utf-8") as r:
        for line in r:
            if not line.strip():
                continue
            nt += len(tok.encode(line.rstrip("\n")).ids)
            nc += len(line.rstrip("\n"))
            if nc >= max_chars:
                break
    return nc / max(nt, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok", required=True)
    ap.add_argument("--sample", default="/root/til/exp062/sample")
    a = ap.parse_args()
    tok = Tokenizer.from_file(a.tok)
    out = {"vocab": tok.get_vocab_size(), "fertility": {}, "struct": {}, "digits": {},
           "specials": {}, "unicode": {}, "gates": {}}

    print(f"vocab: {tok.get_vocab_size():,}\n--- fertility (char/tok, want kk/ru/en 5-6, code/math 3.5-4) ---")
    for dom in ["kk", "ru", "en", "code", "math"]:
        f = Path(a.sample) / f"{dom}.txt"
        if not f.exists():
            continue
        cpt = round(fert_domain(tok, f), 2)
        gate = FERT_GATE.get(dom, 0)
        ok = cpt >= gate
        out["fertility"][dom] = cpt
        out["gates"][f"fert_{dom}"] = ok
        print(f"  {dom:5} {cpt:5.2f}  gate>={gate}  {'PASS' if ok else 'FAIL'}")

    print("--- structural (char/tok, higher=better) ---")
    for k, s in STRUCT.items():
        cpt = round(len(s) / max(len(tok.encode(s).ids), 1), 2)
        gate = STRUCT_GATE[k]
        ok = cpt >= gate
        out["struct"][k] = cpt
        out["gates"][f"struct_{k}"] = ok
        print(f"  {k:14} {cpt:5.2f}  gate>={gate}  {'PASS' if ok else 'FAIL'}")

    print("--- single-digit ---")
    dok = True
    for p in DIGIT_PROBES:
        ids = tok.encode(p).ids
        toks = tok.encode(p).tokens
        # each digit char must be its own token
        single = all(len(t.strip("Ġ ")) <= 1 for t in toks if any(c.isdigit() for c in t))
        dok = dok and single
        out["digits"][p] = toks
        print(f"  {p:9} -> {toks}")
    out["gates"]["digits_single"] = dok
    print(f"  digits single: {'PASS' if dok else 'FAIL'}")

    print("--- specials 1-token ---")
    sok = True
    for s in SPECIAL_1TOK:
        n = len(tok.encode(s).ids)
        ok = n == 1
        sok = sok and ok
        out["specials"][s] = n
        print(f"  {s:16} {n} tok {'PASS' if ok else 'FAIL'}")
    out["gates"]["specials_1tok"] = sok

    print("--- unicode roundtrip (no UNK) ---")
    uok = True
    for u in UNICODE_PROBES:
        dec = tok.decode(tok.encode(u).ids)
        ok = dec == u
        uok = uok and ok
        out["unicode"][u] = ok
        print(f"  {'PASS' if ok else 'FAIL'}  {u!r} -> {dec!r}")
    out["gates"]["unicode_roundtrip"] = uok

    npass = sum(1 for v in out["gates"].values() if v)
    out["summary"] = f"{npass}/{len(out['gates'])} gates pass"
    print(f"\n=== {out['summary']} ===")
    Path(a.tok).with_name("eval.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
