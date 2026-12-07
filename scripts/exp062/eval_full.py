#!/usr/bin/env python3
"""exp062 — FULL tokenizer test: every parameter, one JSON report.

Categories (each → metrics + gate):
  A vocab/structure   B fertility/domain   C numbers(single-digit)   D unicode/byte-fallback
  E lossless roundtrip   F special tokens(1-tok)   G reserved slots   H JSON (dedicated, deep)
  I markdown   J diff/patch   K path/URL   L LaTeX/math   M code structure   N morpheme boundary

  python3 eval_full.py --tok tok_C/tokenizer.json --sample sample [--segment] [--out eval_full.json]
"""
import argparse, json, os, sys
from pathlib import Path
from tokenizers import Tokenizer
sys.path.insert(0, "/root/til/exp062")
import specials as S
from eval_morph import gold_words, bounds_from_plus, tok_bounds, seg_bounds


def cpt(tok, s):                         # chars per token (higher=better)
    n = len(tok.encode(s).ids)
    return round(len(s) / max(n, 1), 2), n


def ntok(tok, s):
    return len(tok.encode(s).ids)


# ---- probe banks ----
JSON_PROBES = {
    "obj_open": '{"', "key_colon": '":', "colon_space": '": "', "comma_str": '","',
    "close": '"}', "arr_obj": '[{', "obj_arr": '}]', "kv_null": '": null',
    "k_name": '"name"', "k_arguments": '"arguments"', "k_role": '"role"', "k_content": '"content"',
    "scalars": 'true false null',
    "flat": '{"name": "Alan", "age": 30, "city": "Astana"}',
    "nested": '{"user": {"name": "A", "id": 5, "tags": ["x", "y"]}, "ok": true}',
    "toolargs": '{"name": "get_weather", "arguments": {"city": "Astana", "units": "metric"}}',
    "toolcall_full": '{"role": "assistant", "tool_calls": [{"id": "c1", "type": "function", '
                     '"function": {"name": "search", "arguments": "{\\"q\\": \\"x\\"}"}}]}',
    "array_nums": '[1, 2, 3, 10, 100, 1000]',
    "escaped": '{"text": "line1\\nline2\\t\\"quoted\\""}',
}
JSON_GATE = {"flat": 3.5, "nested": 3.5, "toolargs": 3.5, "toolcall_full": 3.5}

MD = {"h3": "### Title", "fence_py": "```python", "fence_json": "```json", "bold": "**bold**",
      "bullet": "- item", "olist": "1. item", "table_row": "| a | b |", "table_sep": "|---|---|",
      "headlist": "### Title\n\n- a\n- b\n", "blockquote": "> quote", "link": "[text](url)"}
MD_GATE = {"headlist": 2.5, "table_row": 2.5}

DIFF = {"hunk": "@@ -1,3 +1,4 @@", "plus": "+++ b/src/main.py", "minus": "--- a/src/main.py",
        "git": "diff --git a/x b/x", "block": "@@ -1,3 +1,4 @@\n-old = 1\n+new = 2\n+added = 3\n"}
# gate the STRUCTURAL markers (number-light); hunk/block carry line-numbers (single-digit → info-only)
DIFF_GATE = {"plus": 2.5, "minus": 2.5, "git": 2.5}

PATHURL = {"abs": "/src/main.py", "rel": "./lib/util.js", "ext_py": "file.py", "ext_ts": "app.ts",
           "url_https": "https://github.com/org/repo", "url_path": "https://x.kz/a/b/c.json",
           "import": "from src.utils import helper"}
PATHURL_GATE = {"url_https": 3.0, "abs": 3.0}

LATEX = {"frac": "\\frac{1}{2}", "sqrt": "\\sqrt{x}", "sum": "\\sum_{i=1}^{n}", "pow": "x^2",
         "sub": "a_{ij}", "greek": "\\alpha \\beta \\gamma", "eq": "\\frac{a}{b} = \\sqrt{c}"}
LATEX_GATE = {"frac": 2.0, "pow": 1.3}

CODE = {"indent4": "    x = 1", "indent8": "        y = 2", "tab": "\tz = 3",
        "ops": "== != -> => ** <= >= :: && ||", "fn": "def fibonacci(n):",
        "async": "async def f(): await g()", "json_dump": "json.dumps(data, indent=2)",
        "sql": "SELECT * FROM users WHERE id = 1;"}
CODE_GATE = {"ops": 2.5, "fn": 2.0}

DIGITS = ["12345", "2024", "3.14159", "1000000", "-42", "0.001", "1,234,567", "v1.2.3"]
SPECIALS = (["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|system|>", "<|user|>",
             "<|assistant|>", "<|tool_result|>", "<thinking>", "</thinking>",
             "<|tool_call|>", "<|/tool_call|>", "<|arg_sep|>", "<|python_tag|>",
             "<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>", "<|fim_pad|>", "<mask>"])
UNICODE = ["🇰🇿 сәлем әлем", "日本語テスト 中文", "emoji 😀🔥🎉", "ҳәмзә ўзбек", "Ñoño café",
           "\x00\x01 control", "math ∑∫∞≠≤", "₸ 1000 теңге"]


def section(tok, probes, gates, label):
    res = {}
    for k, s in probes.items():
        c, n = cpt(tok, s)
        g = gates.get(k)
        res[k] = {"chars_per_tok": c, "n_tok": n, **({"gate": g, "pass": c >= g} if g else {})}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok", required=True)
    ap.add_argument("--sample", default="/root/til/exp062/sample")
    ap.add_argument("--segment", action="store_true")
    ap.add_argument("--model", default="/root/til/exp062/morpho_lemma_suf.pth")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    tok = Tokenizer.from_file(a.tok)
    R = {"tok": a.tok, "gates": {}}

    # A vocab/structure
    vocab = tok.get_vocab_size()
    nspecial = sum(1 for s in S.CONTROL if tok.token_to_id(s) is not None)
    nreserved = sum(1 for i in range(384) if tok.token_to_id(f"<|reserved_{i}|>") is not None)
    natoms = sum(1 for s in S.ATOMS if tok.token_to_id(s) is not None)
    R["A_structure"] = {"vocab": vocab, "specials_present": nspecial,
                        "reserved_present": nreserved, "atoms_present": natoms}
    R["gates"]["vocab_128k"] = vocab >= 120000

    # B fertility per domain
    R["B_fertility"] = {}
    # code is inherently ~2.5 char/tok in every tokenizer (verbose + single-digit) — realistic gate;
    # the real code-quality signals are indent/operators = 1 token (tested in M_code).
    FG = {"kk": 4.5, "ru": 4.5, "en": 4.5, "code": 2.5, "math": 3.3}
    for dom in ["kk", "ru", "en", "code", "math"]:
        f = Path(a.sample) / f"{dom}.txt"
        if not f.exists():
            continue
        nc = nt = 0
        with open(f, encoding="utf-8") as r:
            for line in r:
                line = line.rstrip("\n")
                # measure on PROSE: skip short/noise lines; skip number-heavy (single-digit confounds)
                if len(line) < 50:
                    continue
                if sum(ch.isdigit() for ch in line) / len(line) > 0.15 and dom != "math":
                    continue
                nt += ntok(tok, line); nc += len(line)
                if nc >= 6_000_000:
                    break
        c = round(nc / max(nt, 1), 2)
        R["B_fertility"][dom] = c
        R["gates"][f"fert_{dom}>={FG[dom]}"] = c >= FG[dom]

    # C numbers
    R["C_digits"] = {}
    dok = True
    for p in DIGITS:
        toks = tok.encode(p).tokens
        digtoks = [t for t in toks if any(ch.isdigit() for ch in t)]
        single = all(sum(ch.isdigit() for ch in t) <= 1 for t in digtoks)
        dok = dok and single
        R["C_digits"][p] = {"tokens": toks, "single": single}
    R["gates"]["digits_single"] = dok

    # D unicode / byte-fallback (roundtrip + no UNK)
    R["D_unicode"] = {}
    uok = True
    for u in UNICODE:
        dec = tok.decode(tok.encode(u).ids)
        ok = dec == u
        uok = uok and ok
        R["D_unicode"][u[:20]] = ok
    R["gates"]["unicode_roundtrip"] = uok

    # E lossless roundtrip per domain (first lines)
    R["E_roundtrip"] = {}
    rok = True
    for dom in ["kk", "ru", "en", "code", "math"]:
        f = Path(a.sample) / f"{dom}.txt"
        if not f.exists():
            continue
        ok = True
        with open(f, encoding="utf-8") as r:
            for i, line in enumerate(r):
                line = line.rstrip("\n")
                if not line:
                    continue
                if tok.decode(tok.encode(line).ids) != line:
                    ok = False; break
                if i > 200:
                    break
        R["E_roundtrip"][dom] = ok
        rok = rok and ok
    R["gates"]["roundtrip_lossless"] = rok

    # F special tokens 1-token
    R["F_specials"] = {}
    sok = True
    for s in SPECIALS:
        n = ntok(tok, s)
        R["F_specials"][s] = n
        sok = sok and (n == 1)
    R["gates"]["specials_1tok"] = sok

    # G reserved
    R["gates"]["reserved>=256"] = nreserved >= 256

    # H JSON (dedicated)
    R["H_json"] = section(tok, JSON_PROBES, JSON_GATE, "json")
    R["gates"]["json_toolargs>=3.5"] = R["H_json"]["toolargs"]["chars_per_tok"] >= 3.5
    R["gates"]["json_nested>=3.5"] = R["H_json"]["nested"]["chars_per_tok"] >= 3.5

    # I-M structural
    R["I_markdown"] = section(tok, MD, MD_GATE, "md")
    R["J_diff"] = section(tok, DIFF, DIFF_GATE, "diff")
    R["K_path_url"] = section(tok, PATHURL, PATHURL_GATE, "path")
    R["L_latex"] = section(tok, LATEX, LATEX_GATE, "latex")
    R["M_code"] = section(tok, CODE, CODE_GATE, "code")

    # N morpheme boundary
    seg = None
    if a.segment:
        from morpheme_segmenter import MorphemeSegmenter
        seg = MorphemeSegmenter(backend="qazcorpora", qazcorpora_model=a.model)
    words = gold_words(3000, os.environ.get("HF_TOKEN"))
    tp = fp = fn = 0
    for w in words:
        surface, gold, morphs = bounds_from_plus(w)
        if not gold:
            continue
        pred = seg_bounds(seg, surface) if seg else tok_bounds(tok, surface)
        tp += len(gold & pred); fn += len(gold - pred); fp += len(pred - gold)
    rec = round(tp / max(tp + fn, 1), 3)
    prec = round(tp / max(tp + fp, 1), 3)
    f1 = round(2 * prec * rec / max(prec + rec, 1e-9), 3)
    R["N_morpheme"] = {"boundary_recall": rec, "boundary_precision": prec, "boundary_f1": f1,
                       "segmented_eval": bool(seg)}
    R["gates"]["morpheme_recall>=0.85"] = rec >= 0.85

    npass = sum(1 for v in R["gates"].values() if v)
    R["summary"] = {"gates_pass": npass, "gates_total": len(R["gates"]),
                    "passed": [k for k, v in R["gates"].items() if v],
                    "failed": [k for k, v in R["gates"].items() if not v]}
    out = a.out or str(Path(a.tok).with_name("eval_full.json"))
    Path(out).write_text(json.dumps(R, ensure_ascii=False, indent=2))
    print(json.dumps(R["gates"], indent=2))
    print(f"\n=== {npass}/{len(R['gates'])} gates pass → {out} ===")
    print("FAILED:", R["summary"]["failed"])


if __name__ == "__main__":
    main()
