#!/usr/bin/env python3
"""exp062 — assemble the balanced tokenizer-training sample.

Tokenizer train-mix (chars): kk 22 / en 28 / ru 18 / code 20 / math 7 / agentic 5.
Writes one .txt per domain under --out (newline-separated docs). The tokenizer trainer
reads all of them. ~12 GB chars total by default (a sample, not the full corpus).

agentic = KazToolCall-30k (if reachable) + synthetic JSON/markdown/diff/tool-call text so
the structural atoms get corpus coverage (atoms are ALSO hard-reserved in train_tok_v2.py).
"""
import argparse, glob, gzip, json, os
from pathlib import Path

SHARES = {"kk": 0.30, "en": 0.20, "ru": 0.16, "code": 0.20, "math": 0.06, "agentic": 0.08}
DIRS = {
    "kk":   ["/root/til/exp055_clean_kk_v1", "/root/til/exp055_clean_extra", "/root/til/exp055_clean_madlad"],
    "en":   ["/root/til/exp061_raw/en"],
    "ru":   ["/root/til/exp061_raw/ru"],
    "code": ["/root/til/exp061_raw/code"],
    "math": ["/root/til/exp061_raw/math"],
}


def textof(d):
    return d.get("text_clean") or d.get("text") or ""


def dump_domain(dom, dirs, budget, out):
    fp = Path(out) / f"{dom}.txt"
    written = 0
    with open(fp, "w", encoding="utf-8") as w:
        for d in dirs:
            for shard in sorted(glob.glob(d + "/**/*.jsonl.gz", recursive=True)):
                if "_state" in shard:
                    continue
                try:
                    with gzip.open(shard, "rt", encoding="utf-8") as r:
                        for line in r:
                            try:
                                t = textof(json.loads(line))
                            except Exception:
                                continue
                            if not t:
                                continue
                            w.write(t.replace("\x00", "") + "\n")
                            written += len(t)
                            if written >= budget:
                                print(f"[{dom}] {written/1e9:.2f} GB", flush=True)
                                return
                except Exception:
                    continue
    print(f"[{dom}] {written/1e9:.2f} GB (source exhausted < budget)", flush=True)


_FN = ["get_weather", "search_web", "read_file", "run_sql", "send_email", "list_dir"]
_KEY = ["city", "query", "path", "table", "to", "limit", "format", "units", "id", "name"]
_VAL = ["Astana", "kazakh nlp", "/src/main.py", "users", "a@b.kz", "10", "json", "metric"]


def synth_agentic(w, budget):
    """Generate varied structural text rich in JSON / markdown / diff / tool-call / path atoms.
    Loops until `budget` chars written (so BPE gets enough coverage to learn the atoms)."""
    wrote = 0
    i = 0
    while wrote < budget:
        i += 1
        fn = _FN[i % len(_FN)]; k1 = _KEY[i % len(_KEY)]; k2 = _KEY[(i + 3) % len(_KEY)]
        v1 = _VAL[i % len(_VAL)]; v2 = _VAL[(i + 2) % len(_VAL)]
        blocks = [
            '<|im_start|><|assistant|><|tool_call|>{"name": "%s", "arguments": {"%s": "%s", "%s": "%s"}}'
            '<|/tool_call|><|im_end|>\n' % (fn, k1, v1, k2, v2),
            '{"role": "assistant", "content": null, "tool_calls": [{"id": "call_%d", "type": "function", '
            '"function": {"name": "%s", "arguments": "{\\"%s\\": \\"%s\\"}"}}]}\n' % (i, fn, k1, v1),
            '{"%s": "%s", "%s": %d, "ok": true, "items": ["%s", "%s"], "meta": null}\n' % (k1, v1, k2, i, v1, v2),
            '### Section %d\n\n- bullet a\n- bullet b\n1. step one\n2. step two\n\n'
            '| name | value |\n|------|-------|\n| %s | %d |\n\n```json\n{"%s": "%s"}\n```\n' % (i, k1, i, k2, v2),
            '```python\ndef %s(%s):\n    return {"%s": %s}\n```\n' % (fn, k1, k2, k1),
            'diff --git a/%s b/%s\n@@ -%d,3 +%d,4 @@\n-old_line = %d\n+new_line = %d\n+added = %d\n'
            % (v1, v1, i, i, i, i + 1, i + 2),
            'See https://github.com/org/repo/blob/main/%s and ./lib/%s.js (file %s)\n' % (v1, k1, v1),
            'Thought: call %s.\nAction: %s\nAction Input: {"%s": "%s"}\nObservation: ok\nFinal Answer: done\n'
            % (fn, fn, k1, v1),
            '<thinking>\nNeed to %s with %s=%s then format as json.\n</thinking>\n' % (fn, k1, v1),
        ]
        for b in blocks:
            w.write(b); wrote += len(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/root/til/exp062/sample")
    ap.add_argument("--gb", type=float, default=12.0)
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    total = a.gb * 1e9
    for dom in ["kk", "en", "ru", "code", "math"]:
        dump_domain(dom, DIRS[dom], total * SHARES[dom], a.out)

    # agentic: prefer REAL datasets (agentic_real.txt from build_agentic_real.py); else synth
    agf = Path(a.out) / "agentic.txt"
    abudget = total * SHARES["agentic"]
    wrote = 0
    real = Path("/root/til/exp062/agentic_real.txt")
    with open(agf, "w", encoding="utf-8") as w:
        if real.exists() and real.stat().st_size > 1e6:
            with open(real, encoding="utf-8") as r:
                for line in r:
                    w.write(line); wrote += len(line)
                    if wrote >= abudget:
                        break
            print(f"[agentic] REAL {wrote/1e9:.3f} GB from {real}", flush=True)
            if wrote < abudget * 0.8:                      # top up if real ran short
                synth_agentic(w, abudget - wrote)
        else:
            synth_agentic(w, abudget)
            print(f"[agentic] synth {abudget/1e9:.2f} GB (no agentic_real.txt)", flush=True)
    print("=== sample built ===")


if __name__ == "__main__":
    main()
