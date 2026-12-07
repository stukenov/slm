#!/usr/bin/env python3
"""exp064 — markdown table (fertility per language) from eval_tok.py results.

  python3 table.py outputs/exp064/results
"""
import json, sys
from pathlib import Path

from langs import ALL

rows = [json.loads(p.read_text()) for p in sorted(Path(sys.argv[1]).glob("*.json"))]
rows = [r for r in rows if "summary" in r]  # skip sample reports
rows.sort(key=lambda r: r["summary"]["core9_avg"])
short = [l.split("_")[0] for l in ALL]
print("| tokenizer | " + " | ".join(short) + " | core9 avg | parity | code c/t | roundtrip min |")
print("|---" * (len(ALL) + 5) + "|")
for r in rows:
    s = r["summary"]
    cells = [f"{r[l]['fertility']:.2f}" for l in ALL]
    print(f"| {r['spec']} | " + " | ".join(cells)
          + f" | **{s['core9_avg']:.3f}** | {s['core9_parity']:.2f} | {r['code']['chars_per_token']:.2f} | {s['roundtrip_min']:.3f} |")
