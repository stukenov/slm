#!/usr/bin/env python3
"""Refresh the DATA array in til-leaderboard.html from the live sweep results.
Reads /tmp/lb.json (server LEADERBOARD.json) + /tmp/reg.json (registry params),
merges fixed Gemma rows, rewrites the DATA=[...] block in place.
"""
import json, re, os

HTML = "/Users/sakentukenov/super-nitec/til-leaderboard.html"
GEMMA = [  # tested separately, fixed
 ("google/gemma-3-27b-it",81.8,89.4,46.6,27),("google/gemma-4-26B-A4B-it",81.1,93.0,46.9,26),
 ("google/gemma-4-31B-it",80.8,94.2,8.1,31),("google/gemma-4-E4B-it",80.0,93.3,44.2,4),
 ("google/gemma-3-12b-it",79.5,90.7,43.9,12),("google/gemma-3-4b-it",71.8,89.6,36.2,4),
 ("google/gemma-4-E2B-it",70.0,95.3,26.3,2),("google/gemma-2-2b-it",68.2,76.0,14.8,2),
 ("google/gemma-2b-it",47.7,87.9,8.9,2),("google/gemma-3-1b-it",47.6,58.7,9.7,1),
 ("google/gemma-3-270m-it",1.8,76.6,0.0,0.27),
]
def parse_p(mid):
    s=mid.lower()
    mo=re.findall(r"(\d+)x(\d+(?:\.\d+)?)b",s)
    if mo: return float(mo[0][0])*float(mo[0][1])
    mo=re.findall(r"(\d+(?:\.\d+)?)\s*b\b",s)
    if mo: return max(float(x) for x in mo)
    mo=re.findall(r"(\d+)m\b",s)
    if mo: return round(float(mo[0])/1000,3)
    return 1.0

reg={}
if os.path.exists("/tmp/reg.json"):
    for d in json.load(open("/tmp/reg.json")): reg[d["id"]]=d["params_b"]

rows=list(GEMMA); seen={r[0] for r in rows}
for x in json.load(open("/tmp/lb.json")):
    if x.get("understand") is None: continue
    m=x["model"]
    if m in seen: continue
    seen.add(m)
    p=reg.get(m) or parse_p(m)
    nz=lambda v: 0 if v is None else v  # None -> 0 (Python None is invalid JS)
    rows.append((m,nz(x["understand"]),nz(x["gec_chrf"]),nz(x["trans_chrf"]),round(p,3)))

body=",\n".join(f' {{model:"{m}",u:{u},g:{g},t:{t},p:{p}}}' for (m,u,g,t,p) in rows)
arr=f"const DATA=[\n{body}\n];"
html=open(HTML).read()
html=re.sub(r"const DATA=\[.*?\n\];", arr, html, count=1, flags=re.S)
open(HTML,"w").write(html)
print(f"refreshed {len(rows)} models into HTML ({len(rows)-len(GEMMA)} from sweep + {len(GEMMA)} gemma)")
