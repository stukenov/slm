#!/usr/bin/env python3
"""Print collection status for an exp0XX raw output dir. Usage: status.py [OUT_DIR]"""
import json, glob, sys
out = sys.argv[1] if len(sys.argv) > 1 else "/root/til/exp053_kk_raw"
tot = {"docs": 0, "chars": 0, "est_tokens": 0}
rows = sorted(glob.glob(out + "/_state/*.json"))
for f in rows:
    d = json.load(open(f))
    for k in tot:
        tot[k] += d.get(k, 0)
    print("  %-22s %-9s %-7s docs=%11d  est_tok~%8.0fM%s" % (
        d.get("name", "?"), d.get("block", "?"), d.get("status", "?"),
        d.get("docs", 0), d.get("est_tokens", 0) / 1e6,
        ("  ERR: " + str(d.get("error"))[:60]) if d.get("status") == "error" else ""))
print("  %-22s %-9s %-7s docs=%11d  est_tok~%8.2fB" % (
    "TOTAL", "", "", tot["docs"], tot["est_tokens"] / 1e9))
print("  (%.1f Gchar on disk-state)" % (tot["chars"] / 1e9))
