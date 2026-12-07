#!/usr/bin/env python3
"""Inspect a saved HTML page: visible-text length, sample, and download hints.
Usage: inspect_page.py <file.html>"""
import re
import sys

h = open(sys.argv[1], encoding="utf-8", errors="ignore").read()
print("file bytes:", len(h))
body = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", h, flags=re.S | re.I)
t = re.sub(r"<[^>]+>", " ", body)
t = re.sub(r"\s+", " ", t).strip()
print("visible text chars:", len(t))
print("FIRST 500:", t[:500])
print("LAST 300:", t[-300:])

print("--- download / file hints in raw html ---")
pats = [r"down[\w./?=-]{0,40}", r"locref[\w./?=-]{0,40}",
        r"\.docx?\b", r"\.rar\b", r"\.zip\b", r"\.pdf\b",
        r"getfile[\w./?=-]{0,40}", r"download[\w./?=-]{0,40}",
        r"скачать[\w ]{0,20}", r"жүкте[\w ]{0,20}", r"читать[\w ]{0,20}"]
seen = {}
for p in pats:
    for m in re.findall(p, h, re.I):
        seen[m.lower()] = seen.get(m.lower(), 0) + 1
for k, v in sorted(seen.items(), key=lambda x: -x[1])[:20]:
    print("  %4d  %s" % (v, k))
