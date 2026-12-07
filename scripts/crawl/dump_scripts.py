#!/usr/bin/env python3
"""Dump <script> blocks + script srcs + context around a keyword. Usage: dump_scripts.py <file> [keyword]"""
import re
import sys

h = open(sys.argv[1], encoding="utf-8", errors="ignore").read()
kw = sys.argv[2] if len(sys.argv) > 2 else "locref"

print("=== external script srcs ===")
for m in re.findall(r'<script[^>]*\bsrc=["\']([^"\']+)["\']', h, re.I):
    print("  ", m)

print("=== inline <script> blocks (trimmed) ===")
for i, m in enumerate(re.findall(r"<script(?![^>]*src)[^>]*>(.*?)</script>", h, re.S | re.I)):
    s = m.strip()
    if not s:
        continue
    print("--- block %d (%d chars) ---" % (i, len(s)))
    print(s[:1200])

print("=== context around keyword '%s' ===" % kw)
for m in re.finditer(re.escape(kw), h, re.I):
    a = max(0, m.start() - 120)
    b = min(len(h), m.end() + 160)
    print("  ...", h[a:b].replace("\n", " "), "...")
