#!/usr/bin/env python3
"""Verify surak Q&A pages: are all answers captured server-side (no JS/pagination loss)?"""
import glob
import os
import random
import re
import sys

os.chdir(sys.argv[1] if len(sys.argv) > 1 else ".")
files = glob.glob("*/index.html")
print("total question pages on disk:", len(files))
random.seed(1)
sample = random.sample(files, min(4000, len(files)))

best = (0, None)
dist = {}
paginated = 0
zero_ans = 0
for f in sample:
    try:
        h = open(f, encoding="utf-8", errors="ignore").read()
    except Exception:
        continue
    n_text = h.count('itemprop="text"')          # 1 question + N answers
    answers = max(0, n_text - 1)
    dist[answers] = dist.get(answers, 0) + 1
    if answers == 0:
        zero_ans += 1
    if re.search(r'qa-page-links|qa-page-next|[?&]start=\d+', h):
        paginated += 1
    if n_text > best[0]:
        best = (n_text, f)

print("pages sampled:", len(sample))
print("pages with answer pagination markers:", paginated)
print("pages with 0 answers:", zero_ans,
      "(%.1f%%)" % (100.0 * zero_ans / len(sample)))
print("answers-per-page distribution (answers -> #pages):",
      dict(sorted(dist.items())[:15]))
print("max itemprop=text on one page:", best, "=> %d answers" % (best[0] - 1))

# deep-inspect the richest page
f = best[1]
h = open(f, encoding="utf-8", errors="ignore").read()
print("\n=== richest page:", f, "===")
declared = re.findall(r'(\d+)\s*(?:жауап|ответ|[Aa]nswer)', h)
print("declared-answer numbers found in text:", declared[:5])
# extract answer texts via itemprop=text spans/divs
blocks = re.findall(r'itemprop="text"[^>]*>(.*?)</', h, re.S)
print("itemprop=text blocks extracted:", len(blocks))
for i, b in enumerate(blocks[:6]):
    t = re.sub(r'<[^>]+>', ' ', b)
    t = re.sub(r'\s+', ' ', t).strip()
    print(" block[%d]: %s" % (i, t[:160]))
