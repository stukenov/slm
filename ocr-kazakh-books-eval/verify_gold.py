import re, statistics
from pathlib import Path
from jiwer import cer, wer

BOOKS = ["book_1106063", "book_1106087"]
START, N = 3, 10
MODELS = ["gemma-4-26b-a4b-it", "google_gemma-4-31b-it", "qwen_qwen3-vl-8b-instruct"]

def pp(t):
    if not t: return ""
    t = t.replace("\r\n", "\n").strip()
    t = re.sub(r'[ \t]+', ' ', t)
    t = re.sub(r'\n\s*\n', '\n\n', t)
    return t

base = Path(__file__).parent
gold = base / "3-gold"          # my (Fable) reference
gem  = base / "1-eval"          # gemini + manual reference
hyp  = base / "2-model_res"

def read(p):
    return pp(p.read_text(encoding="utf-8")) if p.exists() else None

# ---- 1. agreement: my gold vs gemini gold ----
print("="*60)
print("1) MY GOLD  vs  1-eval (Gemini+manual)  — reference agreement")
print("="*60)
agree = []
for b in BOOKS:
    for p in range(START, START+N):
        fn = f"{b}_{p:04d}.md"
        g = read(gold / f"{b}_eval" / fn)
        e = read(gem  / f"{b}_eval" / fn)
        if g and e:
            c = cer(g, e)*100; w = wer(g, e)*100
            agree.append(c)
            print(f"  {fn}: CER {c:6.2f}%  WER {w:6.2f}%")
print(f"  --> mean CER {statistics.mean(agree):.2f}%  median {statistics.median(agree):.2f}%  max {max(agree):.2f}%")

# ---- 2. models scored against MY gold ----
print("\n" + "="*60)
print("2) MODELS scored against MY GOLD (independent)")
print("="*60)
print(f"{'model':28} {'mean CER':>9} {'median':>7} {'mean WER':>9} {'maxpg':>7}")
for m in MODELS:
    cers, wers = [], []
    for b in BOOKS:
        for p in range(START, START+N):
            fn = f"{b}_{p:04d}.md"
            g = read(gold / f"{b}_eval" / fn)
            h = read(hyp / f"results_{b}_{m}" / fn)
            if g and h:
                cers.append(cer(g, h)*100); wers.append(wer(g, h)*100)
    print(f"{m:28} {statistics.mean(cers):8.2f}% {statistics.median(cers):6.2f}% {statistics.mean(wers):8.2f}% {max(cers):6.2f}%")
