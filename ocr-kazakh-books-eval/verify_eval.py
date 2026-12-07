import re
from pathlib import Path
from jiwer import cer, wer

BOOKS = ["book_1106063", "book_1106087"]
START_PAGE = 3
NUM_PAGES = 10
MODELS = ["gemma-4-26b-a4b-it", "google_gemma-4-31b-it", "qwen_qwen3-vl-8b-instruct"]

def preprocess_text(text: str) -> str:
    if not text:
        return ""
    text = text.replace("\r\n", "\n").strip()
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n\s*\n', '\n\n', text)
    return text

base = Path(__file__).parent
ref_base = base / "1-eval"
hyp_base = base / "2-model_res"

for model in MODELS:
    print(f"\n=== {model} ===")
    g_cer = g_wer = g_n = 0.0
    for book in BOOKS:
        ref_dir = ref_base / f"{book}_eval"
        hyp_dir = hyp_base / f"results_{book}_{model}"
        b_cer = b_wer = b_n = 0.0
        miss = 0
        for p in range(START_PAGE, START_PAGE + NUM_PAGES):
            fn = f"{book}_{p:04d}.md"
            rf = ref_dir / fn
            hf = hyp_dir / fn
            if not rf.exists() or not hf.exists():
                miss += 1
                continue
            ref = preprocess_text(rf.read_text(encoding="utf-8"))
            hyp = preprocess_text(hf.read_text(encoding="utf-8"))
            if not ref or not hyp:
                miss += 1
                continue
            c = cer(ref, hyp) * 100
            w = wer(ref, hyp) * 100
            b_cer += c; b_wer += w; b_n += 1
            g_cer += c; g_wer += w; g_n += 1
            print(f"  {fn}: CER {c:6.2f}%  WER {w:6.2f}%")
        if b_n:
            print(f"  -> {book} AVG  CER {b_cer/b_n:6.2f}%  WER {b_wer/b_n:6.2f}%  (n={int(b_n)}, missing={miss})")
    if g_n:
        print(f"  ===> {model} MACRO  CER {g_cer/g_n:6.2f}%  WER {g_wer/g_n:6.2f}%  (n={int(g_n)})")
