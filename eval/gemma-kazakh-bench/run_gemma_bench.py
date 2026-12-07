#!/usr/bin/env python3
"""exp052 Gemma Kazakh benchmark — multi-task, one model per invocation.

Tasks:
  understanding : MC accuracy on kazakh-dastur-mc + kk-socio-cultural-bench-mc
  gec           : Kazakh grammar correction on sozkz-corpus-gec-benchmark-kk-v1

Fast path: per-model chat template (apply_chat_template, tokenize=False, strip
leading <bos>) -> llm.generate text -> GPU-bound (no multimodal processor).
Deterministic greedy. Writes results/<task>_<model>.json.
"""
import argparse, json, os, re, time
from datasets import load_dataset
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

LETTERS = ["A", "B", "C", "D"]
HEAD = "Сұраққа дұрыс жауапты таңда. Тек бір әріппен жауап бер (A, B, C немесе D)."
GEC_INSTR = ("Мәтіндегі грамматикалық, орфографиялық, пунктуациялық және сөз қолданысындағы "
             "қателерді түзет. Мағынаны өзгертпе. Егер мәтін дұрыс болса, оны өзгеріссіз қайтар. "
             "Тек түзетілген мәтінді қайтар.")

def mc_prompt(q, opts, ctx=None):
    s = HEAD + "\n\n"
    if ctx: s += f"Мәтін: {ctx[:1200]}\n\n"
    s += f"Сұрақ: {q}\n" + "".join(f"{L}) {o}\n" for L, o in zip(LETTERS, opts))
    return s + "\nЖауап:"

def parse_letter(t):
    t = re.sub(r"<think>.*?</think>", " ", t or "", flags=re.S)  # strip reasoning
    m = re.search(r"[ABCD]", t.upper()); return m.group(0) if m else None

def chat_texts(tok, users):
    out = []
    for u in users:
        msg = [{"role": "user", "content": u}]
        try:  # Qwen3 / reasoning models: disable thinking for direct answers
            t = tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            t = tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        out.append(t[5:] if t.startswith("<bos>") else t)
    return out

def gen(llm, tok, users, max_tokens):
    outs = llm.generate(chat_texts(tok, users), SamplingParams(temperature=0, max_tokens=max_tokens), use_tqdm=False)
    return [o.outputs[0].text for o in outs]

# ---------- understanding ----------
def task_understanding(llm, tok, socio_n):
    dastur = [{"q": r["Question"], "opts": [r["Option A"], r["Option B"], r["Option C"], r["Option D"]],
               "ctx": r.get("Text"), "gold": (r["Correct Answer"] or "").strip()[:1]}
              for r in load_dataset("kz-transformers/kazakh-dastur-mc", split="test")]
    sd = load_dataset("kz-transformers/kk-socio-cultural-bench-mc", split="train")
    socio = []
    for r in sd:
        g = str(r.get("answer", "")).strip()
        if g not in LETTERS:
            for L in LETTERS:
                if str(r.get(L, "")).strip() == g: g = L; break
        socio.append({"q": r["question"], "opts": [r["A"], r["B"], r["C"], r["D"]], "ctx": None, "gold": g[:1]})
    socio = socio[:socio_n]
    res = {}
    for name, rows in [("dastur_mc", dastur), ("socio_mc", socio)]:
        gens = gen(llm, tok, [mc_prompt(r["q"], r["opts"], r["ctx"]) for r in rows], 5)
        acc = sum(parse_letter(g) == r["gold"] for r, g in zip(rows, gens))
        res[name] = round(100 * acc / len(rows), 1)
    res["macro"] = round((res["dastur_mc"] + res["socio_mc"]) / 2, 1)
    return res

# ---------- gec ----------
def task_gec(llm, tok):
    import sacrebleu
    ds = load_dataset("stukenov/sozkz-corpus-gec-benchmark-kk-v1")
    res = {}
    for split in ("test", "organic_social", "synthetic"):
        if split not in ds: continue
        rows = list(ds[split])
        users = [f"{GEC_INSTR}\n\nМәтін: {r['input']}" for r in rows]
        gens = gen(llm, tok, users, 96)
        preds = [g.strip().split("\n")[0].strip() for g in gens]
        golds = [r["target"] for r in rows]
        em = sum(p == g for p, g in zip(preds, golds))
        chrf = sacrebleu.corpus_chrf(preds, [golds]).score
        res[split] = {"n": len(rows), "exact_match": round(100 * em / len(rows), 1), "chrf": round(chrf, 1)}
    return res

# ---------- translation en->kk ----------
def task_translation(llm, tok, n):
    import sacrebleu
    ds = load_dataset("stukenov/ekitil-parallel-kkru-v2", split="train", streaming=True)
    ens, kks = [], []
    for r in ds:
        e, k = r.get("en"), r.get("kk")
        if e and k and 20 < len(e) < 400 and 20 < len(k) < 500:
            ens.append(e); kks.append(k)
        if len(ens) >= n: break
    users = [f"Берілген ағылшын мәтінін қазақ тіліне аудар. Тек аударманы жаз.\n\n{e}" for e in ens]
    gens = gen(llm, tok, users, 256)
    preds = [g.strip().split("\n")[0].strip() for g in gens]
    return {"n": len(ens), "chrf": round(sacrebleu.corpus_chrf(preds, [kks]).score, 1),
            "bleu": round(sacrebleu.corpus_bleu(preds, [kks]).score, 1)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--task", choices=["understanding", "gec", "translation", "all"], required=True)
    ap.add_argument("--trans_n", type=int, default=500)
    ap.add_argument("--socio_n", type=int, default=1000)
    ap.add_argument("--mem", type=float, default=0.9)
    ap.add_argument("--maxlen", type=int, default=4096)
    ap.add_argument("--tp", type=int, default=1)
    a = ap.parse_args()
    os.makedirs("results", exist_ok=True)
    print(f"[{a.model}] task={a.task}", flush=True)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(a.model)
    llm = LLM(model=a.model, dtype="bfloat16", max_model_len=a.maxlen,
              gpu_memory_utilization=a.mem, enforce_eager=True, tensor_parallel_size=a.tp)
    if a.task == "all":
        out = {}
        for nm, fn in [("understanding", lambda: task_understanding(llm, tok, a.socio_n)),
                       ("gec", lambda: task_gec(llm, tok)),
                       ("translation", lambda: task_translation(llm, tok, a.trans_n))]:
            try: out[nm] = fn()
            except Exception as e: out[nm] = {"error": str(e)[:120]}
    elif a.task == "understanding": out = task_understanding(llm, tok, a.socio_n)
    elif a.task == "gec": out = task_gec(llm, tok)
    else: out = task_translation(llm, tok, a.trans_n)
    row = {"model": a.model, "task": a.task, "result": out, "sec": round(time.time() - t0, 1)}
    print("RESULT " + json.dumps(row, ensure_ascii=False), flush=True)
    json.dump(row, open(f"results/{a.task}_{a.model.split('/')[-1]}.json", "w"), ensure_ascii=False, indent=2)
    print("DONE", flush=True)

if __name__ == "__main__":
    main()
