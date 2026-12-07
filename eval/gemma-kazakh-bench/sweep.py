#!/usr/bin/env python3
"""exp052 — sweep a Kazakh benchmark task across many open multilingual LLMs.

Greedy GPU-pool scheduler (8 H200s) -> all GPUs busy. Smallest-first.
CRITICAL: deletes each model's HF cache right after eval (disk safety) and
writes a live leaderboard after every model, so partial results survive any
interruption. Resumable (skips models with an existing result file).
"""
import argparse, json, os, subprocess, time, shutil, glob

REGISTRY = [
    ("Qwen/Qwen2.5-0.5B-Instruct", 0.5), ("Qwen/Qwen2.5-1.5B-Instruct", 1.5),
    ("Qwen/Qwen2.5-3B-Instruct", 3), ("Qwen/Qwen2.5-7B-Instruct", 7),
    ("Qwen/Qwen2-0.5B-Instruct", 0.5), ("Qwen/Qwen2-1.5B-Instruct", 1.5), ("Qwen/Qwen2-7B-Instruct", 7),
    ("Qwen/Qwen3-0.6B", 0.6), ("Qwen/Qwen3-1.7B", 1.7), ("Qwen/Qwen3-4B-Instruct-2507", 4), ("Qwen/Qwen3-8B", 8),
    ("meta-llama/Llama-3.2-1B-Instruct", 1), ("meta-llama/Llama-3.2-3B-Instruct", 3),
    ("meta-llama/Llama-3.1-8B-Instruct", 8),
    ("mistralai/Mistral-7B-Instruct-v0.3", 7), ("mistralai/Ministral-8B-Instruct-2410", 8),
    ("CohereForAI/aya-expanse-8b", 8), ("microsoft/Phi-4-mini-instruct", 3.8),
    ("Qwen/Qwen2.5-14B-Instruct", 14), ("Qwen/Qwen2.5-32B-Instruct", 32),
    ("Qwen/Qwen2.5-72B-Instruct", 72), ("meta-llama/Llama-3.3-70B-Instruct", 70),
    ("mistralai/Mixtral-8x7B-Instruct-v0.1", 47), ("mistralai/Mixtral-8x22B-Instruct-v0.1", 141),
    ("meta-llama/Llama-4-Scout-17B-16E-Instruct", 109),
]

def tp_for(b):
    return 1 if b <= 40 else (2 if b <= 90 else 4)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="all")
    ap.add_argument("--max_b", type=float, default=200)
    ap.add_argument("--ngpu", type=int, default=8)
    ap.add_argument("--timeout", type=int, default=2700)
    ap.add_argument("--keep_cache", action="store_true")
    a = ap.parse_args()
    HF_HOME = "/data/slm/gemma_eval/cache"
    os.makedirs("results", exist_ok=True); os.makedirs("logs", exist_ok=True)
    env_base = dict(os.environ)
    env_base.update(HF_TOKEN=os.environ["HF_TOKEN"], HF_HOME=HF_HOME,
                    VLLM_USE_FLASHINFER_SAMPLER="0", VLLM_ATTENTION_BACKEND="FLASH_ATTN",
                    TOKENIZERS_PARALLELISM="false")
    models = list(REGISTRY)
    if os.path.exists("registry.json"):
        seen = {m for m, _ in models}
        for d in json.load(open("registry.json")):
            if d["id"] not in seen: models.append((d["id"], d["params_b"])); seen.add(d["id"])
    models = sorted([(m, b) for m, b in models if b <= a.max_b], key=lambda x: x[1])
    free = list(range(a.ngpu)); running = []; todo = list(models)
    print(f"sweep task={a.task} models={len(todo)} gpus={a.ngpu}", flush=True)

    def disk_pct():
        s = os.statvfs("/data"); return 100 * (1 - s.f_bavail / s.f_blocks)

    def rm_cache(model):
        if a.keep_cache: return
        d = os.path.join(HF_HOME, "hub", "models--" + model.replace("/", "--"))
        shutil.rmtree(d, ignore_errors=True)
        for lk in glob.glob(d + "*.lock"):
            try: os.remove(lk)
            except OSError: pass

    def write_board():
        rows = []
        for f in glob.glob(f"results/{a.task}_*.json"):
            try:
                d = json.load(open(f)); r = d.get("result", {})
                u = r.get("understanding", {}); g = r.get("gec", {}); t = r.get("translation", {})
                rows.append({"model": d["model"],
                             "understand": u.get("macro") if isinstance(u, dict) else None,
                             "gec_chrf": (g.get("test", {}) or {}).get("chrf") if isinstance(g, dict) else None,
                             "trans_chrf": t.get("chrf") if isinstance(t, dict) else None})
            except Exception: pass
        rows.sort(key=lambda x: x["understand"] if x["understand"] is not None else -1, reverse=True)
        json.dump(rows, open("results/LEADERBOARD.json", "w"), ensure_ascii=False, indent=1)
        with open("results/LEADERBOARD.md", "w") as o:
            o.write(f"# Kazakh LLM leaderboard ({len(rows)} models) — {time.strftime('%Y-%m-%d %H:%M')}\n\n")
            o.write("| # | model | understand_macro | gec_chrf | trans_chrf |\n|--|--|--|--|--|\n")
            for i, r in enumerate(rows, 1):
                o.write(f"| {i} | {r['model']} | {r['understand']} | {r['gec_chrf']} | {r['trans_chrf']} |\n")

    def launch(model, b):
        tp = min(tp_for(b), a.ngpu)
        if len(free) < tp: return False
        nm = model.split("/")[-1]
        if os.path.exists(f"results/{a.task}_{nm}.json"):
            print(f"SKIP {nm}", flush=True); rm_cache(model); return True
        gpus = [free.pop(0) for _ in range(tp)]
        env = dict(env_base); env["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, gpus))
        lf = open(f"logs/{a.task}_{nm}.log", "w")
        p = subprocess.Popen(["/data/slm/gemma_eval/.venv/bin/python", "run_gemma_bench.py",
                              "--model", model, "--task", a.task, "--mem", "0.92", "--tp", str(tp)],
                             cwd="/data/slm/gemma_eval", env=env, stdout=lf, stderr=subprocess.STDOUT)
        running.append((p, gpus, model, nm, time.time(), lf))
        print(f"LAUNCH {nm} gpus={gpus} tp={tp} ({b}B) disk={disk_pct():.0f}%", flush=True)
        return True

    while todo or running:
        i = 0
        while i < len(todo):
            if launch(*todo[i]): todo.pop(i)
            else: i += 1
        time.sleep(5)
        for t in running[:]:
            p, gpus, model, nm, t0, lf = t
            if p.poll() is not None or time.time() - t0 > a.timeout:
                if p.poll() is None: p.kill(); print(f"TIMEOUT {nm}", flush=True); time.sleep(3)
                lf.close(); free.extend(sorted(gpus)); running.remove(t)
                ok = os.path.exists(f"results/{a.task}_{nm}.json")
                rm_cache(model)          # <-- free disk after every model
                write_board()            # <-- persist live leaderboard
                print(f"REAP {nm} -> {'ok' if ok else 'FAIL'} ({time.time()-t0:.0f}s) disk={disk_pct():.0f}% done={len(glob.glob(f'results/{a.task}_*.json'))}", flush=True)
    write_board()
    print("SWEEP_DONE", flush=True)

if __name__ == "__main__":
    main()
