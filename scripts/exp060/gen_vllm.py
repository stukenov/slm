#!/usr/bin/env python3
"""exp060 — data-parallel offline generation on 8×H100 via vLLM.

Launches N replicas (1 model per GPU group), shards the prompt list across them, each replica
runs vLLM offline batched generation, outputs are merged. Maximizes aggregate throughput
(data-parallel, no cross-GPU overhead unless --tp > 1 for a big model).

  # 8 replicas, 1 GPU each (gemma-3-12b fits 1×H100):
  python3 gen_vllm.py --model google/gemma-3-12b-it --prompts prompts.jsonl --out gen.jsonl --gpus 8 --tp 1
  # 27b bf16 also fits 1×H100 (56GB<80) → 8 replicas too; or --tp 2 → 4 replicas for longer ctx
  python3 gen_vllm.py --model google/gemma-3-27b-it --prompts prompts.jsonl --out gen.jsonl --gpus 8 --tp 1

prompts.jsonl: one obj/line {"id": ..., "prompt": "...", "meta": {...}}
gen.jsonl:     {"id", "text": <generation>, "meta"}
"""
import argparse, json, os, sys
from pathlib import Path
from multiprocessing import Process


def worker(gpu_ids, model, tp, shard_path, out_path, max_tokens, temp, top_p):
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in gpu_ids)
    from vllm import LLM, SamplingParams
    rows = [json.loads(l) for l in open(shard_path, encoding="utf-8") if l.strip()]
    if not rows:
        return
    llm = LLM(model=model, tensor_parallel_size=tp, max_model_len=8192,
              gpu_memory_utilization=0.92, dtype="bfloat16")
    sp = SamplingParams(max_tokens=max_tokens, temperature=temp, top_p=top_p)
    outs = llm.generate([r["prompt"] for r in rows], sp)
    with open(out_path, "w", encoding="utf-8") as w:
        for r, o in zip(rows, outs):
            w.write(json.dumps({"id": r.get("id"), "text": o.outputs[0].text,
                                "meta": r.get("meta", {})}, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpus", type=int, default=8)
    ap.add_argument("--tp", type=int, default=1, help="tensor-parallel size per replica")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    a = ap.parse_args()

    n_rep = max(1, a.gpus // a.tp)
    rows = [l for l in open(a.prompts, encoding="utf-8") if l.strip()]
    tmp = Path(a.out + ".shards")
    tmp.mkdir(parents=True, exist_ok=True)
    # shard prompts round-robin across replicas
    shard_files = []
    for i in range(n_rep):
        sf = tmp / f"in_{i}.jsonl"
        with open(sf, "w", encoding="utf-8") as w:
            for l in rows[i::n_rep]:
                w.write(l)
        shard_files.append(sf)

    procs = []
    for i in range(n_rep):
        gpu_ids = list(range(i * a.tp, (i + 1) * a.tp))
        of = tmp / f"out_{i}.jsonl"
        p = Process(target=worker, args=(gpu_ids, a.model, a.tp, str(shard_files[i]),
                                         str(of), a.max_tokens, a.temp, a.top_p))
        p.start()
        procs.append((p, of))
        print(f"[replica {i}] GPUs {gpu_ids} model {a.model}", flush=True)
    for p, _ in procs:
        p.join()

    n = 0
    with open(a.out, "w", encoding="utf-8") as w:
        for _, of in procs:
            if of.exists():
                for l in open(of, encoding="utf-8"):
                    w.write(l)
                    n += 1
    print(f"=== gen done: {n:,} rows → {a.out} ===")


if __name__ == "__main__":
    main()
