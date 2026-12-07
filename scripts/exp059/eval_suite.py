#!/usr/bin/env python3
"""exp059 — eval suite scaffold (RUNS OFF-KAZNU, needs the exp058 model).

Closes current-state gaps: kk morphology, code, math, hallucination, latency, multilingual.
This is the harness skeleton wired to the benchmark table in
configs/experiments/exp059_eval_suite.yaml; real runs happen on the machine that holds
the trained model (handoff via HF). kaznu only prepares this code.

  python3 eval_suite.py --model TilQazyna/Til-core-llama-1b1-kkrumix-base-v1 --tokenizer TilQazyna/Til-vocab-morphbpe-96k-kkrumix-v1
"""
import argparse, json, sys, time


def fertility_report(tok, samples):
    """tokens/word per language vs gate (<2.0 kk / <1.6 ru / <1.4 en). Runs with tokenizer only."""
    out = {}
    for lang, texts in samples.items():
        nw = sum(len(t.split()) for t in texts)
        nt = sum(len(tok.encode(t).ids) for t in texts)
        out[lang] = round(nt / max(nw, 1), 3)
    return out


BENCHES = {
    "kk_morphology": "segmentation / suffix agreement / wordforms — distinguishing gate (NEW set)",
    "code": "HumanEval/MBPP-style + kk/ru/en code explanations (adapt)",
    "math": "GSM8K-style kk/ru/en, stepwise + LaTeX (adapt)",
    "hallucination": "factual probes + correct refusals (NEW)",
    "latency_cost": "tokens/s, RAM on CPU / Apple Metal(CoreML) / GPU (NEW; ties exp051/QazSync)",
    "multilingual_baseline": "BPB/NER/sentiment/Belebele/SIB200 (reuse eval_*.py)",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", default="exp059_results.json")
    args = ap.parse_args()

    results = {"model": args.model, "tokenizer": args.tokenizer, "benchmarks": {}}
    print("exp059 eval harness — benchmarks to run (off-site, needs model):")
    for name, desc in BENCHES.items():
        results["benchmarks"][name] = {"desc": desc, "status": "TODO"}
        print(f"  - {name}: {desc}")

    # Tokenizer-only check works even before the model exists:
    try:
        from tokenizers import Tokenizer
        from huggingface_hub import hf_hub_download
        path = args.tokenizer if args.tokenizer.endswith(".json") else \
            hf_hub_download(args.tokenizer, "tokenizer.json", repo_type="dataset")
        tok = Tokenizer.from_file(path)
        samples = {
            "kk": ["Кітаптарымыздан көп нәрсе үйрендік.", "Мектептердегі оқушылар емтиханға дайындалып жатыр."],
            "ru": ["Мы многому научились из наших книг.", "Ученики готовятся к экзаменам."],
            "en": ["We learned a lot from our books.", "The students are preparing for exams."],
        }
        results["benchmarks"]["fertility"] = {"tokens_per_word": fertility_report(tok, samples),
                                              "gate": {"kk": 2.0, "ru": 1.6, "en": 1.4}}
        print("\nfertility (tokenizer-only):", results["benchmarks"]["fertility"])
    except Exception as e:
        print(f"[fertility skipped] {e}", file=sys.stderr)

    json.dump(results, open(args.out, "w"), ensure_ascii=False, indent=2)
    print(f"\nwrote {args.out}  (real benchmark runs: see exp059 config + WHITEPAPER after exp058)")


if __name__ == "__main__":
    main()
