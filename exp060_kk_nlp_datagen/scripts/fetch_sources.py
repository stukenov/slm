#!/usr/bin/env python3
"""exp060 Phase-0: fetch grounding datasets to data/sources/ + manifest.json. CPU only."""
import os, json, traceback
from datasets import load_dataset

OUT = "/data/slm/exp060_kk_nlp_datagen/data/sources"
SETS = [
    "kz-transformers/multidomain-kazakh-dataset",
    "kz-transformers/arena-offline-qa",
    "kz-transformers/law-mc-codex",
    "kz-transformers/kazakh-constitution-mc",
    "kz-transformers/kazakh-unified-national-testing-mc",
    "kz-transformers/kazakh-dastur-mc",
    "kz-transformers/kk-socio-cultural-bench-mc",
    "kz-transformers/mmlu-translated-kk",
    "AishaSailau/kazakh-news-summary",
    "AishaSailau/kazakh-news-insights",
    "AishaSailau/kazakh-news-overview",
    "AishaSailau/kazakh-news-keyfinding",
    "AmanMussa/kazakh-instruction-v2",
]

def main():
    os.makedirs(OUT, exist_ok=True)
    man = []
    for repo in SETS:
        try:
            d = load_dataset(repo)
            info = {s: d[s].num_rows for s in d}
            cols = d[list(d)[0]].column_names
            safe = repo.replace("/", "__")
            for s in d:
                d[s].to_parquet(os.path.join(OUT, f"{safe}__{s}.parquet"))
            man.append({"repo": repo, "splits": info, "cols": cols})
            print(f"OK {repo} {info} cols={cols}", flush=True)
        except Exception as e:
            man.append({"repo": repo, "error": str(e)[:160]})
            print(f"ERR {repo}: {str(e)[:160]}", flush=True)
    json.dump(man, open(os.path.join(OUT, "manifest.json"), "w"), ensure_ascii=False, indent=2)
    ok = sum(1 for m in man if "splits" in m)
    rows = sum(sum(m["splits"].values()) for m in man if "splits" in m)
    print(f"FETCH_DONE ok={ok}/{len(SETS)} total_rows={rows}", flush=True)

if __name__ == "__main__":
    main()
