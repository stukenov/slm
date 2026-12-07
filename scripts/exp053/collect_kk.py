#!/usr/bin/env python3
"""exp053 — collect raw Kazakh corpus from HuggingFace → sharded jsonl.gz.

HF-first. Streams each source (no full snapshot download), extracts a text field,
light-normalizes, keeps only docs with Cyrillic/KK letters, writes per-block shards,
tracks volume, and is resumable per source (a finished source is skipped on re-run).

Run on kaznu (see setup_kaznu.sh). Designed to survive long runs under screen/tmux.

  python3 collect_kk.py --out /root/til/exp053_kk_raw            # all sources
  python3 collect_kk.py --only kk_literature,wiki_kk --max-docs 1000   # smoke
"""
import argparse, gzip, json, re, sys, time, traceback
from pathlib import Path

try:
    import yaml
    from datasets import load_dataset
except ImportError:
    sys.exit("missing deps → pip install datasets pyyaml huggingface_hub zstandard")

# KK-specific + Cyrillic + latin letters; a doc with none of these is junk/markup.
HAS_LETTERS = re.compile(r"[әғқңөұүһіa-zа-яё]", re.IGNORECASE)
# KK-distinctive letters — used to score "is this actually Kazakh, not pure Russian".
KK_CHARS = re.compile(r"[әғқңөұүһі]", re.IGNORECASE)
TEXT_FIELDS = ["text", "content", "raw_content", "article", "body", "document",
               "sentence", "paragraph", "review"]
INSTR_COMBOS = [("instruction", "input", "output"), ("prompt", "response"),
                ("question", "answer"), ("instruction", "output")]


def pick_text(ex, override):
    if override and isinstance(ex.get(override), str):
        return ex[override]
    for combo in INSTR_COMBOS:
        if all(k in ex for k in combo):
            return "\n".join(str(ex[k]) for k in combo if ex.get(k))
    for f in TEXT_FIELDS:
        v = ex.get(f)
        if isinstance(v, str) and v.strip():
            return v
    strs = [(k, v) for k, v in ex.items() if isinstance(v, str)]
    return max(strs, key=lambda kv: len(kv[1]))[1] if strs else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(Path(__file__).parent / "sources_kk.yaml"))
    ap.add_argument("--out", default="/root/til/exp053_kk_raw")
    ap.add_argument("--only", default=None, help="comma-separated source names")
    ap.add_argument("--max-docs", type=int, default=0, help="0 = all (per source)")
    ap.add_argument("--min-chars", type=int, default=20)
    args = ap.parse_args()

    sources = yaml.safe_load(open(args.manifest))["sources"]
    if args.only:
        want = set(args.only.split(","))
        sources = [s for s in sources if s["name"] in want]

    out = Path(args.out)
    (out / "_state").mkdir(parents=True, exist_ok=True)

    for s in sources:
        name = s["name"]
        cap = int(s.get("max_docs") or args.max_docs or 0)  # per-source cap (0 = all)
        state_f = out / "_state" / f"{name}.json"
        if state_f.exists() and not cap:
            prev = json.load(open(state_f))
            if prev.get("status") == "done":
                print(f"[skip] {name} (done: {prev.get('docs',0):,} docs)")
                continue
        (out / s["block"]).mkdir(parents=True, exist_ok=True)
        shard = out / s["block"] / f"{name}.jsonl.gz"
        st = {"name": name, "repo": s["repo"], "config": s.get("config"),
              "block": s["block"], "status": "running", "docs": 0, "kk_docs": 0,
              "chars": 0, "words": 0, "started": time.time(), "error": None}
        print(f"[start] {name}  {s['repo']} cfg={s.get('config')} "
              f"split={s.get('split','train')} block={s['block']}", flush=True)
        try:
            kw = {"streaming": True, "split": s.get("split", "train")}
            if s.get("trust_remote_code"):
                kw["trust_remote_code"] = True
            ds = load_dataset(s["repo"], s.get("config"), **kw)
            with gzip.open(shard, "wt", encoding="utf-8") as w:
                for ex in ds:
                    if cap and st["docs"] >= cap:
                        break
                    t = pick_text(ex, s.get("text_field")).strip()
                    if len(t) < args.min_chars or not HAS_LETTERS.search(t):
                        continue
                    is_kk = bool(KK_CHARS.search(t))
                    w.write(json.dumps({"text": t, "source": name,
                                        "block": s["block"], "kk": is_kk},
                                       ensure_ascii=False) + "\n")
                    st["docs"] += 1
                    st["kk_docs"] += is_kk
                    st["chars"] += len(t)
                    st["words"] += t.count(" ") + 1
                    if st["docs"] % 50000 == 0:
                        print(f"  {name}: {st['docs']:,} docs  "
                              f"{st['chars']/1e9:.2f} Gchar  kk={st['kk_docs']/max(st['docs'],1):.0%}",
                              flush=True)
                        json.dump(st, open(state_f, "w"))
            st["status"] = "done"
        except Exception as e:
            st["status"] = "error"
            st["error"] = f"{type(e).__name__}: {e}"
            print(f"[ERR] {name}: {st['error']}", file=sys.stderr)
            traceback.print_exc()
        st["finished"] = time.time()
        st["est_tokens"] = int(st["words"] * 1.6)  # rough; real count at exp056/057
        json.dump(st, open(state_f, "w"), ensure_ascii=False, indent=2)
        print(f"[done] {name}: docs={st['docs']:,} kk={st['kk_docs']:,} "
              f"chars={st['chars']/1e9:.2f}G est_tok~{st['est_tokens']/1e6:.0f}M "
              f"status={st['status']}", flush=True)

    # ---- summary across all collected state ----
    tot = {"docs": 0, "chars": 0, "est_tokens": 0}
    rows = []
    for f in sorted((out / "_state").glob("*.json")):
        d = json.load(open(f))
        rows.append(d)
        for k in tot:
            tot[k] += d.get(k, 0)
    print("\n=== exp053 KK collection summary ===")
    for d in rows:
        print(f"  {d['name']:<32} {d['block']:<10} {d['status']:<6} "
              f"docs={d['docs']:>11,}  est_tok~{d.get('est_tokens',0)/1e6:>8.0f}M")
    print(f"  TOTAL est_tokens ~ {tot['est_tokens']/1e9:.2f}B  "
          f"({tot['chars']/1e9:.1f} Gchar, {tot['docs']:,} docs)  "
          f"[target 45B clean / floor 32B]")


if __name__ == "__main__":
    main()
