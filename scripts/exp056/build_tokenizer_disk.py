#!/usr/bin/env python3
"""exp056 — build 96K tokenizer from COLLECTED on-disk kk/ru shards + streamed en/code/math.

Avoids contention with the running collectors (exp053 streams HPLT kaz, exp054 streams
FineWeb-2 rus). kk + ru come from the shards already on disk (tolerant gzip read of the
live-appended files); en/code/math stream from uncontended HF sources. Then trains a
reversible byte-level BPE (vocab 96K), measures fertility vs gate, optionally publishes.

  python3 build_tokenizer_disk.py --out /root/til/exp056_tok \
      --kk-dir /root/til/exp053_kk_raw --ru-dir /root/til/exp054_mix_raw/ru \
      --publish TilQazyna/Til-vocab-morphbpe-96k-kkrumix-v1
"""
import argparse, glob, gzip, json, sys, time
from pathlib import Path

try:
    from datasets import load_dataset
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
except ImportError:
    sys.exit("pip install datasets tokenizers huggingface_hub")

sys.path.insert(0, str(Path(__file__).parent))
from kk_morph import morpho_line  # noqa: E402

SPECIAL = ["<pad>", "<s>", "</s>", "<unk>"]   # ids 0,1,2,3 — must match exp058
STREAM = [  # (lang, repo, config, field, trust_remote_code) — NOT touched by collectors
    ("en",   "HuggingFaceFW/fineweb-edu", "sample-10BT", "text", False),
    ("code", "codeparrot/github-code",    None,          "code", True),
    ("math", "open-web-math/open-web-math","default",    "text", False),
]


def emit(w, text, lang, budget, st, held, hold, morpho):
    """Return True when budget for this lang is reached."""
    t = text.replace("\n", " ").strip()
    if len(t) < 40:
        return False
    if st["held"] < hold:
        held.setdefault(lang, []).append(t)
        st["held"] += 1
        return False
    if morpho and lang == "kk":
        t = morpho_line(t)
    w.write(t + "\n")
    st["bytes"] += len(t) + 1
    return st["bytes"] >= budget


def from_disk(w, dirs, lang, budget, held, hold, morpho):
    st = {"bytes": 0, "held": 0}
    for d in dirs:
        for shard in sorted(glob.glob(d + "/**/*.jsonl.gz", recursive=True)):
            if "_state" in shard:
                continue
            try:                                   # tolerant: live-appended files truncate at tail
                with gzip.open(shard, "rt", encoding="utf-8") as r:
                    for line in r:
                        try:
                            doc = json.loads(line)
                        except Exception:
                            continue
                        if emit(w, doc.get("text", ""), lang, budget, st, held, hold, morpho):
                            print(f"[disk {lang}] {st['bytes']/1e6:.0f}MB (budget hit)", flush=True)
                            return
            except Exception as e:
                print(f"[disk {lang}] {shard} truncated/err ({type(e).__name__}) — partial OK", flush=True)
    print(f"[disk {lang}] {st['bytes']/1e6:.0f}MB (exhausted shards)", flush=True)


def from_stream(w, lang, repo, cfg, field, trc, budget, held, hold):
    st = {"bytes": 0, "held": 0}
    kw = {"streaming": True, "split": "train"}
    if trc:
        kw["trust_remote_code"] = True
    try:
        ds = load_dataset(repo, cfg, **kw)
    except Exception as e:
        print(f"[stream {lang}] skip {repo}: {type(e).__name__}: {e}", flush=True)
        return
    for ex in ds:
        if emit(w, str(ex.get(field, "")), lang, budget, st, held, hold, False):
            print(f"[stream {lang}] {st['bytes']/1e6:.0f}MB (budget hit)", flush=True)
            return
    print(f"[stream {lang}] {st['bytes']/1e6:.0f}MB (source end)", flush=True)


def train(corpus, vocab, out_json):
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tr = trainers.BpeTrainer(vocab_size=vocab, special_tokens=SPECIAL,
                             initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                             show_progress=True)
    t0 = time.time()
    tok.train([corpus], tr)
    tok.save(out_json)
    print(f"[train] vocab={tok.get_vocab_size()} in {time.time()-t0:.0f}s → {out_json}")
    return tok


def fertility(tok, texts):
    nw = sum(len(t.split()) for t in texts)
    nt = sum(len(tok.encode(t).ids) for t in texts)
    return nt / max(nw, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/root/til/exp056_tok")
    ap.add_argument("--kk-dir", default="/root/til/exp053_kk_raw")
    ap.add_argument("--ru-dir", default="/root/til/exp054_mix_raw/ru")
    ap.add_argument("--kk-mb", type=int, default=2500)
    ap.add_argument("--ru-mb", type=int, default=900)
    ap.add_argument("--en-mb", type=int, default=700)
    ap.add_argument("--code-mb", type=int, default=800)
    ap.add_argument("--math-mb", type=int, default=400)
    ap.add_argument("--vocab", type=int, default=96000)
    ap.add_argument("--hold", type=int, default=2000)
    ap.add_argument("--morpho", action="store_true")
    ap.add_argument("--publish", default=None)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    corpus = out / "tok_corpus_disk.txt"
    held = {}
    print("== build corpus (kk/ru from disk, en/code/math streamed) ==", flush=True)
    with open(corpus, "w", encoding="utf-8") as w:
        from_disk(w, [args.kk_dir], "kk", args.kk_mb * 1e6, held, args.hold, args.morpho)
        from_disk(w, [args.ru_dir], "ru", args.ru_mb * 1e6, held, args.hold, False)
        for lang, repo, cfg, field, trc in STREAM:
            mb = {"en": args.en_mb, "code": args.code_mb, "math": args.math_mb}[lang]
            from_stream(w, lang, repo, cfg, field, trc, mb * 1e6, held, args.hold)

    print("== train BPE ==", flush=True)
    tok = train(str(corpus), args.vocab, str(out / "tokenizer.json"))

    print("\n== fertility (tokens/word) vs gate ==")
    gate = {"kk": 2.0, "ru": 1.6, "en": 1.4}
    passed = True
    for lang in ("kk", "ru", "en"):
        if held.get(lang):
            f = fertility(tok, held[lang])
            ok = f < gate[lang]
            passed = passed and ok
            print(f"  {lang}: {f:.3f}  (gate <{gate[lang]}) {'OK' if ok else 'FAIL'}")

    if args.publish and passed:
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(args.publish, repo_type="dataset", exist_ok=True)
        api.upload_file(path_or_fileobj=str(out / "tokenizer.json"), path_in_repo="tokenizer.json",
                        repo_id=args.publish, repo_type="dataset")
        print(f"[publish] → https://huggingface.co/datasets/{args.publish}")
    elif args.publish:
        print("[publish] SKIPPED — a gate failed; not publishing")


if __name__ == "__main__":
    main()
