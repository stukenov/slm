#!/usr/bin/env python3
"""exp056 — build the 96K MorphoBPE tokenizer (DATA-PREP, not model pretrain).

Streams a bounded multilingual sample from HF (kk-heavy per training mix), trains a
byte-level BPE (vocab 96K, reversible, byte fallback), measures token/word fertility
vs the exp056 gate, saves, and optionally PUBLISHES to HF (handoff for pretrain elsewhere).

Optional --morpho applies the KK suffix pre-segmenter (kk_morph) as an ablation to
measure whether morpheme pre-splitting lowers KK fertility (production = FST).

  python3 build_tokenizer.py --out /root/til/exp056_tok --sample-mb 600
  python3 build_tokenizer.py --out /root/til/exp056_tok --publish TilQazyna/Til-vocab-morphbpe-96k-kkrumix-v1
"""
import argparse, sys, time
from pathlib import Path

try:
    from datasets import load_dataset
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
except ImportError:
    sys.exit("pip install datasets tokenizers huggingface_hub")

sys.path.insert(0, str(Path(__file__).parent))
from kk_morph import morpho_line  # noqa: E402

# (name, repo, config, field, lang, char_share, trust_remote_code)
TOK_SOURCES = [
    ("kk_hplt", "HPLT/HPLT2.0_cleaned", "kaz_Cyrl", "text", "kk", 0.35, False),
    ("kk_fw2",  "HuggingFaceFW/fineweb-2", "kaz_Cyrl", "text", "kk", 0.15, False),
    ("ru_fw2",  "HuggingFaceFW/fineweb-2", "rus_Cyrl", "text", "ru", 0.15, False),
    ("en_fwe",  "HuggingFaceFW/fineweb-edu", "sample-10BT", "text", "en", 0.12, False),
    ("code_gh", "codeparrot/github-code", None, "code", "code", 0.15, True),
    ("math_owm","open-web-math/open-web-math", "default", "text", "math", 0.06, False),
]
SPECIAL = ["<pad>", "<s>", "</s>", "<unk>"]  # ids 0,1,2,3 — must match exp058 model_config


def build_sample(total_mb, out_txt, morpho, hold_per_lang):
    budget = {s[0]: int(total_mb * 1e6 * s[5]) for s in TOK_SOURCES}
    held = {}
    with open(out_txt, "w", encoding="utf-8") as w:
        for name, repo, cfg, field, lang, share, trc in TOK_SOURCES:
            kw = {"streaming": True, "split": "train"}
            if trc:
                kw["trust_remote_code"] = True
            try:
                ds = load_dataset(repo, cfg, **kw)
            except Exception as e:
                print(f"[skip {name}] {type(e).__name__}: {e}", file=sys.stderr)
                continue
            got, heldn = 0, 0
            for ex in ds:
                t = str(ex.get(field, "")).strip()
                if len(t) < 40:
                    continue
                if lang in ("kk", "ru", "en") and heldn < hold_per_lang:
                    held.setdefault(lang, []).append(t)
                    heldn += 1
                    continue
                line = t.replace("\n", " ")
                if morpho and lang == "kk":
                    line = morpho_line(line)
                w.write(line + "\n")
                got += len(line) + 1
                if got >= budget[name]:
                    break
            print(f"[sample {name}] {got/1e6:.0f}MB  (held {heldn})", flush=True)
    return held


def train(corpus_txt, vocab, out_json):
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab, special_tokens=SPECIAL,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True)
    t0 = time.time()
    tok.train([corpus_txt], trainer)
    tok.save(out_json)
    print(f"[train] vocab={tok.get_vocab_size()} in {time.time()-t0:.0f}s → {out_json}")
    return tok


def fertility(tok, texts, morpho):
    nw = ntok = 0
    for t in texts:
        nw += len(t.split())  # words measured on ORIGINAL text
        enc_in = morpho_line(t) if morpho else t
        ntok += len(tok.encode(enc_in).ids)
    return ntok / max(nw, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/root/til/exp056_tok")
    ap.add_argument("--sample-mb", type=int, default=600)
    ap.add_argument("--vocab", type=int, default=96000)
    ap.add_argument("--hold", type=int, default=2000)
    ap.add_argument("--morpho", action="store_true", help="apply KK suffix pre-segmenter")
    ap.add_argument("--publish", default=None, help="HF repo id to push tokenizer to")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    corpus = out / "tok_corpus.txt"
    tok_json = out / ("tokenizer_morpho.json" if args.morpho else "tokenizer.json")

    print(f"== sampling ~{args.sample_mb}MB (morpho={args.morpho}) ==", flush=True)
    held = build_sample(args.sample_mb, corpus, args.morpho, args.hold)
    print("== training BPE ==", flush=True)
    tok = train(str(corpus), args.vocab, str(tok_json))

    print("\n== fertility (tokens/word) vs gate ==")
    gate = {"kk": 2.0, "ru": 1.6, "en": 1.4}
    for lang in ("kk", "ru", "en"):
        if held.get(lang):
            f = fertility(tok, held[lang], args.morpho and lang == "kk")
            ok = "OK" if f < gate[lang] else "FAIL"
            print(f"  {lang}: {f:.3f}  (gate <{gate[lang]}) {ok}")

    if args.publish:
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(args.publish, repo_type="dataset", exist_ok=True)  # vocab as dataset repo
        api.upload_file(path_or_fileobj=str(tok_json), path_in_repo="tokenizer.json",
                        repo_id=args.publish, repo_type="dataset")
        print(f"[publish] {tok_json} → https://huggingface.co/datasets/{args.publish}")


if __name__ == "__main__":
    main()
