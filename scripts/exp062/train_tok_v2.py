#!/usr/bin/env python3
"""exp062 — train Til tokenizer v2 (byte-level BPE, 128K, single-digit, agentic atoms).

Never UNKs (ByteLevel alphabet covers all bytes). Digits split to single (place-value).
CONTROL+reserved = special tokens; ATOMS = protected added tokens (cheap structure).

  python3 train_tok_v2.py --sample /root/til/exp062/sample --out /root/til/exp062/tok_v2 \
      --vocab 131072 --digits individual
"""
import argparse, glob, json
from pathlib import Path

from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders, AddedToken, Regex
import specials as S

MORPH_SEP = "\x1F"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", default="/root/til/exp062/sample")
    ap.add_argument("--out", default="/root/til/exp062/tok_v2")
    ap.add_argument("--vocab", type=int, default=131072)
    ap.add_argument("--digits", choices=["individual", "none"], default="individual")
    ap.add_argument("--reserved", type=int, default=384)
    ap.add_argument("--min-freq", type=int, default=2)
    ap.add_argument("--morph-split", action="store_true",
                    help="split on MORPH_SEP (\\x1F) so BPE merges never cross morpheme boundaries (variant C)")
    a = ap.parse_args()

    files = sorted(glob.glob(a.sample + "/*.txt"))
    assert files, f"no .txt in {a.sample}"
    print(f"train files: {files} | morph_split={a.morph_split}", flush=True)

    tok = Tokenizer(models.BPE(unk_token=None))  # ByteLevel → no UNK ever
    pre = []
    if a.morph_split:
        pre.append(pre_tokenizers.Split(Regex(MORPH_SEP), behavior="removed"))
    if a.digits == "individual":
        pre.append(pre_tokenizers.Digits(individual_digits=True))
    pre.append(pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True))
    tok.pre_tokenizer = pre_tokenizers.Sequence(pre)
    tok.decoder = decoders.ByteLevel()

    # atoms are CONTENT, not special: special atoms get stripped on decode (breaks lossless roundtrip,
    # e.g. {"name":"x"} → namex). So atoms are NOT added as tokens — BPE learns them as normal merges
    # from the JSON/md/diff-dense agentic slice (cheap AND lossless). Only true control tokens are special.
    specials = S.CONTROL + S.reserved(a.reserved)
    trainer = trainers.BpeTrainer(
        vocab_size=a.vocab,
        special_tokens=specials,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        min_frequency=a.min_freq,
        show_progress=True,
    )
    tok.train(files, trainer)

    Path(a.out).mkdir(parents=True, exist_ok=True)
    tok.save(str(Path(a.out) / "tokenizer.json"))
    meta = {"vocab_total": tok.get_vocab_size(), "atoms": len(S.ATOMS),
            "specials": len(specials), "digits": a.digits, "reserved": a.reserved}
    Path(a.out, "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"=== trained: total vocab {tok.get_vocab_size():,} ({a.digits} digits) → {a.out} ===")


if __name__ == "__main__":
    main()
