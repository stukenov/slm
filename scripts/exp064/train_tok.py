#!/usr/bin/env python3
"""exp064 — train byte-level BPE (never UNK, single digits, chat/FIM specials).

Same recipe as exp062 train_tok_v2.py, minus agentic atoms. --fraction reads only the first part
of every sample file, so 0.25/0.5/1.0 runs are nested subsets of one sample.

  python3 train_tok.py --sample /work/outputs/sample_v0/sample --out /work/outputs/tok/bpe128k_f1.0 \
      --vocab 131072 --fraction 1.0
"""
import argparse, json
from pathlib import Path

from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

CORE = ["<pad>", "<s>", "</s>", "<unk>", "<mask>", "<|endoftext|>"]
CHAT = ["<|im_start|>", "<|im_end|>", "<|system|>", "<|user|>", "<|assistant|>",
        "<|tool|>", "<|tool_result|>", "<thinking>", "</thinking>"]
FIM = ["<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>", "<|fim_pad|>",
       "<|file_sep|>", "<|repo_name|>"]


def lines(files, fraction, batch=1000):
    buf = []
    for f in files:
        limit = int(f.stat().st_size * fraction)
        read = 0
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                read += len(line.encode())
                if read > limit:
                    break
                buf.append(line)
                if len(buf) == batch:
                    yield buf
                    buf = []
    if buf:
        yield buf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", default="/work/outputs/sample_v0/sample")
    ap.add_argument("--out", required=True)
    ap.add_argument("--vocab", type=int, default=131072)
    ap.add_argument("--fraction", type=float, default=1.0)
    ap.add_argument("--reserved", type=int, default=256)
    ap.add_argument("--min-freq", type=int, default=2)
    a = ap.parse_args()

    files = sorted(Path(a.sample).glob("*.txt"))
    assert files, f"no .txt in {a.sample}"
    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Digits(individual_digits=True),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)])
    tok.decoder = decoders.ByteLevel()
    specials = CORE + CHAT + FIM + [f"<|reserved_{i}|>" for i in range(a.reserved)]
    trainer = trainers.BpeTrainer(vocab_size=a.vocab, special_tokens=specials,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                  min_frequency=a.min_freq, show_progress=False)
    tok.train_from_iterator(lines(files, a.fraction), trainer)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tok.save(str(out / "tokenizer.json"))
    meta = {"vocab": tok.get_vocab_size(), "fraction": a.fraction, "specials": len(specials),
            "files": [f.name for f in files]}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"trained {tok.get_vocab_size():,} → {out}")


if __name__ == "__main__":
    main()
