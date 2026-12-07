---
language:
  - kk
  - tr
  - uz
  - az
  - ky
  - tk
  - tt
  - ba
  - ug
  - crh
  - ru
  - en
license: mit
tags:
  - tokenizer
  - bpe
  - turkic
  - multilingual
  - ortaq
library_name: transformers
---

# Ortaq Tokenizer 128K v0.1

A byte-level BPE tokenizer for Turkic languages. *Ortaq* means "shared" in Kazakh and Azerbaijani
(*ortak* in Turkish and Turkmen, *уртак* in Tatar): one vocabulary for the whole Turkic family,
so that models for these languages are cheaper to train and run.

On every one of the nine core Turkic languages it splits text into fewer tokens than the tokenizers
of GPT-4o, Gemma 3, Qwen 3 and Llama 3. It also keeps Russian, English and code usable.

## Tokens per word, FLORES-200 devtest

Lower is better. 1,012 sentences per language, words split on whitespace.

| Tokenizer | vocab | kk | tr | uz | az | ky | tk | tt | ba | ug | ru | en | core-9 avg |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Ortaq 128K v0.1** | 131K | **1.73** | 1.77 | **1.95** | **1.70** | 1.74 | **1.83** | **1.67** | **1.69** | 1.81 | **1.69** | 1.38 | **1.765** |
| Pan-Turkic BPE | 65K | 1.78 | **1.75** | **1.95** | **1.70** | **1.71** | 2.47 | 1.86 | 1.90 | **1.70** | 2.60 | 2.25 | 1.870 |
| GPT-4o (o200k) | 200K | 2.46 | 2.18 | 2.62 | 2.41 | 2.58 | 2.50 | 2.60 | 2.61 | 3.82 | 1.94 | **1.23** | 2.643 |
| Gemma 3 | 262K | 3.19 | 2.11 | 2.84 | 2.87 | 3.02 | 3.12 | 2.99 | 3.50 | 4.43 | 1.88 | 1.24 | 3.118 |
| Qwen 3 | 151K | 4.79 | 2.55 | 3.26 | 3.60 | 4.35 | 3.39 | 4.38 | 4.81 | 5.78 | 2.47 | 1.26 | 4.101 |
| Llama 3 | 128K | 4.83 | 2.16 | 3.16 | 3.44 | 4.51 | 3.25 | 4.67 | 5.58 | 6.74 | 2.23 | 1.24 | 4.262 |

A Kazakh text takes 30% fewer tokens than with GPT-4o and 64% fewer than with Llama 3. The ratio between the worst and the best core language is 1.17 for Ortaq,
1.45 for Pan-Turkic and 1.75 for GPT-4o.

Pan-Turkic numbers were re-measured with the same script; they match its model card within 0.03.

## What is inside

- Byte-level BPE (Hugging Face `tokenizers`), 131,072 entries. Any UTF-8 text encodes; there is no
  unknown token in practice. `decode(encode(text)) == text` held for 100% of lines in every eval file.
- Digits are split one by one, which keeps place value aligned for arithmetic.
- Special tokens: `<pad> <s> </s> <unk> <mask> <|endoftext|>`, chat tokens (`<|im_start|>`,
  `<|im_end|>`, `<|system|>`, `<|user|>`, `<|assistant|>`, `<|tool|>`, `<|tool_result|>`,
  `<thinking>`, `</thinking>`), fill-in-the-middle tokens and 256 reserved slots
  (`<|reserved_0|>` … `<|reserved_255|>`), so new control tokens can be added without resizing
  embeddings.

## Usage

```python
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("stukenov/ortaq-vocab-bpe-128k-turkic-base-v0.1")
ids = tok.encode("Біздің үйлерімізден", add_special_tokens=False)
print(len(ids), tok.convert_ids_to_tokens(ids))
```

## Training data

250 million characters, sampled with fixed shares so that Turkish and Russian do not take over the
vocabulary:

| Share | Languages | Source |
|---|---|---|
| 7% each, 63% total | kk, tr, uz, az, ky, tk, tt, ba, ug | FineWeb2 |
| 1.5% each | crh, azb | FineWeb2 |
| 12% each | ru, en | FineWeb2 (ru), FineWeb sample-10BT (en) |
| 10% | code | codeparrot/github-code-clean |

Any document that shares a 13-word sequence with the FLORES-200 eval set was removed before training.
Training ran on a 4-CPU machine and took 89 seconds. A sample 2.5 times smaller gives an average only
0.5% worse, so more text of the same kind is unlikely to change much.

## Limitations

- **Code** compresses to 2.76 characters per token against 3.33 for GPT-4o. The pre-tokenizer
  follows GPT-2 and always splits punctuation from words (`.items` becomes two tokens).
  Version 0.2 will switch to a Llama-3-style split.
- **Turkish, Kyrgyz and Uyghur** are on par with Pan-Turkic or up to 0.11 tokens per word behind.
  Pan-Turkic gives almost all of its vocabulary to Turkic languages; this tokenizer reserves about
  a third for Russian, English and code.
- **South Azerbaijani (Arabic script)** is the weakest language: 2.59 tokens per word.
- The vocabulary is learned by frequency only. It does not know morpheme boundaries.
- Only intrinsic measurements so far. No language model has been trained with it yet.

## Reproduce

The `scripts/` folder holds the code: sample building (`build_sample.py`), training (`train_tok.py`),
measurement (`eval_tok.py`), the stress test set and SHA-256 hashes of every eval file.

## License and data

The tokenizer is released under MIT. Data used for training: FineWeb2 and FineWeb (ODC-By),
codeparrot/github-code-clean (Apache-2.0 for the dataset; files keep their own licenses).
Evaluation: FLORES-200 (CC-BY-SA 4.0).

Author: Saken Tukenov, saken@tukenov.kz.

---

## Кратко по-русски

Ortaq — открытый токенизатор для тюркских языков. На казахском, турецком, узбекском,
азербайджанском, кыргызском, туркменском, татарском, башкирском и уйгурском он делит текст на меньшее
число токенов, чем токенизаторы GPT-4o, Gemma 3, Qwen 3 и Llama 3. Казахский текст у него на 30%
короче, чем у GPT-4o, и на 64% короче, чем у Llama 3. Меньше токенов — значит, модель на тех же
текстах обучается и отвечает дешевле.

Русский и английский тоже работают: 1,69 и 1,38 токена на слово. Код пока сжимается хуже, чем
у GPT-4o, это исправит версия 0.2.
