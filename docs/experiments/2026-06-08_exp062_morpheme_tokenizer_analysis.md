# Analysis — how morpheme-aware tokenizers are actually trained (for Til v2 / Kazakh)

Goal: make the tokenizer **know morpheme boundaries** (not just lower fertility) so an
agglutinative language (Kazakh) generalizes across the combinatorial suffix space.
This surveys the real methods, how each is trained, how they're evaluated, the
portability reality, and a concrete recommendation for Til v2.

---

## 0. Why morphemes matter for Kazakh (the actual problem)

Kazakh is agglutinative: a stem takes an ordered chain of suffixes (plural → possessive →
case → …), e.g. `үй → үйлер → үйлерім → үйлерімде → үйлерімдегі`. The number of surface
word-forms per stem is huge. Plain BPE merges frequent character sequences by **corpus
frequency**, not by morphology — so:
- frequent forms get good tokens; **rare but regular forms** (same morphemes, uncommon
  combo) fragment into arbitrary pieces;
- a token can **span a morpheme boundary** (`...ерім` cut as `ер|ім` or `е|рім`), so the
  model never sees a clean, reusable `-ім` (1sg possessive) unit → can't generalize the
  morpheme's meaning across stems.

Morpheme-aware tokenization makes the **morpheme the reusable unit** → better
compositional generalization, lower OOV/fragmentation on rare forms, cleaner grammar.

---

## 1. Method families (and how each is TRAINED)

### A. Unsupervised morphology induction → then subword
No labels; learn segmentation from raw text.

- **Morfessor** (Creutz & Lagus 2002–; Morfessor 2.0, **CatMAP**, **FlatCat**) — the standard
  for agglutinative. Trained by **Minimum Description Length (MDL)**: find the morph lexicon +
  segmentation that jointly minimize (corpus encoding length + lexicon length). CatMAP/FlatCat
  add an **HMM over morph categories** (prefix / stem / suffix) → much better boundaries for
  Turkic/Finnish. Train on a word list (types, optionally frequency-weighted); output = a model
  that segments any word into morphs. **This is the workhorse.**
- **Adaptor Grammars / Bayesian nonparametric** (MorphAGram) — generative grammar over
  morphology, Gibbs-sampled. Higher quality, heavier, harder to scale.
- **Unsupervised seq models** (e.g. VAE segmenters) — research, less standard.

Training pipeline: raw kk word list → Morfessor (MDL/EM) → segmenter model. Then §C.

### B. Supervised / rule-based (linguistic)
Uses morphological knowledge or labels.

- **Finite-state morphology (FST)** — hand-built morphotactics + lexicon, compiled with
  **HFST / Xerox / Foma**. For Kazakh: **apertium-kaz**, ISSAI/KazNLP analyzers, Turkic FSTs.
  Deterministic, linguistically gold — but: needs the grammar+lexicon, and a word has **multiple
  analyses** (ambiguity) → needs a disambiguator (CG / HMM / neural). Output: gold morpheme split.
- **Supervised neural segmenters** — CRF or seq2seq trained on morpheme-segmented data
  (**SIGMORPHON** segmentation shared tasks provide gold for many languages). Train on
  (word → segmented) pairs. Best boundary-F1 when gold data exists.

### C. Subword schemes that ALIGN with morphology (the "tokenizer" layer)
Given segmentation (from A/B) OR aiming to approximate it directly:

- **Boundary-constrained BPE ("MorphBPE")** — pre-segment the corpus with A/B, insert a
  boundary marker, then run BPE but **forbid merges that cross a morpheme boundary**. Result:
  no token spans two morphemes. (This is exactly what `kk_morph.py` aspired to.) Inference still
  needs the segmenter to mark boundaries (or relies on learned merges being boundary-respecting).
- **Unigram LM (SentencePiece)** — a probabilistic subword model trained by **EM** maximizing
  corpus likelihood over a unigram distribution of subwords, pruning the vocab down. Empirically
  **aligns with morphology much better than BPE** (Bostrom & Durrett 2020, *"BPE is Suboptimal
  for Pretraining"*) and supports **subword regularization** (sampling segmentations). Crucially
  it is **fully self-contained / portable** — the unigram model IS the segmenter; no external
  tool at inference. mT5, ALBERT, XLNet use it.
- **MorphPiece** (Jabbar 2023) — vocabulary built from a morpheme table + BPE fallback for
  uncovered strings; reported better downstream than GPT-2 BPE.
- **FLOTA** (Hofmann et al. 2022) — inference-time: choose the segmentation using the **few
  longest** vocab tokens, which tends to respect morphology better than greedy BPE merge order;
  no retraining of the vocab.
- **Morfessor → Unigram/BPE hybrid** — Morfessor segments, subword model runs on morphs;
  common in low-resource agglutinative MT.

---

## 2. The canonical training pipeline (what people actually do)

```
raw corpus
  └─ (1) MORPHEME SEGMENTATION
        ├─ unsupervised: Morfessor (MDL) on word types        ← no labels, language-agnostic
        └─ rule/FST: apertium-kaz / HFST + disambiguation      ← gold, needs resources
  └─ (2) SUBWORD MODEL over the segmentation
        ├─ boundary-constrained BPE (no cross-morpheme merges)
        └─ or Unigram-LM (often even without explicit seg — it self-aligns)
  └─ (3) INFERENCE = segmenter (if A/B used) + subword model   ← both stages, unless Unigram-only
```

Two real deployment shapes:
- **Two-stage** (Morfessor/FST + BPE): highest control, but you must ship + run the segmenter at
  inference (a custom tokenizer wrapper). Not a plain `tokenizer.json`.
- **Self-contained** (Unigram-LM, optionally trained on lightly pre-segmented text): one model,
  portable, native `AutoTokenizer`. Slightly less linguistically pure but practical.

---

## 3. How they're EVALUATED (the metric that matters here)

Fertility (tokens/word) alone is **not** the morpheme metric. Real evals:

1. **Morpheme Boundary F1 / segmentation accuracy** — predicted boundaries vs **gold morpheme
   segmentation** (a kk gold set, or SIGMORPHON-style). Precision/Recall/F1 over boundary
   positions. **This is the direct "does it know where morphemes are" score.**
2. **Boundary-respecting token rate** — % of token boundaries that fall on true morpheme
   boundaries (no cross-morpheme tokens).
3. **Fertility** (tokens/word) — efficiency, secondary.
4. **Extrinsic** — downstream LM perplexity + morphology-sensitive tasks (POS, morphological
   inflection, NER, agreement) — the ultimate test.

Need: a **small Kazakh gold-segmented word set** (a few k words, hand- or FST-checked) to score
boundary-F1. Without it you can only measure fertility + sample-inspect.

---

## 4. Evidence / what wins, when

- **Bostrom & Durrett 2020**: Unigram-LM segments closer to morphology than BPE and improves
  downstream → for morphology, **prefer Unigram over BPE**.
- **Morfessor** remains strong for unsupervised agglutinative segmentation (Turkish, Finnish,
  Kazakh literature).
- Gains from morpheme-awareness are **largest for low-resource + agglutinative + small models**
  (our exact case: kk, 1.1B). For huge-data English LMs the gain shrinks (BPE catches frequent
  morphemes anyway) — but Til is the favorable case.
- FST gives the best linguistic boundaries but adds ambiguity + engineering; Morfessor is the
  pragmatic 80/20.

---

## 5. Portability reality (the constraint that bit v1)

- HF `tokenizers` serializes only built-in pre-tokenizers (regex `Split`, `Digits`, `ByteLevel`).
  A **Morfessor/FST segmenter cannot live inside `tokenizer.json`** → two-stage, custom wrapper.
- A regex `Split` of suffixes **does** serialize but is crude and **global** (would split the
  same letter sequences inside ru/en; Rust regex lacks lookbehind → can't anchor to kk word-end)
  → damages other languages. Not a real solution.
- **Unigram-LM (SentencePiece) is the only fully-portable, morphology-friendly option** — the
  segmentation lives in the model, native HF load, no external tool.

---

## 6. Recommendation for Til v2 (ranked)

**Option 1 — Unigram-LM (SentencePiece), morphology-aligned + portable [recommended default].**
Train a SentencePiece **Unigram** model (vocab 128K, byte_fallback, single-digit via
`split_digits=true`, our special/atom tokens as user-defined symbols). Self-contained, better
morpheme alignment than BPE, native `AutoTokenizer`. Lowest risk, real morpheme gain.

**Option 2 — Morfessor-segmented → boundary-constrained subword [max morpheme fidelity].**
Train Morfessor on kk word types → segment kk corpus with boundary markers → train BPE/Unigram
forbidding cross-boundary merges. Ship the Morfessor model + tokenizer (two-stage wrapper).
Best boundary-F1; cost = non-portable inference (custom tokenizer class) + engineering.

**Option 3 — current byte-BPE (data-driven) [baseline].**
What's training now. Implicit morphemes only. Keep as the control to quantify the gain.

**Decision procedure (metrics-driven, what the user wants):**
1. Build a small **kk gold-segmented eval set** (Morfessor-checked + manual spot-fix, ~2–5k words).
2. Train: (A) byte-BPE [done], (C1) **Unigram**, (C2) **Morfessor→constrained**.
3. Score **morpheme boundary-F1** + boundary-respect rate + fertility on all three.
4. Pick by boundary-F1 (the "knows morphemes" metric), tie-break on portability + fertility.
   Expectation: Unigram ≫ byte-BPE on boundary-F1; Morfessor→constrained best but heaviest.

**Implication unchanged:** new tokenizer ⇒ model retrain from scratch + retokenize on H100.
If Option 2 wins, the inference path ships a kk segmenter (accept the non-portability for the
moat), else Option 1 stays plain HF.

---

## 7. Concrete next steps (when approved)

- Add Morfessor to the kaznu venv; train on kk word types from `Til-corpus` kk.
- Build the kk gold boundary set (Morfessor + manual, or reuse apertium-kaz to auto-label).
- Implement: `train_sp_unigram.py` (SentencePiece Unigram, our specials/atoms/digits) and
  `morph_constrained_bpe.py` (Morfessor markers → boundary-constrained merges).
- Extend `eval_tok.py` with **boundary-F1** against the gold set (add to gates).
- Run the 3-way ablation → pick by boundary-F1.
