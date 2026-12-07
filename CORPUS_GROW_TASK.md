# Task — Grow Til pretrain corpus (exp061), then retrain Til-Mix-1b1 v2

**Owner:** corpus/data agent. **Goal:** fix weak ru/en/code/math of `TilQazyna/Til-Mix-1b1-base`
by enlarging + rebalancing the pretrain mix, keeping Kazakh dominant.

## Why
v1 (`Til-Mix-1b1-base`, exp058) = 1.08B params, trained on **8.55B unique tokens** mix
(kk 48% / ru 20 / en 13 / math 9 / code 7), 3 epochs. Inference verdict: **kk strong**,
ru/en/code/math **weak** — those slices too small + undertrained.

## Target — v2 corpus (exp061)
Grow TOTAL unique tokens **8.55B → ≥40B** (≥4.7×). The fix is MORE absolute tokens for the
weak domains, not just ratio. Target mix (by token share):

| domain | v1 share | v1 tokens | **v2 target share** | **v2 target tokens** |
|---|---|---|---|---|
| Kazakh (kk) | 48% | 4.1B | **38%** | ~15.2B (keep growing kk too) |
| Russian (ru) | 20% | 1.7B | **20%** | ~8.0B |
| English (en) | 13% | 1.1B | **18%** | ~7.2B |
| Code | 7% | 0.6B | **14%** | ~5.6B |
| Math | 9% | 0.8B | **10%** | ~4.0B |
| **total** | 100% | 8.55B | **100%** | **~40B** |

## Steps
1. **Source** more per domain (dedup against existing exp057 sources):
   - kk: more web/news/books/wiki/gov (extend exp053 sources).
   - ru/en: high-quality web (FineWeb/FineWeb-Edu, C4 subsets), wiki, books.
   - code: The Stack v2 / StarCoder data (permissive licenses), multi-language.
   - math: OpenWebMath, AlgebraicStack, FineMath, GSM/MATH-style problem text.
2. **Tokenize** with the SAME tokenizer `TilQazyna/Til-vocab-morphbpe-96k-kkrumix-v1` (exp056) —
   do NOT change vocab (model embeddings are tied to it).
3. **Pack** into fixed **8192-token blocks** (same as exp057), interleave domains to hit target ratios.
4. **Publish** packed dataset → `TilQazyna/Til-corpus-tokenized-multi-morphbpe96k-v2-40b` (.npy by domain,
   same layout as exp057 so `pack_to_hf.py` works unchanged).
5. **Retrain** Til-Mix-1b1 v2: reuse `/data/slm/exp058_til_mvp_1b1/` pipeline
   (`run8_train.sh`, config `exp058_til_mvp_1b1.yaml`), point `pretokenized_dataset` to v2,
   ~1–2 epochs over 40B (≈ Chinchilla-healthy for 1.08B). Keep all exp058 fixes
   (pad/eos from config, pdbs2/ga16, eval=save steps). Publish → `TilQazyna/Til-Mix-1b1-base-v2`.

## Constraints
- Tokenizer/architecture FROZEN (96K vocab, Llama 2048h/20L/GQA, ctx 8192).
- Licenses: code/math/web must be permissively licensed (no copyleft/non-commercial).
- Contamination guard: exclude the eval/benchmark sets (dastur/socio/UNT/mmlu/constitution/law-mc).
- bf16, 8×H200, manual DDP launcher (torchrun broken on s1g03; `NCCL_IB_DISABLE=1`).

---

## Appendix — v1 inference samples (evidence for the rebalance)

Real completions from `Til-Mix-1b1-base` (checkpoint-12000), `transformers.generate`,
`do_sample, temp 0.7, top_p 0.9, rep_penalty 1.3, max_new_tokens 60`. Verbatim (the `...`
and spacing are the model's own tokens). This is WHY ru/en/code/math need more data.

### 🇰🇿 Kazakh — STRONG (keep, but already good; lowest priority to grow)
- prompt `Қазақстанның астанасы — `
  → `көпұлтты, тату-тәтті халықтар. Біздің елімізде 130 дан астам ұлттар мен ұлыстар тұрады. Олар – бір шаңырақ астында еңбек етіп жатқан біздің аяулы да ардақты отандастарымыз. Біз өз тәуелсіздігімізді алғалы бері Елбасымыздың салиқалы саясатының арқасында халқымыздың бірлігі жарасқан кең пейілінің арқасы деп білеміз! Ұлтаралық татулық пен дін`
- prompt `Бір күні ауылда кішкентай бала `
  → `іңгәлап, көз алдында ойнап жүрген. Қызының ернінен сүйіп-сүйіп алады деп ырымдап қойған еді әжесі: – Бір апта болды, апа, үйге келген соң анаңның жүрегі ауырып шықты ғой деймін. Анама айтып едім «Сіз жылайсыз» деді де жоқ болып кетті`
- prompt `Жасанды интеллект дегеніміз — `
  → `ол ақпаратты (ақпаратты) өңдеудің адам қызметінің жаңа әдісі. Ол сондай-ақ өзінің «ақпараттық» жүйесінде, яғни компьютерде жұмыс істеудің қарапайым дағдысын емес, қолданбалы дағдыны қажет етеді...`

### 🇷🇺 Russian — WEAK (grammar ok, incoherent / drifts) → grow
- prompt `Столица Казахстана — это город `
  → `... Астана является самым красивым,с высоким уровнем сервиса и современным технологическим оборудованием.В рамках этого проекта в городе будут функционировать такиеуслуги как:• Кислородные концентраты для получения кислорода (рН 6-7) • Ионизаторы для выделения ионов водорода ·`
- prompt `Однажды в маленьком городе жил `
  → `ятельно, чтобы он не мог с ней переспать. Тогда я решил сделать паузу между работой и подачей заявления на увольнение. Я отказался от этого шага. Он сообщил мне об этом через пресс-службу АППК (организации труда) акимата области...`

### 🇬🇧 English — WEAK (topical, incoherent) → grow
- prompt `The capital of Kazakhstan is `
  → `... in the Republic, there are a number of foreign companies and about 100% - joint ventures. They have more than 300 new products to be produced by our country (in accordance with its standards). The first volume has been extended within three months...`
- prompt `Artificial intelligence is `
  → `of the ... and a study.The research aims to develop students' work with ... Students will be able to present an object, its meaning in their own works as they are ready for it...`

### 💻 Code — BROKEN (highest priority to grow) ❌
- prompt `def fibonacci(n):\n    # return the n-th Fibonacci number\n`
  → `#include  name{i},   ... :      } //select a new intlift of charm > 0;1) for each num, except i=0.7663552 bytes (length = 1);2). var strcpy: array[1..4]`

### 🔢 Math — BROKEN (no arithmetic) ❌
- prompt `Есеп: 15 пен 27 сандарының қосындысы `
  → `... ал қалған екі санды бір-бірімен салыстырсақ, онда олар тең болады. Сондықтан бұл сандардың қосындалары мен көбейтінділері олардың қосындысына тең...`
- prompt `Question: What is 12 multiplied by 8? Answer: `
  → `and . In the following example, find a , if in the case of an equation with (a : ), we have = ; for this write-in -1 to calculate ...`

**Takeaway for the data agent:** code + math are the worst (broken) → biggest absolute token increase;
ru/en have grammar but no coherence → need far more clean tokens; kk is fine → grow modestly.
