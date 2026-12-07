# exp060 — Синтетический казахский корпус (Gemma-first, self-host на GPU)

**Дата:** 2026-06-07
**Тип:** Data pipeline (генерация на своём GPU-железе через vLLM), без обучения
**Статус:** 📋 Plan
**Источник правды:** [../doctrine/national-foundation-1b.md](../doctrine/national-foundation-1b.md)
**Конфиг:** [../../configs/experiments/exp060_synthetic_kk_100b.yaml](../../configs/experiments/exp060_synthetic_kk_100b.yaml)
**Зависит от:** exp053 (реальный kk = якорь+seeds), exp056 (токенайзер) · **Кормит:** exp057/exp058

## Идея

Открытый kk-текст исчерпан (~8.4B потолок, exp053). Добираем объём **генерацией на собственном
GPU-железе** (vLLM + Gemma), а **не через API** — это в ~10× дешевле и полностью воспроизводимо.

## Честные ограничения

1. **Model collapse.** Претрейн на преимущественно синтетике деградирует. → real kk ≥ 25%, ≥2-3
   генератора, **одно поколение** (не train→generate→train), grounding, агрессивный дедуп.
2. **Чистые 100B сразу — дорого по времени даже на GPU.** → фазами, объём через дешёвый MT + Gemma.
3. **Лицензии.** Gemma Terms — проверить пункт про использование output для обучения. **KazLLM —
   non-commercial** (issai), использовать осторожно/для research. NLLB (CC-BY-NC тоже NC!) — проверить.
   Open-weight Gemma/Qwen — свободнее. Для коммерческого MVP MT лучше на Gemma, не на NC-моделях.

## Генераторы (Gemma-first)

| Модель | bf16 VRAM | int4 VRAM | Роль |
|--------|----------:|----------:|------|
| **gemma-3-27b-it** | ~56 GB | ~16 GB | Качество: cosmopedia, grounded |
| **gemma-3-12b-it** | ~26 GB | ~8 GB | Баланс объём/качество |
| **gemma-3-4b-it** | ~9 GB | ~3 GB | Массовая генерация, аугментация |
| gemma-2-9b-it | ~20 GB | ~6 GB | Запасной, влезает в A10 bf16 |
| issai/KazLLM-1.0-8B | ~17 GB | ~5 GB | kk-нативный MT/gen — **лицензия NC, флаг** |
| facebook/nllb-200-3.3B | ~7 GB | — | Дешёвый массовый MT (но CC-BY-**NC** — проверить) |

**int4 (AWQ/GPTQ)** позволяет запустить большую Gemma на маленькой карте: gemma-3-27b-int4 ~16 GB
**влезает в A10 23 GB / RTX 4090 24 GB**. Для качества — bf16 на A100/H100.

## Железо: что влезает + throughput (vLLM, output tok/s, порядок)

| GPU | bf16 влезает | int4 влезает | tok/s (модель) | tok/день |
|-----|--------------|--------------|----------------|---------:|
| **A10 23 GB** | 4b, 9b, kazllm, nllb | 12b, 27b | 4b≈6k / 9b≈3.5k / 27b-int4≈1.8k / nllb≈8k | ~0.3-0.7B |
| RTX 4090 24 GB | 4b, 9b, kazllm | 12b, 27b | 9b≈4.5k / 27b-int4≈2.2k | ~0.4B |
| A100 80 GB | 27b, 12b, всё | — | 12b≈9k / 27b≈5k | ~0.8-1B |
| **H100 80 GB** | 27b, всё | — | 4b≈40k / 9b≈25k / 12b≈16k / 27b≈10k | ~2-3B |
| **kaznu 2×A10** (есть) | 4b/9b на каждой | 27b-int4 на каждой | агрегат ~7-10k | ~0.6-0.9B |

`tok/день = tok/s × 86400`. Это **output**-токены (то, что идёт в корпус).

## Как запускать (vLLM offline batched)

```bash
# на GPU-боксе
pip install vllm
# bf16:
python -m vllm.entrypoints.openai.api_server --model google/gemma-3-12b-it --max-model-len 8192
# большая Gemma на маленькой карте — int4:
#   --model <awq-repo> --quantization awq   (или GPTQ)
# крупная на 1 карте → tensor-parallel на 2: --tensor-parallel-size 2
```
Генерация — **offline-батчами** (LLM.generate по списку промптов), не по одному. Промпты —
из seed-таксономии / реальных kk-доков. Выход → jsonl → фильтр → дедуп → токенизация (exp057).

## Пять треков (генератор ↔ железо)

1. **MT-перевод en/ru→kk ~40B** — главный рычаг. Масса: NLLB-200 (быстрый, но NC — проверить) ИЛИ
   **gemma-3-12b-it как MT** (коммерчески чище). Качество ценных кусков: gemma-3-27b. Источники:
   FineWeb-Edu, Wikipedia en/ru, OpenWebMath, ru FineWeb-2. Фильтр: back-translation cos, морфо-норма.
2. **Cosmopedia-kk ~25B** — учебники/статьи по таксономии KZ. Генератор: **gemma-3-27b-it** (качество),
   gemma-3-12b (объём). Стили: учебник/лекция/«для ребёнка»/FAQ/wiki. Дедуп тем, факт-проверка.
3. **Grounded-расширение ~15B** — seed реальный kk → QA/summary/диалог/перефраз. Генератор: gemma-3-12b.
   Низкая галлюцинация (факт из seed).
4. **Аугментация ~10B** — перефраз/регистр реального kk. Генератор: gemma-3-4b (масса) / backtranslation.
5. **Структурные ~10B** — math (задача→решение, gemma-3-12b), code+kk-комментарии, морфология (**FST из
   exp056, не LLM**), диалоги/инструкции.

## Фазы: железо → время → стоимость (GPU-часы, не API)

| Фаза | +синт | Железо | Throughput | Время | Стоимость |
|------|------:|--------|-----------|-------|-----------|
| **P1** | +15B | **kaznu 2×A10 (есть)** + NLLB/gemma-9b | ~8k tok/s | ~3 недели | **$0** (своё) |
| **P2** | +40B | аренда 1×H100 (gemma-2-9b ~25k) или 4×A100 | ~25k tok/s | H100 ~18 дн / 4×A100 ~10 дн | ~$1.0-1.5k |
| **P3** | +90B | 8×H100 (gemma mix) | ~80-120k tok/s | ~10-14 дней | ~$5-8k |

**Сравнение:** 100B через API (gpt-4o-mini $0.6/1M) ≈ **$60k**. Self-host Gemma на GPU ≈ **$5-8k** → ~10× дешевле.
P1 целиком на текущем kaznu, бесплатно.

## Конвейер

```
seeds (таксономия / реальный kk / en-ru) → vLLM-генерация (Gemma) → quality+morpho фильтр
  → dedup (exact+minhash) → decontamination (vs exp059) → пометка (track/generator/mt/grounded)
  → TilQazyna/Til-corpus-synth-kk-<track> → объединить в tokenized mix (exp057, chunked pack_par)
```

## Гейты

- **collapse-guard:** real kk ≥ 25%, генераторов ≥ 2-3, одно поколение.
- **Фильтры:** dedup exact+minhash, perplexity, kk морфо-нормальность, symbol-ratio, длина.
- **MT-качество:** back-translation cos ≥ порог, пометка `mt=true`, доля MT в миксе ограничена.
- **Factuality:** подвыборка cosmopedia на проверку (LLM/ручная); grounded безопаснее.
- **Decontamination:** против exp059 бенчмарков.
- **Лицензии:** Gemma Terms (output→training), KazLLM/NLLB = NC (флаг для коммерции).

## Definition of done (P1)

На kaznu 2×A10: gemma-3-4b/9b (bf16) + опц. gemma-3-27b-int4 через vLLM → MT(en/ru→kk) +
cosmopedia + grounded → **+15B** синтетики, отфильтровано/дедуп/decontaminated, опубликовано
`TilQazyna/Til-corpus-synth-kk-*`, объединено с реальными 8.4B → **~23B kk** для exp058. Human-eval ок.

## Риски

1. **Collapse** — real ≥25%, разнообразие, одно поколение.
2. **Лицензии** — KazLLM/NLLB non-commercial; для коммерч. MVP генерить на Gemma (проверить Gemma Terms).
3. **MT-стиль** — переводной kk не нативный → ограничить долю, фильтр back-translation.
4. **Галлюцинации** (cosmopedia) — grounded безопаснее + факт-проверка подвыборки.
5. **Время на kaznu** — 2×A10 медленные (P1 ~3 недели); объём (P2/P3) → аренда H100.
