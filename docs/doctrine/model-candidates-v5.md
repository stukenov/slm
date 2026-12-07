# Анализ v5 — Прагматичный синтез

> v1: западные модели → v2: тюркский фокус → v3: архитектурные инновации → v4: Unix/oldschool
> v5: взять лучшее из каждого, выбросить крайности

---

## Принцип: правильный инструмент на правильном уровне

Не "всё на нейросетях" (v1-v3). Не "всё на grep" (v4). А так:

| Задача | Если данных мало / простая | Если данных много / сложная |
|--------|---------------------------|----------------------------|
| Lang detect | fastText (v4) | fastText (и так хватает) |
| Intent | TF-IDF + LogReg (v4) | XLM-R fine-tune (v3) |
| Router | Правила + scores (v4) | Правила + лёгкий classifier |
| GEC орфография | Hunspell (v4) | Hunspell (и так хватает) |
| GEC грамматика | CRF + правила (v4) | ByT5-small byte-level (v3) |
| Перевод | Apertium baseline (v4) | NLLB-200 fine-tune (v2) |
| Генерация | llama.cpp SozKZ-300M (v4) | llama.cpp SozKZ-600M + LoRA (v3) |
| Сложное рассуждение | SozKZ-600M | External LLM API |
| Поиск | BM25 + PostgreSQL (v4) | BM25 + pgvector hybrid |
| Морфология | Apertium FST (v4) | Apertium + MorphBPE (v2) |
| Embedding | — | multilingual-e5-small (v3) |

**Правило: начни с простого. Усложняй только когда простое доказательно не хватает.**

---

## Стек

### Inference: llama.cpp + CTranslate2

Не Python в production, но и не писать всё на C. Готовые проверенные C++ серверы:

- **llama.cpp server** — SozKZ модели в GGUF, HTTP API из коробки, batching, OpenAI-совместимый endpoint
- **CTranslate2** — NLLB/mT5 для перевода, оптимизированный C++ inference, int8 quantization

Один сервер, два процесса, systemd. Не Kubernetes, но и не голый rsync — **Docker Compose** для воспроизводимости.

```yaml
# docker-compose.yml
services:
  llm:
    image: ghcr.io/ggml-org/llama.cpp:server
    volumes:
      - ./models:/models
    command: -m /models/sozkz-300m-q4.gguf --port 8080 --ctx-size 2048
    restart: always

  translate:
    image: ctranslate2-server
    volumes:
      - ./models/nllb:/models
    restart: always

  router:
    build: ./router
    depends_on: [llm, translate]
    ports:
      - "80:8000"
    restart: always

  redis:
    image: redis:7-alpine
    restart: always

  postgres:
    image: postgres:16-alpine
    volumes:
      - pgdata:/var/lib/postgresql/data
    restart: always
```

### Классификация: fastText + scikit-learn

Не XLM-RoBERTa-125M (10ms, 500MB, GPU), но и не чистый regex:

- **fastText** для lang detect — проверенный, 0.1ms
- **scikit-learn** LogReg/SVM для intent — если хватает, не трогать
- **Если не хватает** → мелкий fine-tune XLM-R или distilbert-multilingual (66M). Но ТОЛЬКО если LogReg доказательно хуже на eval-наборе

### Морфология: Apertium + нейросеть

- **Apertium** — морфологический анализ казахского, лемматизация, POS
- Использовать выход Apertium как **features для MorphBPE tokenizer** (v2)
- Не FST вместо нейросети. FST **ДО** нейросети — подготовка данных

### Поиск: BM25 first, vector second

```
Запрос → BM25 (PostgreSQL ts_vector) → top 20 кандидатов
      → pgvector reranking → top 5
      → SLM суммаризация → ответ
```

BM25 для recall. pgvector для precision. SLM для generation. Каждый делает своё.

### Кэш: Redis, но умный

Не "кэшируй всё". Кэшируй то, что повторяется:
- FAQ → кэш навсегда (invalidate при обновлении)
- Перевод коротких фраз → кэш 7 дней
- GEC → кэш 24 часа (одни и те же ошибки)
- Генерация → НЕ кэшировать (зависит от контекста)

### Мониторинг: Prometheus + Grafana

Не SaaS, но и не голый `journalctl`. Prometheus для метрик, Grafana для дашборда, Alertmanager для алертов.

---

## Модели: конкретный выбор

### From-scratch линейка SozKZ (продолжать)

| Модель | Архитектура | Tokenizer | Статус |
|--------|------------|-----------|--------|
| SozKZ-50M | Llama | BPE-50K | ✅ Есть |
| SozKZ-150M | Llama | BPE-50K | ✅ Есть |
| SozKZ-300M | **Llama + deep-narrow (v3)** | **MorphBPE или BPE-50K** | 🔴 Обучить |
| SozKZ-600M | Llama | BPE-50K | ✅ Есть |
| SozKZ-1B v2 | Llama (без QK-Norm) | BPE-50K | 🔴 Обучить |

Deep-narrow из v3 (MobileLLM insight) стоит попробовать для 300M — больше layers, меньше hidden dim. Но не менять всё сразу: обучить один вариант deep-narrow, один стандартный, сравнить.

### Continued pre-training (внешняя база)

| Кандидат | Почему | Приоритет |
|----------|--------|-----------|
| **mGPT-1.3B-kazakh** (v2) | Уже дообучена на казахском, тюркские языки | 🔴 Протестировать |
| **Gemma3-1B** (v1) | Сильнейшая 1B, мультиязычная, 256K vocab | 🟡 Если mGPT хуже |
| **Qwen3-0.6B** (v2) | 119 языков, 36T токенов, тюркские включены | 🟡 Для 600M класса |

Стратегия: сначала mGPT-kk (уже знает казахский). Если плохая архитектура мешает — тогда Gemma3.

### Специализированные (не from-scratch)

| Задача | Модель | Подход |
|--------|--------|--------|
| GEC (сложная) | **ByT5-small** (v3) | Byte-level, видит суффиксы |
| Перевод kk↔ru | **NLLB-200 fine-tune** (v2) | +23 BLEU на тюркских |
| Teacher | **Qwen3-8B или Claude API** | Synthetic data, distillation |
| Embedding | **multilingual-e5-small** (v3) | RAG pipeline |

### Не нейросети

| Задача | Инструмент | Из какого анализа |
|--------|-----------|-------------------|
| Lang detect | fastText lid.176 | v4 |
| Орфография | Hunspell kk | v4 |
| Морфология | Apertium kk | v4 |
| Первичный NER | CRF (если eval покажет что хватает) | v4 |
| Поиск | BM25 (PostgreSQL) | v4 |
| Кэш | Redis | v4 |

---

## Pipeline GEC (пример синтеза)

```
Текст
  │
  ▼
[Hunspell] → орфографические ошибки (0.01ms)
  │ исправлены простые опечатки
  ▼
[Apertium] → морфологический анализ (0.1ms)
  │ определены суффиксы, падежи, формы
  ▼
[Правила] → известные паттерны ошибок (0.01ms)
  │ "тын/тін" после гласных, согласование
  ▼
[Нужна SLM?] → confidence score
  │
  ├── Высокий confidence → вернуть результат (95% случаев)
  │
  └── Низкий confidence → [ByT5-small / SozKZ-GEC] (200ms)
                            │
                            ▼
                        Финальный результат
```

95% ошибок → правила + Hunspell. 5% → нейросеть. GPU загружен 5% времени.

---

## Inference: Speculative + LoRA

Из v3, но прагматично:

**Speculative decoding** — бесплатное ускорение:
- SozKZ-150M draft → SozKZ-600M verify
- Линейка уже готова, один tokenizer
- llama.cpp поддерживает из коробки (`--draft-model`)

**LoRA routing** — одна база, много задач:
- SozKZ-300M base + LoRA-адаптеры
- НО: начать с 2-3 LoRA (GEC, Sentiment, Classify), не 10 сразу
- Если LoRA качество недостаточно → full fine-tune для critical задач

---

## Training recipe

### Для from-scratch SozKZ-300M

```
1. Архитектура: попробовать deep-narrow (36 layers, d=768)
   Fallback: стандартная (24 layers, d=1024)

2. Tokenizer: SozKZ BPE-50K (проверенный)
   Эксперимент: MorphBPE с Apertium-сегментацией (параллельно, 50M smoke test)

3. Данные: sozkz-corpus-tokenized 9B tokens
   Проверить: доменный баланс (v2, Принцип 4)

4. Training: standard next-token prediction
   Эксперимент: multi-token (4 heads) на 50M модели, сравнить

5. Post-training: SFT → DPO (v3, research на казахском есть)

6. Convert: GGUF + Q4_K_M quantization

7. Eval: Makefile, diff с baseline

8. Deploy: llama.cpp server + Docker Compose
```

### Для continued pre-training mGPT-1.3B-kk

```
1. Скачать mGPT-1.3B-kazakh
2. Eval на текущих бенчмарках (BPB, Belebele, SIB-200)
3. Сравнить с SozKZ-600M
4. Если architecture OK → continued pre-training на 9B tokens SozKZ
5. Если architecture плохая (GPT-2, нет RoPE) → пропустить, взять Gemma3-1B
```

---

## Deployment: один сервер

Не облако серверов. Один нормальный сервер:

| Компонент | RAM | CPU/GPU |
|-----------|-----|---------|
| llama.cpp (SozKZ-300M Q4) | 300MB | CPU |
| llama.cpp (SozKZ-600M Q4) | 500MB | CPU или GPU |
| CTranslate2 (NLLB int8) | 800MB | CPU |
| fastText + sklearn | 50MB | CPU |
| PostgreSQL | 1GB | CPU |
| Redis | 200MB | CPU |
| nginx + router | 50MB | CPU |
| **Итого** | **~3GB** | **CPU + опционально 1 GPU** |

Работает на VPS за $20-50/мес. Или на одном RTX 4090 сервере за $100/мес.

---

## Что брать из каждого анализа

| Из v1 | Из v2 | Из v3 | Из v4 |
|-------|-------|-------|-------|
| Gemma3-1B как fallback | mGPT-kk как первый кандидат | LoRA routing | fastText lang detect |
| SmolLM2-135M для экспериментов | NLLB fine-tune для перевода | Speculative decoding | BM25 + PostgreSQL |
| MobileLLM deep-narrow архитектура | MorphBPE tokenizer | ByT5 для GEC | Hunspell + Apertium |
| — | Cross-lingual турецкий→казахский | DPO после SFT | llama.cpp для inference |
| — | TurkicNLP toolkit | Encoder для classifier | Makefile + Docker Compose |
| — | TUMLU eval benchmark | pgvector для RAG | Redis кэш |

---

## Порядок действий

### Неделя 1-2: Фундамент

1. Скачать и eval mGPT-1.3B-kazakh (BPB, Belebele, generation quality)
2. Установить fastText + Hunspell + Apertium для казахского
3. Написать Makefile для eval pipeline
4. Доменный анализ корпуса (% новости vs разговорный vs юр.)

### Неделя 3-4: Обучение

5. SozKZ-300M from-scratch (стандартная архитектура)
6. Параллельно: SozKZ-300M deep-narrow (если GPU позволяет)
7. Конвертировать оба в GGUF Q4, сравнить

### Месяц 2: Специализация

8. ByT5-small fine-tune на GEC
9. NLLB-200 fine-tune на kk↔ru (если KazParC данные готовы)
10. TF-IDF + LogReg intent classifier
11. 2-3 LoRA-адаптера для SozKZ-300M

### Месяц 3: Сборка

12. Docker Compose: llama.cpp + CTranslate2 + router + Redis + PostgreSQL
13. Speculative decoding: SozKZ-150M → SozKZ-300M
14. BM25 поиск в PostgreSQL
15. Prometheus + Grafana мониторинг

### Месяц 4+: Итерации

16. SFT → DPO для лучшего instruction following
17. Feedback loop от первых пользователей
18. MorphBPE эксперимент (50M smoke test)
19. Continued pre-training mGPT-kk или Gemma3-1B (по результатам eval)
