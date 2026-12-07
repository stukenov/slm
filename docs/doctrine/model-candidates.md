# Кандидаты базовых моделей для SozKZ

> Дата: 2026-05-17. Анализ альтернатив за пределами Qwen.

## Контекст

Проект уже использует:
- **Llama** (from scratch) — 50M, 150M, 600M, 1B
- **Qwen** — 500M для GEC
- **Pythia** — ранние эксперименты (14M)
- **SmolLM2** — прототипы в nano/ (360M, 1.7B)

Нужно: альтернативы для continued pre-training, fine-tuning, и архитектурные идеи для from-scratch.

---

## Топ кандидаты

### 1. Gemma 3 (Google) — 1B, 2B

**Почему интересна:**
- 256K vocab — огромный словарь, Kazakh Cyrillic уже покрыт без расширения
- Уникальная нормализация: RMSNorm до И после attention/FFN блоков — стабильнее при маленьких размерах
- Gemma3-1B — новейшая, 1B параметров, мультиязычная
- Gemma2-2B — одна из лучших 2B моделей на рынке, мультимодальная
- Хорошо документирована, Apache 2.0

**Для проекта:**
- Continued pre-training на казахском — самый быстрый путь к сильной 1B-2B модели
- Tokenizer уже хорош для Cyrillic (256K vocab)
- Ceiling model для линейки (Уровень 3 в доктрине)

**Минусы:**
- Минимум 1B — нет вариантов для микромоделей
- 256K vocab = большой embedding layer → неэффективно для <500M from-scratch
- Gemma-специфичные особенности могут усложнить custom training

**Вердикт: 🟢 Сильный кандидат для continued pre-training 1B-2B**

---

### 2. SmolLM2 / SmolLM3 (HuggingFace) — 135M, 360M, 1.7B / 3B

**Почему интересна:**
- Спроектирована специально для маленьких размеров (135M, 360M, 1.7B)
- SmolLM3-3B — 11T токенов обучения, 128K контекст, 6 языков, Apache 2.0
- Уже частично протестирована в nano/ (exp_012, exp_013)
- HuggingFace — авторы, максимальная совместимость с экосистемой
- SmolLM2-135M — идеальный размер для микромоделей (intent classifier, router)

**Для проекта:**
- SmolLM2-135M → fine-tune как intent classifier / language detector (Уровень 1)
- SmolLM2-360M → fine-tune для GEC, sentiment, classification (Уровень 2)
- SmolLM2-1.7B → continued pre-training на казахском (Уровень 2-3)
- SmolLM3-3B → ceiling model, teacher для distillation

**Минусы:**
- Tokenizer 49K — fertility на казахском неизвестна, вероятно хуже SozKZ-50K
- SmolLM2-135M больше англоцентрична
- SmolLM3-3B — нужно проверить мультиязычность

**Вердикт: 🟢 Лучший кандидат для микромоделей (135M-360M). Закрывает Уровень 1 доктрины.**

---

### 3. MobileLLM (Meta) — 125M, 350M, 650M, 1B

**Почему интересна:**
- Архитектура оптимизирована для маленьких моделей: **deep-narrow лучше wide-shallow** при <1B
- Shared embeddings (input/output) — экономит параметры
- GQA (Grouped Query Attention) — меньше KV cache
- MobileLLM-Pro 1B — SOTA среди 1B моделей, обгоняет Gemma3-1B и Llama3.2-1B
- MobileLLM-Flash: 350M, 650M, 1.4B — свежие (2026)
- Дистилляция от Llama-3.1-8B уже встроена в обучение
- 5T токенов обучения

**Для проекта:**
- Архитектурные идеи для from-scratch: deep-narrow + shared embeddings
- MobileLLM-350M → конкурент SmolLM2-360M для fine-tuning
- MobileLLM-1B → конкурент Gemma3-1B для continued pre-training
- Edge deployment: оптимизирована для телефонов и слабых серверов

**Минусы:**
- Английская модель, мало мультиязычных данных
- Tokenizer вероятно плохой для Kazakh (GPT-2 based, 32K)
- Нужен token embedding resize + continued pre-training

**Вердикт: 🟡 Интересна для архитектурных идей. Deep-narrow + shared embeddings стоит попробовать для from-scratch SozKZ.**

---

### 4. Falcon3 (TII) — 1B, 3B, 7B, 10B

**Почему интересна:**
- 1B получена pruning из 3B + knowledge distillation → компактная и сильная
- GQA (8 query heads, 4 KV heads) — эффективный inference
- Мультиязычные данные в обучении (web, code, STEM, multilingual)
- TII (Абу-Даби) — арабский и тюркские языки ближе к фокусу
- 80GT обучающих токенов

**Для проекта:**
- Falcon3-1B → continued pre-training на казахском
- Falcon3-3B → teacher model для distillation
- Potentially лучше для тюркских языков, чем западные модели

**Минусы:**
- Токенизатор — нужно проверить fertility на казахском
- Только 4 языка в Instruct-версии (en, fr, es, pt) — но Base может быть шире
- Pruned модель может быть хрупкой при дообучении

**Вердикт: 🟡 Проверить fertility. Если хорошая — сильный кандидат для 1B continued pre-training.**

---

### 5. OLMo 2 (Allen AI) — 1B, 7B, 13B, 32B

**Почему интересна:**
- **Полностью открытая**: код, данные, веса, логи обучения, промежуточные checkpoints
- 4T токенов обучения для 1B
- Двухэтапное обучение: web data → high-quality Dolmino mix
- Академическая модель — идеальна для исследований и воспроизводимости
- Все обучение задокументировано

**Для проекта:**
- Код обучения можно адаптировать для SozKZ pipeline
- Промежуточные checkpoints → можно изучить scaling laws
- 1B → continued pre-training
- Академический кредит для paper/grant

**Минусы:**
- Преимущественно английская (не мультиязычная)
- MHA вместо GQA — менее эффективный inference
- Tokenizer может быть плохим для казахского

**Вердикт: 🟡 Ценна для research/paper, но для production Gemma3 или MobileLLM сильнее.**

---

### 6. RWKV-7 "Goose" — 0.1B, 0.4B, 1.5B, 2.9B

**Почему интересна:**
- **Не трансформер.** RNN с параллельным обучением. O(1) memory при inference.
- World v3 dataset: 3.1T токенов, мультиязычный (включая нелатинские языки)
- SOTA среди 3B моделей на мультиязычных бенчмарках
- Линейная сложность — бесконечный контекст теоретически
- 0.1B и 0.4B — идеальные размеры для микромоделей

**Для проекта:**
- RWKV-0.1B / 0.4B → экстремально эффективные микромодели для router
- Мультиязычная World-модель может уже знать немного казахского
- Edge deployment без KV cache — работает на CPU / мобильных

**Минусы:**
- Другая архитектура — не совместима с HF transformers напрямую (нужен rwkv package)
- Экосистема меньше: меньше инструментов, LoRA, quantization
- Fine-tuning менее изучен, чем у трансформеров
- Debugging сложнее

**Вердикт: 🟡 Экзотический, но потенциально мощный для edge/router. Стоит попробовать RWKV-0.4B как router.**

---

### 7. StableLM 2 (Stability AI) — 1.6B

**Почему интересна:**
- 1.6B, обучена на 2T токенов — хорошо натренирована для размера
- Мультиязычная: EN, DE, FR, IT, ES, PT, NL + code
- Поддерживает GQA
- Проверенная архитектура

**Для проекта:**
- 1.6B → continued pre-training
- Мультиязычная база лучше, чем чисто английская

**Минусы:**
- Stability AI — компания нестабильна, поддержка может исчезнуть
- Нет маленьких вариантов (<1B)
- Нет Cyrillic в обучающих данных

**Вердикт: 🟢 Достойный кандидат для 1.6B continued pre-training, но не приоритет.**

---

## Рекомендации по уровням доктрины

### Уровень 1 — Микромодели (10-100M): Router, Intent, LangDetect

| Задача | Рекомендация | Альтернатива |
|--------|-------------|-------------|
| Intent classifier | **SmolLM2-135M fine-tune** | MobileLLM-125M fine-tune |
| Language detector | **SmolLM2-135M fine-tune** | RWKV-0.1B fine-tune |
| Toxicity filter | **SmolLM2-135M fine-tune** | Отдельный classifier (не LLM) |
| Router | **RWKV-0.4B fine-tune** | SmolLM2-135M fine-tune |

### Уровень 2 — SLM (150M-1B): GEC, Translation, FAQ

| Задача | Рекомендация | Альтернатива |
|--------|-------------|-------------|
| GEC (грамматика) | **SozKZ from-scratch 300M-600M** (уже работает) | MobileLLM-350M fine-tune |
| Translation kk↔ru | **SmolLM2-360M fine-tune** | Отдельная seq2seq модель |
| FAQ / короткие ответы | **SozKZ 300M SFT** | SmolLM2-360M SFT |
| Sentiment | **SozKZ 600M** (уже есть, loss 0.10) | — |

### Уровень 3 — Средние (1B-3B): Доменная экспертиза

| Задача | Рекомендация | Альтернатива |
|--------|-------------|-------------|
| Казахский continued pre-training | **Gemma3-1B** | Falcon3-1B |
| Билингвальный kk+ru | **EkiTil 600M from-scratch** (tokenizer готов) | Gemma3-1B continued |
| Teacher для distillation | **SmolLM3-3B** | Gemma2-2B |
| Юридический / госсектор | **Gemma3-1B fine-tune** | Falcon3-1B fine-tune |

### Уровень 4 — LLM (стратег)

Не обучаем. Используем внешние: Claude, Qwen3-8B/32B, GPT-OSS-120B для:
- Генерация synthetic data
- Distillation
- Аудит ответов маленьких моделей

---

## Архитектурные идеи для from-scratch SozKZ

На основе research MobileLLM и SmolLM:

### 1. Deep-narrow > wide-shallow (при <1B)

MobileLLM показала: при одинаковом бюджете параметров, **больше слоёв с меньшим hidden size** работает лучше, чем меньше слоёв с большим hidden size. Это противоречит стандартным scaling rules.

**Что это значит для SozKZ:**

| Текущая архитектура (Llama-like) | Предложение (MobileLLM-like) |
|----------------------------------|------------------------------|
| 300M: 24 layers, d=1024 | 300M: 30 layers, d=896 |
| 600M: 32 layers, d=1280 | 600M: 40 layers, d=1024 |

### 2. Shared embeddings (input = output)

Input embedding matrix = Output projection matrix (tied). Экономит ~vocab_size × hidden_dim параметров. При vocab=50K, d=1024 это ~50M параметров — существенно для 300M модели.

### 3. GQA обязательно

Grouped Query Attention: 8 query heads, 4 KV heads. Стандарт для всех новых моделей. Уменьшает KV cache при inference без потери качества.

---

## Стратегия следующих шагов

### Быстрые победы (можно начать сейчас)

1. **SmolLM2-135M → intent classifier** — fine-tune на казахских intent-ах. Маленькая модель, быстрое обучение, закрывает Уровень 1.
2. **Gemma3-1B → continued pre-training** — на казахском корпусе. Быстрый путь к сильной 1B модели без from-scratch.
3. **SozKZ 300M from-scratch** — с MobileLLM-like архитектурой (deep-narrow, shared embeddings). Заполнить дыру в линейке.

### Тесты (на облачном сервере)

Перед выбором — fertility test на казахском для всех кандидатов:
```bash
python3 scripts/eval/eval_candidates.py --fertility-only
```

Потом BPB test для топ-3 кандидатов:
```bash
python3 scripts/eval/eval_candidates.py --filter "gemma3,smollm2,falcon3"
```

### Не делать

- ❌ Не брать OLMo2 для production — только для research
- ❌ Не брать RWKV для основной линейки — экосистема не готова
- ❌ Не брать StableLM — компания нестабильна
- ❌ Не масштабировать from-scratch без тестирования MobileLLM-like архитектуры

---

## Итоговая матрица

| Модель | Размеры | Мультиязычность | Архитектура | Для SozKZ | Приоритет |
|--------|---------|----------------|-------------|-----------|-----------|
| **Gemma3** | 1B, 2B | ✅ Сильная | Transformer + unique norm | Continued pre-training 1B | 🔴 |
| **SmolLM2** | 135M, 360M, 1.7B | ⚠️ Средняя | Llama-like | Микромодели, fine-tune | 🔴 |
| **MobileLLM** | 125M-1.4B | ❌ English | Deep-narrow + shared emb | Архитектурные идеи | 🟡 |
| **SmolLM3** | 3B | ✅ 6 языков | Llama-like + 128K ctx | Teacher / ceiling | 🟡 |
| **Falcon3** | 1B, 3B | ⚠️ 4 языка | Transformer + GQA | Проверить fertility | 🟡 |
| **OLMo2** | 1B, 7B | ❌ English | MHA (no GQA) | Research / paper | 🟢 |
| **RWKV-7** | 0.1B-2.9B | ✅ World | RNN (не transformer) | Эксперимент для router | 🟢 |
| **StableLM2** | 1.6B | ⚠️ EU langs | Transformer + GQA | Backup для 1.6B | 🟢 |
