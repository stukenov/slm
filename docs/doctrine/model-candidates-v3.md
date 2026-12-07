# Анализ v3 — Что упустили оба предыдущих

> v1 bias: западные модели, "скачай и fine-tune"
> v2 bias: тюркский фокус, "наш язык особенный, нужна своя модель"
> v3: подходы, архитектуры и стратегии, которые оба анализа проигнорировали

---

## Что оба анализа делали одинаково неправильно

Оба спрашивали **"какую модель скачать?"** — но правильный вопрос:

**"Какие архитектурные и методологические решения дадут максимум при наших ограничениях?"**

Ограничения SozKZ:
- Бюджет: десятки-сотни $, не миллионы
- GPU: A10, RTX 4090/5090, vast.ai A100 (арендные)
- Данные: ~9B токенов казахского (мало)
- Язык: агглютинативный, кириллица, морфологически богатый
- Команда: маленькая

---

## 1. Byte-level модели — убить проблему tokenizer

**Проблема:** Для агглютинативных языков ЛЮБОЙ BPE tokenizer — компромисс. Суффиксы казахского режутся неправильно, fertility плохая, OOV-слова дробятся на символы.

**Решение: вообще не использовать tokenizer.**

### ByT5 (Google) — 300M, 580M

- Seq2seq модель, работает на уровне **байтов**, не токенов
- Нет tokenizer вообще — каждый UTF-8 байт = один "токен"
- Доказано: **лучше стандартных моделей на морфологически богатых языках**
- 101 язык включая казахский
- Идеален для GEC: byte-level = видит каждую букву и суффикс

**Для SozKZ:**
- ByT5-small (300M) → GEC модель. Никаких проблем с суффиксами, окончаниями, морфемами. Модель видит КАЖДЫЙ символ.
- Может быть лучше decoder-only для коррекции текста

**Минус:** Длинные последовательности (1 символ = ~2 байта кириллица), медленнее BPE-моделей в 3-5x.

### MEGABYTE (Meta)

- Byte-level, но с патч-архитектурой: группирует байты в патчи → обрабатывает патчами → декодирует побайтово
- Решает проблему скорости byte-level моделей
- Экспериментальная, но направление будущего

**Вердикт: 🔴 ByT5-small для GEC — попробовать немедленно. Может убить проблему false-positive rate.**

---

## 2. BitNet / 1-bit LLMs — 10x больше модель за те же деньги

**Проблема:** При бюджете $100-200 можно обучить 300M-1B модель. А если параметры в 1.58 бита вместо 16?

### BitNet b1.58 (Microsoft Research)

- Веса модели: {-1, 0, +1} — тернарные, 1.58 бит на параметр
- 1B BitNet ≈ производительность 3B обычной модели при том же compute
- Inference: нет умножений, только сложения → работает на CPU
- Memory: 10x меньше, чем fp16

**Для SozKZ:**
- BitNet 1B from-scratch → качество 3B модели при стоимости 1B
- Inference на CPU / edge devices без GPU
- Идеально для массового deployment (Принцип 3 доктрины: мобильность)

**Минус:** Нужна специальная training recipe. Нельзя просто квантовать готовую модель — надо обучать с нуля в 1.58-bit.

**Вердикт: 🟡 Экспериментально. Но если работает — game changer для SozKZ. 1B качества за стоимость 300M.**

---

## 3. Mamba-2 / State Space Models — вместо attention

**Проблема:** Transformer attention = O(n²) по длине. Для длинных документов (госдокументы, юридические тексты) — дорого.

### Mamba-2 (Carnegie Mellon / Princeton)

- State Space Model: линейная сложность, O(1) memory при inference
- Нет KV cache — каждый token обрабатывается за O(1)
- Конкурирует с Transformer на бенчмарках при меньшем compute
- Размеры: 130M, 370M, 780M, 1.3B, 2.8B

### Falcon-Mamba (TII) — 7B

- Mamba-архитектура + опыт Falcon команды
- Мультиязычная

**Для SozKZ:**
- Mamba-370M → router / classifier (O(1) inference, бесконечный контекст)
- Mamba-780M → обработка длинных документов (госсектор, юридика)
- Не нужен KV cache → меньше VRAM → дешевле serving

**Минус:** Экосистема тоньше. Меньше инструментов, LoRA, quantization. HF поддержка ещё развивается.

**Вердикт: 🟢 Для документных задач (Уровень 2-3). Не для основной линейки, но для специализации.**

---

## 4. Multi-Token Prediction — больше пользы из маленькой модели

**Проблема:** Стандартная модель предсказывает 1 следующий токен. Это неэффективно — модель "думает" о каждом токене одинаково, хотя некоторые тривиальны.

### Multi-Token Prediction (Meta, DeepSeek)

- Модель одновременно предсказывает 4-8 следующих токенов
- При обучении: лучше учит зависимости, быстрее сходится
- При inference: speculative decoding = 2-3x ускорение
- DeepSeek использует это в своих моделях

**Для SozKZ:**
- При обучении from-scratch — добавить multi-token head. Бесплатное улучшение.
- При inference — SozKZ-150M как draft model + SozKZ-600M как verifier = 2x скорость

**Минус:** Усложняет training loop. Нужна своя реализация.

**Вердикт: 🟡 Добавить в следующий from-scratch training. Низкий risk, высокий reward.**

---

## 5. Adapter Routing вместо одной модели на задачу

**Проблема:** Доктрина говорит "армия SLM-отрядов" — отдельная модель на каждую задачу. Но 10 моделей по 300M = 3B параметров в памяти.

### LoRA Routing

- Одна base модель (SozKZ-300M)
- 10 маленьких LoRA-адаптеров (по 5-20M каждый): GEC, sentiment, translate, classify, etc.
- Router выбирает адаптер → загружает → inference
- В памяти: 300M base + 20M active adapter = 320M вместо 3B

**Для SozKZ:**
- SozKZ-300M base + LoRA-GEC + LoRA-Sentiment + LoRA-Classify + LoRA-Translate
- Router выбирает нужный LoRA
- Один GPU обслуживает ВСЕ задачи
- Быстрое добавление нового "отряда" = обучить LoRA за часы

**Минус:** LoRA качество чуть ниже, чем полный fine-tune. Router должен быть быстрым.

**Вердикт: 🔴 Ключевой архитектурный паттерн для production. Меняет экономику deployment.**

---

## 6. Speculative Decoding — SozKZ-150M ускоряет SozKZ-600M

**Проблема:** Большая модель = медленный inference. Маленькая = быстрый, но хуже качество.

### Speculative Decoding

- SozKZ-150M генерирует 4-8 draft-токенов (быстро)
- SozKZ-600M проверяет все за один forward pass
- Принимает правильные, отклоняет неправильные
- Результат: **качество 600M, скорость близкая к 150M**
- Работает из коробки, не нужно дообучение

**Для SozKZ:**
- Линейка 50M-150M-300M-600M уже идеальна для speculative decoding
- SozKZ-50M drafts → SozKZ-300M verifies (тривиальные запросы)
- SozKZ-150M drafts → SozKZ-600M verifies (средние запросы)
- Бесплатное 2-3x ускорение inference

**Минус:** Нужен один GPU для обеих моделей одновременно. Модели должны использовать один tokenizer.

**Вердикт: 🔴 Бесплатное ускорение. Использовать существующую линейку. Нулевой cost внедрения.**

---

## 7. Model Merging — комбинировать без обучения

**Проблема:** Есть SozKZ-GEC и SozKZ-Sentiment. Хочется одну модель, которая делает оба.

### TIES / DARE / SLERP Merging

- Взять 2-3 fine-tuned модели с одной базой → merge весов
- TIES: убрать конфликтующие параметры, оставить согласованные
- DARE: случайно обнулить часть delta-весов, усилить остальные
- SLERP: сферическая интерполяция
- Результат: одна модель с навыками нескольких, **без дообучения**

**Для SozKZ:**
- Merge SozKZ-600M-GEC + SozKZ-600M-Sentiment → универсальная SozKZ-600M
- Merge разных checkpoint-ов для усреднения → лучше generalization
- Быстрый эксперимент: merge 3 LoRA-адаптера в один

**Минус:** Не всегда работает. Нужно тестировать каждую комбинацию.

**Вердикт: 🟢 Дешёвый эксперимент. Стоит попробовать на существующих моделях.**

---

## 8. Encoder-модели для классификации — не всё должно быть генеративным

**Проблема:** v1 и v2 предлагают LLM/decoder-only для ВСЕХ задач. Но для classification, NER, sentiment — encoder-модели (BERT-like) быстрее в 10-100x и точнее.

### Варианты

| Модель | Размер | Языки | Задачи |
|--------|--------|-------|--------|
| XLM-RoBERTa | 125M / 355M | 100 языков (вкл. казахский) | Classification, NER, sentiment |
| mDeBERTa-v3 | 86M / 304M | 100 языков | Classification, NER, QA |
| KazBERT (если есть) | ~100M | Казахский | Все downstream |

**Для SozKZ:**
- XLM-RoBERTa-base (125M) → intent classifier (Уровень 1). 10ms inference вместо 500ms от LLM.
- mDeBERTa-v3-base → sentiment, toxicity, language detection
- **Router не должен быть LLM.** Encoder-classifier работает в 100x быстрее.

**Минус:** Не генерирует текст. Только классификация и extraction.

**Вердикт: 🔴 Микромодели Уровня 1 должны быть encoder, не decoder. Радикально быстрее и дешевле.**

---

## 9. Embedding-модели для RAG — не забыть инфраструктуру

**Проблема:** Доктрина упоминает RAG, но оба анализа модели для RAG не рассмотрели.

### Кандидаты

| Модель | Размер | Языки | Dim |
|--------|--------|-------|-----|
| multilingual-e5-small | 118M | 100 языков | 384 |
| multilingual-e5-large | 560M | 100 языков | 1024 |
| BGE-M3 | 568M | 100+ языков | 1024 |
| Qwen3-Embedding-0.6B | 600M | 100+ языков | 1024 |

**Для SozKZ:**
- multilingual-e5-small → дешёвый RAG для массовых задач
- BGE-M3 → лучшее качество для юридического / государственного RAG
- Qwen3-Embedding → если Qwen хорош на казахском

**Вердикт: 🟡 Нужна для architecture (Принцип 10). Выбрать одну и протестировать на казахском.**

---

## 10. DPO вместо RLHF — выравнивание без reward model

**Проблема:** SFT-модели галлюцинируют и не следуют инструкциям стабильно. RLHF дорого.

### DPO (Direct Preference Optimization)

- Не нужна отдельная reward model
- Пары (хороший ответ, плохой ответ) → модель учится предпочитать хорошие
- Значительно дешевле RLHF
- Уже проверено на казахском (paper: "Development of Small-Scale Language Models for Low-Resource Languages, with a Focus on Kazakh and DPO")

**Для SozKZ:**
- После SFT → DPO для улучшения instruction following
- Пары можно генерировать через teacher LLM
- Уже есть research конкретно на казахском

**Вердикт: 🟡 Добавить после SFT-этапа. Исследование уже существует — использовать.**

---

## Исправленная стратегия

### Уровень 1 — Микромодели: НЕ LLM

| Задача | Было (v1/v2) | Должно быть |
|--------|-------------|-------------|
| Intent classifier | SmolLM2-135M decoder | **XLM-RoBERTa-base (125M) encoder** |
| Language detector | SmolLM2-135M decoder | **mDeBERTa (86M) encoder** |
| Toxicity | SmolLM2-135M decoder | **XLM-RoBERTa fine-tune encoder** |
| Router | RWKV / SmolLM decoder | **Encoder classifier + rules** |

Encoder → 10ms inference, не 500ms. 100x дешевле на serving.

### Уровень 2 — SLM: LoRA routing

| Было (v1/v2) | Должно быть |
|-------------|-------------|
| 5 отдельных 300M моделей | **1 base SozKZ-300M + 5 LoRA** |
| 5× GPU memory | **1× GPU memory** |
| 5× deployment | **1× deployment + router** |

### Уровень 2 — GEC: Byte-level

| Было (v1/v2) | Должно быть |
|-------------|-------------|
| Decoder-only 300M-500M | **ByT5-small (300M) byte-level** |
| BPE ломает суффиксы | **Видит каждый символ** |
| 78% false positive | **Потенциально ниже** |

### Inference: Speculative Decoding

| Было (v1/v2) | Должно быть |
|-------------|-------------|
| Каждая модель отдельно | **SozKZ-150M draft → SozKZ-600M verify** |
| Скорость 600M | **Скорость ~150M, качество 600M** |

### Training: Multi-Token Prediction + DPO

| Было (v1/v2) | Должно быть |
|-------------|-------------|
| Standard next-token | **Multi-token prediction (4-8 heads)** |
| SFT only | **SFT → DPO alignment** |

---

## Сводная таблица всех трёх анализов

| Подход | v1 (Западный) | v2 (Тюркский) | v3 (Этот) |
|--------|--------------|---------------|-----------|
| Base model | Gemma, SmolLM | mGPT-kk, Kumru | **Зависит от уровня** |
| Микромодели | Decoder LLM | Decoder LLM | **Encoder (XLM-R)** |
| GEC | Decoder-only | mT5 seq2seq | **ByT5 byte-level** |
| Deployment | 1 модель = 1 задача | 1 модель = 1 задача | **1 base + LoRA routing** |
| Inference | Стандартный | Стандартный | **Speculative decoding** |
| Training | Next-token | Next-token | **Multi-token + DPO** |
| Tokenizer | BPE extend | Morpheme BPE | **Byte-level для GEC, MorphBPE для остального** |
| Router | LLM-based | LLM-based | **Encoder classifier** |
| Efficiency | fp16/bf16 | fp16/bf16 | **BitNet 1.58-bit** |
| RAG | Не рассмотрен | Не рассмотрен | **BGE-M3 / e5-small** |
| Merging | Не рассмотрен | Не рассмотрен | **TIES/DARE merge** |

---

## Топ-5 действий из v3

1. **XLM-RoBERTa-base → intent/router.** Encoder, 125M, 10ms, 100 языков включая казахский. Не LLM.
2. **ByT5-small → GEC.** Byte-level, видит каждый суффикс. Потенциально убивает false-positive проблему.
3. **LoRA routing на SozKZ-300M/600M.** Один base, N адаптеров. Решает проблему serving N моделей.
4. **Speculative decoding: SozKZ-150M → SozKZ-600M.** Бесплатное 2-3x ускорение. Нулевой cost.
5. **DPO после SFT.** Research на казахском уже есть. Улучшает instruction following без reward model.
