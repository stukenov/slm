# Анализ v8 — Мультимодальная армия

> v6: Apple-подход (текст) → v7: данные + thinking + agents → v8: все модальности
> Не омни. Армия специалистов с единым командованием.

---

## Почему НЕ омни

Омни-модель (GPT-4o стиль: один трансформер для текста, речи, изображений, видео) — красивая идея. Но при SLM масштабе (50M-3B) это **капитуляция**:

| Проблема | Почему критично |
|----------|----------------|
| Capacity sharing | 300M параметров делятся между 4 модальностями = 75M на каждую. Плохо во всём |
| Данные | Нужны paired данные (текст+аудио+изображение). Для казахского их почти нет |
| Training | Многозадачный loss нестабилен. Модальности конкурируют за gradient budget |
| Latency | Один большой encoder → медленно на устройстве. Специалист быстрее |
| Итерации | Улучшил ASR — сломал OCR. Связанные модели медленно итерируются |

**Доктрина (Принцип 9):** "Не проси одну модель быть гением. Разбей задачу на цепочку простых побед."

Омни — это попытка построить одного гения. Мы строим армию.

### Когда омни имеет смысл

Только на уровне Max (1-3B), и только для **пар модальностей** (не всех сразу):
- Vision-Language (VLM): смотрит на документ + отвечает текстом
- Speech-Language (SLM+ASR): слышит + отвечает текстом

Полное омни (все модальности в одном) — задача для LLM-стратега (7B+), не для нашей армии.

---

## Архитектура: модальные отряды

```
                    ┌─────────────────────┐
                    │   SozKZ Router      │
                    │   (определяет тип   │
                    │    входных данных)   │
                    └─────────┬───────────┘
                              │
            ┌─────────┬───────┼───────┬──────────┐
            ▼         ▼       ▼       ▼          ▼
       ┌─────────┐ ┌──────┐ ┌─────┐ ┌────────┐ ┌──────┐
       │  Voice  │ │Vision│ │ Doc │ │  Text  │ │Embed │
       │  Squad  │ │Squad │ │Squad│ │ Squad  │ │Squad │
       └────┬────┘ └──┬───┘ └──┬──┘ └───┬────┘ └──┬───┘
            │         │        │        │          │
            ▼         ▼        ▼        ▼          ▼
       ASR + TTS   Classify  OCR+    SozKZ      Vector
                   Detect   Layout  Nano/Pro/Max  Search
```

Каждый отряд — независимый. Свои модели, свой eval, свои данные. Единый API через Router.

---

## Voice Squad — уши и голос

### ASR (Speech-to-Text)

Казахский ASR — критичная задача. Госсервисы, call-центры, accessibility.

#### Кандидаты

| Модель | Размер | Языки | Казахский | Подход |
|--------|--------|-------|-----------|--------|
| **Whisper-large-v3** | 1.5B | 100+ | ✅ есть | Fine-tune baseline |
| **Whisper-small** | 244M | 100+ | ✅ есть | Fine-tune → on-device Pro |
| **Whisper-tiny** | 39M | 100+ | ⚠️ слабый | Fine-tune → on-device Nano |
| **Moonshine** | 27M/61M | EN only | ❌ | Архитектура интересна, train from scratch |
| **wav2vec2-kk** | 300M | kk | ✅ | ISSAI, уже есть для казахского |
| **Conformer** | 10M-120M | настраивается | ❌ | Google ASR архитектура, эффективнее Whisper |
| **Canary** (NVIDIA) | 1B | multi | ⚠️ | NeMo framework, мультиязычный |

#### Рекомендация: Whisper fine-tune cascade

```
Whisper-large-v3 (1.5B) — teacher, серверный
    │ distillation
    ▼
Whisper-small-kk (244M) — Pro, на устройстве
    │ distillation + pruning
    ▼
Whisper-tiny-kk (39M) — Nano, фоновый, всегда слушает
```

**Почему Whisper, не from-scratch:**
- Whisper уже знает казахский (обучен на 680K часов, включая kk)
- Fine-tune на казахском датасете (KSC2, ISSAI) → WER < 10%
- Архитектура проверена, tooling богатый (faster-whisper, whisper.cpp)
- whisper.cpp = llama.cpp для аудио. CoreML конвертация из коробки

**Альтернатива — wav2vec2-kk (ISSAI):**
- Уже обучена на казахском
- Но: CTC-архитектура хуже Whisper seq2seq для длинных записей
- Использовать как **baseline для сравнения**, не как основу

#### Данные для ASR

| Датасет | Часы | Источник | Статус |
|---------|------|----------|--------|
| **KSC2** (Kazakh Speech Corpus 2) | 1200+ | ISSAI | ✅ Публичный |
| **Common Voice kk** | ~50 | Mozilla | ✅ Публичный |
| **FLEURS kk** | ~12 | Google | ✅ Публичный |
| **Казахское радио** (скрапить) | ∞ | Хабар, Қазақ радиосы | 🔴 Собрать |
| **Подкасты** | ~100 | YouTube, Spotify | 🔴 Собрать |
| **Парламент** | ~500 | Мажилис, Сенат | 🔴 Собрать (публичные записи) |
| **Synthetic** (TTS → ASR round-trip) | ~200 | Генерация | 🔴 Сгенерировать |

Готовность: ~1300 часов есть. Для fine-tune Whisper хватит (100 часов уже дают хороший результат). Для from-scratch нужно 5000+.

#### Метрики ASR

| Метрика | Nano (39M) | Pro (244M) | Max (1.5B) |
|---------|-----------|-----------|-----------|
| WER (Word Error Rate) | < 15% | < 8% | < 5% |
| Latency (1 сек аудио) | < 100ms | < 300ms | < 500ms |
| Real-time factor | < 0.1x | < 0.3x | < 0.5x |
| Размер на диске | ~80MB | ~500MB | ~3GB |
| Где работает | Телефон | Телефон/Ноутбук | Сервер |

---

### TTS (Text-to-Speech)

Казахский TTS — **пустое поле**. Нет хороших open-source решений. Это возможность.

#### Кандидаты

| Модель | Размер | Подход | Качество | On-device |
|--------|--------|--------|----------|-----------|
| **Piper** | 15-60M | VITS-based | Хорошее | ✅ Идеально |
| **Coqui XTTS v2** | 450M | Cross-lingual | Отличное | ⚠️ Тяжеловато |
| **F5-TTS** | 300M | Flow matching | Отличное | ⚠️ Среднее |
| **Kokoro** | 82M | StyleTTS2 | Очень хорошее | ✅ Хорошо |
| **Bark** | 800M | GPT-style | Отличное | ❌ Слишком большая |
| **StyleTTS 2** | 25-150M | Style-based | Отличное | ✅ Хорошо |
| **MARS5** | 200M | AR + NAR | Отличное | ⚠️ Среднее |
| **MeloTTS** | 50M | Multi-lang | Хорошее | ✅ Хорошо |

#### Рекомендация: Piper (Nano) + Kokoro/F5-TTS (Pro)

```
SozKZ Voice Nano — Piper (15-60M)
  - VITS архитектура: быстрый, лёгкий, on-device
  - Один голос, хорошее качество
  - Обучение: 10-20 часов чистого аудио одного диктора
  - Уже есть Piper для многих языков, framework готов
  - Идеально для accessibility, чтение SMS/уведомлений

SozKZ Voice Pro — Kokoro (82M) или F5-TTS (300M)
  - Несколько голосов, эмоции, стили
  - Zero-shot voice cloning (F5-TTS)
  - Для аудиокниг, навигации, ассистента
  - Fine-tune на казахских дикторах

SozKZ Voice Max — XTTS v2 (450M) или MARS5
  - Серверный, максимальное качество
  - Cross-lingual: читает казахский текст голосом из русского сэмпла
  - Для продакшн-озвучки, дубляжа
```

#### Данные для TTS

**Критично: нужны ЧИСТЫЕ записи дикторов.**

| Что нужно | Объём | Как получить |
|-----------|-------|-------------|
| 1 мужской диктор (kk) | 10-20 часов | Записать в студии. ~$500-1000 |
| 1 женский диктор (kk) | 10-20 часов | Записать в студии. ~$500-1000 |
| Дополнительные голоса | 2-5 часов каждый | Crowdsource или студия |
| Тексты для чтения | 5000+ предложений | Из корпуса, сбалансированные фонемы |

**Альтернатива:** найти существующие аудиокниги на казахском, выделить чистые сегменты. Меньше контроля, но бесплатно.

#### Метрики TTS

| Метрика | Nano (Piper) | Pro (Kokoro) | Max (XTTS) |
|---------|-------------|-------------|-----------|
| MOS (Mean Opinion Score) | > 3.5 | > 4.0 | > 4.3 |
| Latency (первый звук) | < 50ms | < 200ms | < 500ms |
| RTF (Real-time factor) | < 0.3x | < 0.5x | < 1.0x |
| Размер | ~30MB | ~200MB | ~1GB |
| Голосов | 1-2 | 3-5 | Любой (clone) |

---

## Vision Squad — глаза

### Классификация и детекция

Для казахского контекста: документы, вывески, номера авто, лица, жесты.

#### Кандидаты

| Модель | Размер | Задача | On-device |
|--------|--------|--------|-----------|
| **MobileNetV4** | 3-10M | Classification | ✅ Идеально |
| **EfficientNet-lite** | 5-15M | Classification | ✅ Хорошо |
| **YOLOv8-nano** | 3M | Detection | ✅ Идеально |
| **YOLOv8-small** | 11M | Detection | ✅ Хорошо |
| **YOLO11** | 2.6-56M | Detection | ✅ Хорошо |
| **SigLIP** | 86-400M | Vision-Language | ⚠️ Pro/Max |
| **DINOv2** | 21-300M | Visual features | ⚠️ Pro/Max |
| **RT-DETR** | 20-70M | Detection (real-time) | ✅ Pro |

#### Рекомендация

```
SozKZ Eye Nano — MobileNetV4 (3-10M) + YOLOv8-nano (3M)
  - Классификация документов (удостоверение/паспорт/справка)
  - Детекция текстовых областей на фото
  - 6-13M параметров, CoreML, < 10ms на iPhone

SozKZ Eye Pro — EfficientNet (15M) + YOLOv8-small (11M) + SigLIP (86M)
  - Детекция + классификация + описание изображений
  - "Что на фото?" на казахском
  - ~112M, на телефоне/ноутбуке

SozKZ Eye Max — DINOv2 (300M) + SigLIP-large (400M)
  - Visual features для поиска по изображениям
  - Vision-Language: вопросы по фото на казахском
  - Серверный
```

**Для казахского контекста important:**
- Fine-tune на казахских документах (удостоверение, тех.паспорт, ИИН-карта)
- Казахские вывески (кириллица + латиница)
- Казахская еда, одежда, архитектура (cultural classification)

---

## Document Squad — писари

Документооборот в Казахстане — огромный рынок. Госсектор, банки, нотариусы.

### OCR

#### Кандидаты

| Модель | Размер | Подход | Казахский |
|--------|--------|--------|-----------|
| **Tesseract 5** | ~15M | Traditional | ✅ kk language pack есть |
| **PaddleOCR** | 5-15M | PPOCR pipeline | ⚠️ Можно добавить kk |
| **EasyOCR** | ~20M | CRAFT + CRNN | ✅ kk есть |
| **TrOCR** | 60-330M | Transformer enc-dec | ❌ Fine-tune |
| **GOT-OCR 2.0** | 580M | Generalist OCR | ⚠️ Мультиязычный |
| **Surya** | ~100M | Donut-based | ⚠️ 90+ языков |
| **DocTR** | 15-30M | Detection + Recognition | ⚠️ Добавить kk |

#### Рекомендация: Pipeline, не монолит

```
SozKZ Doc Nano — PaddleOCR-mobile (5M) или Tesseract
  - Простой OCR: фото → текст
  - Казахская кириллица + латиница
  - On-device, < 200ms на фото
  
SozKZ Doc Pro — Surya (100M) или PaddleOCR + TrOCR-small (60M)
  - Сложные документы: таблицы, печати, рукописный текст
  - Layout analysis: где заголовок, где тело, где подпись
  - Fine-tune на казахских документах

SozKZ Doc Max — GOT-OCR (580M) или Florence-2 (230M)
  - Document understanding: "Что написано в этом договоре?"
  - OCR + Layout + Language понимание в одной модели
  - Серверный
```

### Document Understanding (VLM для документов)

| Модель | Размер | Что делает | Статус |
|--------|--------|-----------|--------|
| **Florence-2** | 230M/770M | OCR + Caption + Detection + Grounding | ✅ Open-source |
| **Donut** | 200M | Document parsing без OCR | ✅ Open-source |
| **LayoutLMv3** | 125-350M | Document layout + NER | ✅ Open-source |
| **Nougat** | 250M | Academic PDF → markdown | ✅ Open-source |
| **Moondream** | 1.8B | Tiny VLM | ✅ Open-source |
| **SmolVLM** | 256M/500M/2B | HuggingFace tiny VLM | ✅ Open-source |
| **PaliGemma 2** | 224M-3B | Google VLM | ✅ Open-source |

#### Рекомендация: Florence-2 (Pro) + SmolVLM (Max)

```
Florence-2-base (230M) — Doc Pro
  - Fine-tune на казахских документах
  - OCR + Layout + Caption в одной модели
  - Достаточно компактна для ноутбука

SmolVLM-500M или PaliGemma-224M — Doc Max
  - VLM: "Ответь на вопрос по этому документу"
  - Fine-tune на казахском (instruction data нужна)
  - Серверный или мощный ноутбук
```

**Killer feature:** Госслужащий фотографирует документ → SozKZ Doc Pro (on-device) → распознаёт текст + структуру + проверяет грамматику казахского → всё оффлайн.

---

## Embed Squad — разведка

Embedding модели — невидимая инфраструктура. Поиск, RAG, дедупликация, кластеризация.

### Text Embeddings

| Модель | Размер | Языки | Качество | On-device |
|--------|--------|-------|----------|-----------|
| **multilingual-e5-small** | 118M | 100+ | Хорошее | ✅ |
| **multilingual-e5-base** | 278M | 100+ | Отличное | ⚠️ |
| **BGE-M3** | 568M | 100+ | SOTA | ❌ Серверный |
| **GTE-multilingual** | 300M | 70+ | Отличное | ⚠️ |
| **jina-embeddings-v3** | 570M | 89 | SOTA | ❌ Серверный |
| **snowflake-arctic-embed-m** | 110M | multi | Хорошее | ✅ |
| **nomic-embed-text** | 137M | multi | Хорошее | ✅ |

#### Рекомендация

```
SozKZ Embed Nano — multilingual-e5-small (118M)
  - Fine-tune на казахских парах (query, passage)
  - On-device semantic search
  - 384-dim vectors, компактный индекс

SozKZ Embed Pro — GTE-multilingual (300M) или BGE-M3 fine-tune
  - Matryoshka dimensions (256/512/1024 — выбираешь размер)
  - Sparse + Dense hybrid (BGE-M3)
  - Серверный RAG pipeline

Не делать from-scratch. Fine-tune существующих multilingual моделей.
```

### Visual Embeddings

| Модель | Размер | Для чего |
|--------|--------|----------|
| **SigLIP-base** | 86M | Image-text matching |
| **DINOv2-small** | 21M | Visual similarity |
| **CLIP-ViT-B/16** | 86M | Image-text, legacy |

**Для SozKZ:** SigLIP-base fine-tune на казахском (image + kk caption pairs). Нужен казахский image captioning датасет — генерировать через teacher.

### Audio Embeddings

| Модель | Размер | Для чего |
|--------|--------|----------|
| **CLAP** | 86-600M | Audio-text matching |
| **Wav2Vec2 features** | 300M | Audio similarity |
| **ECAPA-TDNN** | 6-20M | Speaker ID |

**Для SozKZ:** ECAPA-TDNN (6M) для speaker verification — банки, госуслуги, call-центры. Маленькая, on-device, приватная.

---

## Сводная таблица: вся армия

### Nano tier (телефон, IoT, всегда включено)

| Отряд | Модель | Размер | Задача | Latency |
|-------|--------|--------|--------|---------|
| Text | SozKZ Nano | 50-100M | Автокоррекция, classify | 5ms |
| Voice ASR | Whisper-tiny-kk | 39M | Голос → текст | 100ms |
| Voice TTS | Piper-kk | 15-60M | Текст → голос | 50ms |
| Eye | MobileNetV4 + YOLOv8n | 6-13M | Classify + detect | 10ms |
| Doc | PaddleOCR-mobile | 5M | Фото → текст | 200ms |
| Embed | e5-small-kk | 118M | Локальный поиск | 20ms |
| Speaker | ECAPA-TDNN | 6M | Кто говорит | 10ms |
| **Итого Nano** | | **~250-400M** | | |

Всё вместе: **~500MB на устройстве** (quantized). Один iPhone вмещает целый гарнизон.

### Pro tier (телефон, планшет, ноутбук)

| Отряд | Модель | Размер | Задача | Latency |
|-------|--------|--------|--------|---------|
| Text | SozKZ Pro | 300-500M | GEC, перевод, чат, thinking | 200ms |
| Voice ASR | Whisper-small-kk | 244M | Точный ASR | 300ms |
| Voice TTS | Kokoro-kk | 82M | Несколько голосов | 200ms |
| Eye | SigLIP-base | 86M | Описание изображений | 100ms |
| Doc | Florence-2-base | 230M | OCR + Layout + Understanding | 500ms |
| Embed | GTE-multi | 300M | Семантический поиск | 50ms |
| **Итого Pro** | | **~1.2-1.5B** | | |

На устройстве: **~2-3GB** (quantized). MacBook Air, iPad Pro, хороший Android.

### Max tier (Mac, сервер)

| Отряд | Модель | Размер | Задача | Latency |
|-------|--------|--------|--------|---------|
| Text | SozKZ Max | 1-3B | Рассуждение, code, agents | 500ms |
| Voice ASR | Whisper-large-v3-kk | 1.5B | Максимальная точность | 500ms |
| Voice TTS | XTTS-v2-kk | 450M | Voice cloning, дубляж | 500ms |
| Eye | DINOv2-base | 86M | Visual features | 100ms |
| Doc | SmolVLM-500M | 500M | Document QA на казахском | 1s |
| Embed | BGE-M3 | 568M | SOTA поиск | 100ms |
| **Итого Max** | | **~4-6B** | | |

Сервер: один RTX 4090 (24GB) вмещает всю армию Max tier quantized.

---

## Routing: диспетчер модальностей

```
Вход (любой формат)
    │
    ├── Аудио? ──→ Voice Squad
    │                ├── Длинная запись → ASR Pro/Max
    │                └── Короткая команда → ASR Nano
    │
    ├── Изображение? ──→ Vision Squad
    │                      ├── Документ? → Doc Squad
    │                      ├── Фото предмета → Eye (classify)
    │                      └── Текст на фото → OCR → Text Squad
    │
    ├── Текст? ──→ Text Squad (v6 Nano/Pro/Max)
    │
    └── Мультимодальное? ──→ Комбинация
                              ├── Фото + вопрос → Doc Pro + Text Pro
                              ├── Голос + фото → ASR Nano + Eye Pro
                              └── Сложное → Max tier
```

Router — не нейросеть. Простые правила по MIME-type + fallback на classifier.

---

## Multimodal Bridge (вместо Omni)

Вместо одной омни-модели — **projection layers** между модальностями:

```
[Whisper encoder] ──projection──→ [SozKZ Text decoder]
  Аудио features        Linear      Генерирует текст

[SigLIP encoder] ──projection──→ [SozKZ Text decoder]
  Visual features        Linear      Отвечает по фото

[OCR + Layout] ──projection──→ [SozKZ Text decoder]
  Doc features          Linear      Отвечает по документу
```

**Подход LLaVA / SmolVLM:** заморозить энкодеры, заморозить текстовый декодер, обучить только projection (1-5M параметров). Дёшево, быстро, модульно.

Преимущества перед омни:
- Каждый encoder улучшается независимо
- Text decoder (SozKZ Pro/Max) тоже улучшается независимо
- Projection пересобирается за часы, не недели
- Можно добавить новую модальность без переобучения всего

### Конкретный план multimodal bridge

```
Этап 1: SozKZ Pro (text) + Whisper-small (ASR) → Speech-to-Text pipeline
         Нет projection, просто pipeline: ASR → текст → SozKZ

Этап 2: SozKZ Pro + SigLIP → VLM
         Projection layer, обучить на kk image captions
         "Что на фото?" → отвечает на казахском

Этап 3: SozKZ Pro + Florence-2 → DocVLM  
         "О чём этот документ?" → структурированный ответ
         Killer app для госсектора

Этап 4: SozKZ Max + все encoders → полный мультимодальный ассистент
         Голос + фото + текст → ответ голосом
         Это уже SozKZ Assistant, не набор моделей
```

---

## Данные по модальностям

### A-Speech: Речевые данные

| ID | Категория | Описание | Объём | Статус |
|----|-----------|----------|-------|--------|
| A-S1 | Чистая речь (studio) | Дикторы, аудиокниги | 50-100 ч | 🔴 Записать |
| A-S2 | Разговорная речь | Подкасты, интервью | 200+ ч | 🟡 Собрать |
| A-S3 | Шумная речь | Call-центр, улица | 100+ ч | 🔴 Собрать + аугментация |
| A-S4 | Code-switching kk/ru | Реальная речь казахов | 50+ ч | 🔴 Собрать |
| A-S5 | Диалекты | Западный, южный, стандартный | 30+ ч | 🔴 Собрать |
| A-S6 | Команды (short) | "Открой", "Позвони", "Найди" | 10K примеров | 🔴 Собрать |

### A-Vision: Визуальные данные

| ID | Категория | Описание | Объём | Статус |
|----|-----------|----------|-------|--------|
| A-V1 | Казахские документы | Удостоверение, паспорт, справки | 10K изображений | 🔴 Собрать |
| A-V2 | Вывески и текст | Улицы, магазины, kk+ru+lat | 5K | 🔴 Собрать |
| A-V3 | Image captions (kk) | Фото + описание на казахском | 50K | 🔴 Генерировать через teacher |
| A-V4 | Рукописный текст | Школьные тетради, записки | 5K | 🔴 Собрать |
| A-V5 | Печатный текст (kk) | Книги, газеты, OCR ground truth | 10K страниц | 🟡 Частично есть |
| A-V6 | Document QA pairs | Документ + вопрос + ответ | 20K | 🔴 Генерировать |

### Стоимость сбора

| Данные | Метод | Стоимость | Время |
|--------|-------|-----------|-------|
| Studio TTS (2 диктора) | Студийная запись | $1000-2000 | 2 недели |
| ASR fine-tune data | KSC2 + Common Voice | $0 (публичные) | 1 день скачать |
| Image captions (kk) | Teacher generation (Claude/GPT) | $100-200 | 3 дня |
| Document QA pairs | Teacher + ручная проверка | $200-300 | 1 неделя |
| OCR ground truth | Полуавтоматическая разметка | $300-500 | 2 недели |
| **Итого мультимодальные данные** | | **$1600-3000** | **~6 недель** |

---

## Продукты (расширение v6)

### 1. Казахский голосовой ассистент

```
Пользователь говорит → Whisper-tiny (ASR Nano, 100ms)
    → SozKZ Pro (текст, 200ms)
    → Piper (TTS Nano, 50ms)
    → Пользователь слышит ответ

Итого: 350ms voice-to-voice. Оффлайн. На телефоне.
```

Не Siri/Alexa для казахского. **Свой ассистент, работающий без интернета.**

### 2. Сканер документов

```
Фото документа → PaddleOCR (Doc Nano, 200ms)
    → SozKZ Pro (проверить грамматику, 200ms)
    → Структурированный текст + исправления

Удостоверение → OCR → Автозаполнение формы eGov
```

### 3. Переводчик с камеры

```
Камера → YOLOv8n (детекция текста, 10ms)
    → PaddleOCR (распознавание, 200ms)
    → SozKZ Pro (перевод kk↔ru, 200ms)
    → Overlay на экране (AR-стиль)
```

Google Lens, но казахский, оффлайн, приватный.

### 4. Accessibility

```
Экран → TTS Piper (читает вслух на казахском)
Речь → ASR Whisper-tiny (диктовка на казахском)
Фото → SigLIP + SozKZ Pro ("На фото трое людей на фоне гор")
```

Для слабовидящих и людей с ограниченными возможностями. On-device, приватно.

### 5. Education

```
Ученик говорит → ASR → SozKZ Pro (проверяет произношение)
Ученик пишет → OCR → SozKZ Pro (проверяет грамматику)
Ученик спрашивает → SozKZ Pro (отвечает, адаптируясь под уровень)
```

Мультимодальный тьютор казахского языка.

---

## Порядок развёртывания модальностей

### Фаза 1 — Текст (уже в процессе)

SozKZ Nano/Pro/Max text models. v6 + v7 план.

### Фаза 2 — Речь (месяц 3-4)

1. Fine-tune Whisper-small на KSC2 → ASR Pro
2. Distill → Whisper-tiny-kk → ASR Nano
3. Обучить Piper на одном дикторе → TTS Nano
4. Pipeline: ASR → Text → TTS

### Фаза 3 — Документы (месяц 4-5)

5. Fine-tune PaddleOCR на казахских документах → Doc Nano
6. Fine-tune Florence-2 на document layout → Doc Pro
7. Pipeline: OCR → Text GEC → структурированный вывод

### Фаза 4 — Vision (месяц 5-6)

8. Fine-tune SigLIP на казахских image captions → Eye Pro
9. Собрать VLM: SigLIP + SozKZ Pro + projection → мультимодальный
10. "Что на фото?" на казахском

### Фаза 5 — Мультимодальный мост (месяц 6-8)

11. Projection layers: все encoders → SozKZ decoder
12. SozKZ Assistant: голос + фото + текст → ответ голосом
13. Всё on-device для Nano/Pro тиров

---

## Итог: полная мультимодальная армия

| v6 (текст) | v8 (все модальности) |
|------------|---------------------|
| 3 модели (Nano/Pro/Max) | **~20 моделей** в 7 отрядах |
| Один tokenizer | Один tokenizer + modality encoders |
| Текстовый ввод/вывод | **Голос, фото, документ, текст** |
| Клавиатура + переводчик | **Ассистент, сканер, TTS, accessibility** |
| 500MB на устройстве | **~500MB Nano / ~3GB Pro** |
| Текстовый pipeline | **Мультимодальный router + bridge** |

**Не омни-модель. Армия специалистов с единым штабом.**

Каждый отряд обучается, тестируется и деплоится независимо. Но вместе они создают **полный мультимодальный стек для казахского языка** — то, чего сейчас не существует нигде в мире.

```
"Не один всадник, скачущий во все стороны.
 Десять отрядов, каждый знает свой манёвр.
 Один хан, отдающий один приказ."
```
