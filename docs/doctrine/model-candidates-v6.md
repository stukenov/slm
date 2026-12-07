# Анализ v6 — Подход Apple

> Если бы SozKZ строила команда с философией Apple.
> Вертикальная интеграция, hardware-software co-design, on-device, privacy, "it just works".

---

## Философия Apple применительно к SLM

### 1. Контроль всего стека

Apple не покупает компоненты и собирает. Apple проектирует чип → ОС → framework → приложение как единое целое.

Для SozKZ это значит:

```
Tokenizer (свой, MorphBPE)
    → Архитектура модели (своя, оптимизированная под железо)
        → Training framework (MLX)
            → Inference runtime (CoreML / MLX)
                → Hardware (Apple Silicon / Neural Engine)
                    → SDK для разработчиков
                        → Приложения для пользователей
```

Не "взяли Llama, сконвертировали в GGUF, запустили на llama.cpp". А **единый стек от токенизатора до пикселя на экране**.

### 2. On-device first

Apple не отправляет данные в облако, если можно обработать на устройстве. Для Казахстана это не просто удобство — это **суверенитет**:

- Госдокументы не покидают устройство
- Персональные данные граждан обрабатываются локально
- Работает без интернета (аул, степь, поезд)
- Нет зависимости от AWS/GCP/Azure
- Нет ежемесячных платежей за API

### 3. Меньше, но лучше

Apple выпускает не 15 моделей iPhone, а 4. Не 20 SLM, а 3-4 безупречных.

### 4. Опыт пользователя первичен

Не "мы обучили модель с loss 2.9". А "пользователь открыл приложение, написал на казахском, получил правильный ответ за 0.3 секунды, оффлайн, на своём телефоне".

---

## Архитектура: Apple-стиль

### Три модели. Не больше.

| Модель | Размер | Где работает | Задачи |
|--------|--------|-------------|--------|
| **SozKZ Nano** | 50-100M | Телефон, часы, IoT | Автокоррекция, автодополнение, классификация, lang detect |
| **SozKZ Pro** | 300-500M | Телефон, планшет, ноутбук | GEC, перевод, суммаризация, QA, чат |
| **SozKZ Max** | 1-3B | Mac, сервер | Сложное рассуждение, генерация, code, аудит, distillation |

Три модели. Один tokenizer. Один формат. Одна команда `sozkz.load("pro")`.

Как Apple Silicon: M1 → M1 Pro → M1 Max. Одна архитектура, три уровня мощности.

### Unified tokenizer

Apple не делает разные клавиатуры для iPhone и Mac. Один tokenizer для всех трёх моделей:

- **MorphBPE-50K** — морфемно-ориентированный, обученный на казахском
- Apertium для морфемной сегментации → BPE поверх
- Fertility < 1.5 на казахском (лучше любого generic tokenizer)
- Shared vocabulary = speculative decoding работает из коробки
- Shared embedding matrix = transfer learning между размерами

### Unified architecture

Одна архитектура, масштабированная по размерам:

```
SozKZ Nano:  12 layers, d=512,  4 heads, GQA 4/2
SozKZ Pro:   24 layers, d=768,  8 heads, GQA 8/4
SozKZ Max:   36 layers, d=1024, 16 heads, GQA 16/4
```

- Все три: RoPE, SwiGLU, RMSNorm, shared input/output embeddings
- GQA обязательно (маленький KV cache = быстрый inference на устройстве)
- Shared embeddings (MobileLLM insight) — экономия 25M параметров при vocab 50K

---

## MLX: training на Apple Silicon

Apple создала **MLX** — PyTorch-like framework, нативный для Apple Silicon.

**Почему MLX для SozKZ:**
- Unified memory (CPU = GPU = Neural Engine — одна память)
- Нет copy overhead между CPU и GPU
- M1/M2/M3/M4 с 16-96GB unified memory → обучение моделей до 3B локально
- Lazy evaluation → меньше пиковой памяти
- Нативная поддержка LoRA, QLoRA
- Ecosystem: mlx-lm, mlx-examples

```python
# Training SozKZ-Pro на M4 Max (64GB)
import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load, generate

model, tokenizer = load("sozkz-pro-300m")
# Fine-tune с LoRA на 16GB unified memory
```

**Когда не MLX:**
- Обучение from-scratch > 1B → vast.ai / RunPod (CUDA)
- MLX для: fine-tuning, LoRA, eval, inference, прототипирование

---

## CoreML: deployment на устройства

Apple конвертирует модели в **CoreML** формат → работает на Neural Engine (ANE).

**Neural Engine:**
- 16-core на M1, 38-core на M4 Max
- 15-38 TOPS (триллионов операций в секунду)
- Специализирован под матричные операции нейросетей
- Энергоэффективнее GPU в 3-5x

```
SozKZ-Nano (CoreML, ANE):
  - 50M параметров, INT4 = ~30MB файл
  - Inference: 5ms на iPhone 15
  - Энергия: почти не влияет на батарею
  - Работает в фоне, всегда доступна
```

**Для SozKZ:**
- SozKZ Nano → CoreML → ANE на телефоне = мгновенная автокоррекция казахского
- SozKZ Pro → CoreML → ANE на Mac = оффлайн GEC, перевод, чат
- Не "облачная модель с мобильным клиентом". Модель ЖИВЁТ на устройстве.

---

## Продукты, не модели

Apple не продаёт чипы. Apple продаёт iPhone. Точно так же SozKZ не продаёт checkpoint — SozKZ даёт продукты:

### 1. Казахская клавиатура с интеллектом

```
Пользователь печатает → SozKZ Nano (on-device, 5ms):
  - Автокоррекция казахских суффиксов
  - Предиктивный ввод следующего слова
  - Автоматическое переключение kk/ru
  - Исправление ә↔а, ө↔о, ү↔у, қ↔к ошибок
```

50M модель. 30MB на устройстве. Работает без интернета. Батарея не расходуется.

Это не "мы обучили SLM". Это **каждый казахоязычный пользователь пишет правильнее**.

### 2. Офлайн-переводчик kk↔ru

```
Текст → SozKZ Pro (on-device, 200ms):
  - Перевод казахский ↔ русский
  - Работает в самолёте, в ауле, в метро
  - Данные не покидают устройство
```

300M модель. 200MB на устройстве. Не Google Translate. Свой.

### 3. Документ-ассистент для госслужащих

```
Документ → SozKZ Pro (on-device):
  - Проверка грамматики казахского
  - Приведение к официальному стилю
  - Суммаризация длинных документов
  - Всё оффлайн — документы не покидают устройство
```

Это для МинЦифры, для акиматов, для госсектора. Аргумент: **данные никуда не утекают**.

### 4. SDK для разработчиков

```swift
import SozKZ

let engine = SozKZ.load(.pro)
let result = engine.correct("Менің атым Сакен, мен Астанада турамын")
// → "Менің атым Сакен, мен Астанада тұрамын"
```

Одна строка кода. Как CoreML. Как Vision framework. "It just works."

---

## Privacy-first: Private Cloud Compute

Когда on-device не хватает (SozKZ Max задачи), Apple использует **Private Cloud Compute**:

- Запрос шифруется на устройстве
- Обрабатывается на сервере в изолированной среде
- Результат возвращается зашифрованным
- Сервер НЕ сохраняет данные
- Можно аудировать (open source верификация)

**Для SozKZ:**
- Простые задачи → on-device (Nano/Pro)
- Сложные → Private SozKZ Cloud (Max)
- Сервер в Казахстане (data residency)
- Аудируемый код
- Госсектор может использовать без опасений

```
iPhone/Mac (on-device)          SozKZ Cloud (Казахстан)
┌─────────────────┐            ┌──────────────────┐
│ SozKZ Nano (50M)│            │ SozKZ Max (1-3B) │
│ SozKZ Pro (300M)│──encrypted─│ Encrypted compute│
│ Локально, быстро│            │ Без логов        │
└─────────────────┘            └──────────────────┘
     90% задач                      10% задач
```

---

## Вертикальная интеграция: от данных до UI

### Этап 1 — Данные (Apple не использует чужие датасеты)

Apple собирает свои данные. SozKZ тоже:

- **Apertium** → морфологический разбор всего корпуса
- **Quality scoring** → каждый текст получает оценку качества
- **Deduplication** → exact + near-duplicate removal
- **Domain tagging** → автоматическая разметка (новости, юр., разговорный)
- **Synthetic generation** → контролируемая генерация от teacher
- **Human review** → выборочная ручная проверка

Не "скачали MC4 и обучили". А **курированный, размеченный, проверенный корпус**.

Apple публиковала DCLM (DataComp for Language Models) — методология курирования данных. SozKZ может применить тот же подход.

### Этап 2 — Tokenizer (Apple делает свой)

- MorphBPE: Apertium сегментация → BPE поверх
- Оптимизирован под казахский, не адаптирован из английского
- Один tokenizer для Nano/Pro/Max
- Тестируется на fertility, coverage, edge cases

### Этап 3 — Архитектура (Apple OpenELM insight)

Apple исследовала **OpenELM** — layer-wise scaling:
- Не одинаковый hidden_dim для всех слоёв
- Нижние слои → меньше параметров (простые features)
- Верхние слои → больше параметров (сложные рассуждения)
- При том же total parameters → лучше качество

```
Стандартный:      d=768 для всех 24 слоёв
OpenELM-style:    d=512 → 640 → 768 → 896 → 1024 (растёт)
```

Для SozKZ Pro (300M) это может дать качество 400M при размере 300M.

### Этап 4 — Training

- MLX на Apple Silicon для fine-tuning и малых моделей
- CUDA (vast.ai) для from-scratch и больших
- Единый config формат (YAML, как сейчас)
- Reproducible: seed, data order, hyperparams — всё зафиксировано

### Этап 5 — Optimization

- Quantization-aware training (не post-training quantization)
- INT4 для on-device, INT8 для сервер
- Knowledge distillation: Max → Pro → Nano (каскадная)
- Pruning + fine-tuning (не просто обрезать)

### Этап 6 — Runtime

- CoreML для Apple устройств
- llama.cpp для Linux серверов
- ONNX Runtime для Windows/Android
- Один model checkpoint → автоматическая конвертация во все форматы

### Этап 7 — SDK

```
sozkz-swift     (iOS/macOS)
sozkz-python    (серверы, research)
sozkz-js        (web, electron)
sozkz-android   (Kotlin)
```

Одинаковый API. Одинаковый результат. "Write once, run anywhere."

### Этап 8 — Продукты

Не "вот модель на HF, делайте что хотите". А:
- Клавиатура
- Переводчик
- Документ-ассистент
- Education tutor
- SDK

---

## Каскадная дистилляция: Max → Pro → Nano

Apple-стиль: не обучать каждую модель отдельно. Обучить лучшую, потом СЖАТЬ:

```
SozKZ Max (1-3B)
  │ distillation
  ▼
SozKZ Pro (300M)
  │ distillation + pruning
  ▼
SozKZ Nano (50M)
  │ quantization INT4
  ▼
CoreML on-device (30MB)
```

Каждый уровень учится у предыдущего. Nano знает столько, сколько может вместить от Max.

Не три отдельные модели. Одна семья.

---

## Apple-style eval

Apple не публикует бенчмарки ради бенчмарков. Apple показывает **пользовательский опыт**:

| Метрика | Что измеряет | Цель |
|---------|-------------|------|
| Time to first token | Отзывчивость | < 100ms on-device |
| Characters per second | Скорость печати | > 50 chars/s |
| Battery drain per hour | Энергоэффективность | < 2% при активном использовании |
| Model size on disk | Место на устройстве | < 200MB (Pro), < 30MB (Nano) |
| Offline availability | Работает ли без интернета | 100% для Nano/Pro |
| Kazakh suffix accuracy | Правильность суффиксов | > 95% |
| False correction rate | Не ломает правильный текст | < 5% |
| User satisfaction | NPS | Измерять с первого дня |

Не "loss 2.9 на validation set". А **"пользователь ждёт 80ms, модель весит 150MB, батарея теряет 1.5% в час"**.

---

## Позиционирование

Apple никогда не говорит "наш чип слабее M4 Max конкурента". Apple говорит "самый быстрый чип в ноутбуке".

SozKZ Apple-стиль:

❌ "Мы сделали модель на 300M параметров, она хуже GPT-5"

✅ **"Первый казахский языковой движок, работающий на вашем телефоне без интернета. Мгновенная коррекция, перевод и ввод текста — приватно, оффлайн, бесплатно."**

Не сравнивать с GPT/Claude. Сравнивать с **отсутствием** казахского AI на устройствах.

---

## Итог: Apple-подход к SozKZ

| Аспект | Обычный подход | Apple-подход |
|--------|---------------|-------------|
| Продукт | "Вот checkpoint на HF" | "Вот клавиатура / переводчик / SDK" |
| Моделей | 15 разных | 3 (Nano/Pro/Max), одна семья |
| Tokenizer | Разный для разных моделей | Один MorphBPE для всех |
| Inference | Python + PyTorch | CoreML (ANE) / llama.cpp |
| Где работает | Облако | **На устройстве пользователя** |
| Данные пользователя | Уходят в облако | **Никуда не уходят** |
| Размер | "Чем больше, тем лучше" | "Чем меньше на устройстве, тем лучше" |
| Метрики | Loss, perplexity, BLEU | **Latency, battery, disk size, user NPS** |
| Дистилляция | Опционально | **Ядро стратегии**: Max → Pro → Nano |
| Качество | "Работает на бенчмарках" | **"Работает для пользователя"** |

**Одна семья моделей. Один tokenizer. Работает на устройстве. Данные приватны. It just works.**
