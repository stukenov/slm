# Анализ v4 — Unix-философия, highload, старая школа

> v1: какую модель скачать (Запад)
> v2: какую модель скачать (Восток)
> v3: какую архитектуру использовать
> v4: как инженер из 2005 года построил бы ML-систему, которая работает 24/7 под нагрузкой

---

## Философия

### Unix: делай одно дело хорошо

```
cat request.txt | lang_detect | classify | route | generate | check | respond
```

Каждая модель — процесс. Stdin → stdout. Композиция через pipe. Падает одно звено — остальные работают. Заменил одно звено — остальные не заметили.

### Highload: boring technology wins

Если PostgreSQL решает задачу — не нужен MongoDB.
Если логистическая регрессия решает задачу — не нужен трансформер.
Если grep решает задачу — не нужен RAG.
Если nginx решает задачу — не нужен API gateway за $500/мес.

### Старая школа: проверено временем

n-gram работает с 1948 года.
TF-IDF работает с 1972 года.
BM25 работает с 1994 года.
Логистическая регрессия работает с 1958 года.

Они не модные. Они **работают**.

---

## Переосмысление стека SozKZ

### Уровень 1 — Микромодели: вообще не нейросети

v1-v3 предлагали SmolLM-135M, XLM-RoBERTa, RWKV для микрозадач. Старая школа говорит: **зачем нейросеть для задачи, которую решает 50 строк кода?**

| Задача | v1-v3 | Старая школа | Latency |
|--------|-------|-------------|---------|
| Language detect | SmolLM-135M (500ms) | **fastText lid.176 (0.1ms)** | 5000x быстрее |
| Intent classify | XLM-RoBERTa-125M (10ms) | **TF-IDF + LogReg (0.5ms)** | 20x быстрее |
| Toxicity | Encoder model (10ms) | **Keyword bloom filter + LogReg (0.2ms)** | 50x быстрее |
| Spam | LLM classifier | **Naive Bayes (0.1ms)** | 1000x быстрее |
| Router | LLM/Encoder | **Rule-based + score (0.01ms)** | 10000x быстрее |
| NER | Transformer | **CRF + Viterbi (1ms)** | 10x быстрее |
| Morphology | Neural parser | **FST (Finite State Transducer) (0.05ms)** | 200x быстрее |

**fastText** для language detection:
- 176 языков, включая казахский
- Одна файл-модель 917KB
- 0.1ms на запрос
- Точность 95%+
- Работает на Raspberry Pi

**TF-IDF + Logistic Regression** для intent classification:
- Обучается на ноутбуке за 30 секунд
- 1000 классов? Без проблем
- Результат интерпретируемый — можно понять, ПОЧЕМУ классифицировано так
- Не нужен GPU
- sklearn, 20 строк кода

**CRF (Conditional Random Fields)** для NER/POS:
- Стандарт NER до 2018 года
- Быстрый, детерминированный
- Работает хорошо на малых данных
- python-crfsuite

**FST (Finite State Transducers)** для казахской морфологии:
- Казахские суффиксы = конечный набор правил
- FST моделирует суффиксальные цепочки точно, не статистически
- Нет галлюцинаций — либо правило есть, либо нет
- Работает за микросекунды
- HFST toolkit, OpenFST

**Правило: нейросеть подключается, только когда старая школа не справляется.**

---

### Уровень 2 — SLM: llama.cpp, не Python

v1-v3 предполагали Python + transformers + PyTorch для inference. Старая школа:

**llama.cpp:**
- C/C++, нет Python в inference path
- GGUF формат: mmap модели прямо с диска, нет загрузки в RAM
- Quantization Q4_K_M: 300M модель = ~200MB файл
- ARM NEON, AVX2, CUDA, Metal — работает везде
- Один бинарник, нет зависимостей
- Статически слинкован
- Проверен миллионами пользователей

**Для SozKZ:**
- SozKZ-300M → конвертировать в GGUF Q4_K_M → 200MB файл
- `./main -m sozkz-300m-q4.gguf -p "Сәлем"` — готово
- Нет pip install, нет venv, нет torch, нет CUDA toolkit
- Работает на сервере за $5/мес (2 ядра, 2GB RAM)
- Работает на телефоне

**whisper.cpp** для ASR:
- То же самое, но для аудио → текст
- Один бинарник, C++, нет Python

**Правило: Production inference = C/C++. Python = training only.**

---

### Архитектура: Unix pipeline

```
                    ┌────────────────────────────────────┐
                    │           nginx (reverse proxy)     │
                    │         rate limit, SSL, logs       │
                    └──────────────┬─────────────────────┘
                                   │
                    ┌──────────────▼─────────────────────┐
                    │       router (Go/Rust, 50 строк)    │
                    │  fastText lang + TF-IDF intent      │
                    │  if simple → small model             │
                    │  if complex → big model               │
                    │  if translate → nllb                  │
                    └──┬──────┬──────┬──────┬─────────────┘
                       │      │      │      │
              ┌────────▼┐ ┌──▼────┐ ┌▼─────┐ ┌▼──────────┐
              │ llama.cpp│ │llama. │ │CTransl│ │  llama.   │
              │ sozkz-   │ │cpp    │ │ate2   │ │  cpp      │
              │ 150m-q4  │ │sozkz- │ │nllb   │ │  sozkz-   │
              │ (FAQ)    │ │300m-q4│ │(перевод│ │  600m-q4  │
              │          │ │(GEC)  │ │)      │ │  (сложное)│
              └────────┬─┘ └──┬───┘ └┬─────┘ └┬──────────┘
                       │      │      │         │
                    ┌──▼──────▼──────▼─────────▼─────────┐
                    │       checker (правила + CRF)        │
                    │   грамматика, формат, безопасность    │
                    └──────────────┬──────────────────────┘
                                   │
                    ┌──────────────▼──────────────────────┐
                    │       PostgreSQL (логи, feedback)     │
                    │     + Redis (кэш частых ответов)     │
                    └────────────────────────────────────┘
```

**Каждый компонент:**
- Отдельный процесс
- Общается через HTTP или Unix socket
- Мониторится через systemd
- Логи в stderr → journald
- Рестартуется автоматически
- Заменяется без остановки остальных

---

### Кэширование: 90% запросов одинаковые

Highload-инженер знает: большинство запросов повторяются.

```
Запрос → SHA256 hash → Redis lookup
  ├── HIT (90%) → return cached response (0.1ms)
  └── MISS (10%) → model inference → cache result → return
```

**Для SozKZ:**
- FAQ: 1000 популярных вопросов → кэш. Нагрузка на модель = 0.
- GEC: одинаковые ошибки повторяются. Кэш исправлений.
- Translation: одинаковые фразы. Кэш переводов.
- TTL: 1 час для FAQ, 24 часа для перевода, 7 дней для GEC.

**Правило: лучший inference — тот, который не запускался.**

---

### База знаний: PostgreSQL + pg_trgm, не vector DB

v3 предлагает BGE-M3 / e5-small для RAG. Старая школа:

**PostgreSQL + pg_trgm + ts_vector:**
- Full-text search с морфологией
- Trigram similarity для fuzzy match
- Одна БД для всего: данные, поиск, логи, кэш
- 1ms на запрос по 1M документов
- Проверено 20+ лет
- Backup, replication, ACID — бесплатно

**BM25 (rank_bm25):**
- Стандарт информационного поиска с 1994 года
- Лучше TF-IDF, почти такой же быстрый
- Не нужен GPU, не нужен embedding
- 1000 документов ищутся за <1ms

**Когда нужен vector search:**
- Когда BM25 не справляется (семантический поиск, "как сказать X по-другому")
- Тогда: pgvector в той же PostgreSQL, не отдельная база
- Или: sqlite-vss для edge deployment

**Правило: vector DB — это когда BM25 доказательно не хватает. Не раньше.**

---

### Мониторинг: Prometheus + Grafana, не SaaS

```yaml
# metrics каждого компонента
sozkz_requests_total{model="300m", intent="gec"} 14523
sozkz_latency_seconds{model="300m", quantile="0.99"} 0.234
sozkz_cache_hit_ratio 0.87
sozkz_error_total{type="timeout"} 3
sozkz_tokens_generated_total 892341
sozkz_model_load_time_seconds 1.2
```

- Prometheus scrapes каждый процесс
- Grafana дашборд: latency, throughput, errors, cache hit ratio
- Alertmanager: если p99 latency > 1s → telegram/email
- Один docker-compose, 3 контейнера

**Правило: если не измеряешь — не контролируешь.**

---

### Deployment: rsync, не Kubernetes

| Подход | Когда |
|--------|-------|
| rsync + ssh + systemd | 1-5 серверов (наш случай) |
| Docker Compose | 1 сервер, несколько процессов |
| Ansible | 5-20 серверов |
| Kubernetes | 20+ серверов, но и тогда подумай дважды |

```bash
# Deploy новой модели
rsync -avz sozkz-300m-q4.gguf server:/models/
ssh server "systemctl restart sozkz-300m"
```

3 команды. Нет CI/CD pipeline на 500 строк. Нет Helm charts. Нет ArgoCD.

**Правило: сложность deployment не должна превышать сложность модели.**

---

### Eval: diff, не dashboard

```bash
# Regression test
./run_eval.sh sozkz-300m-v2 > results_v2.txt
diff results_v1.txt results_v2.txt
```

- Eval prompts = текстовый файл
- Результаты = текстовый файл
- Сравнение = diff
- История = git
- Автоматизация = Makefile

```makefile
eval:
    ./eval_bpb sozkz-300m-q4.gguf < test_kk.txt > results/bpb.txt
    ./eval_gec sozkz-300m-q4.gguf < test_gec.txt > results/gec.txt
    ./eval_morphology sozkz-300m-q4.gguf < test_morph.txt > results/morph.txt
    diff results/ baseline/ || echo "REGRESSION DETECTED"

train:
    python3 -m slm.train --config configs/experiments/exp020.yaml

convert:
    python3 convert_to_gguf.py --model outputs/exp020 --output models/sozkz-300m.gguf
    llama-quantize models/sozkz-300m.gguf models/sozkz-300m-q4.gguf Q4_K_M

deploy:
    rsync -avz models/sozkz-300m-q4.gguf prod:/models/
    ssh prod "systemctl restart sozkz-300m"
```

**Правило: если eval не помещается в Makefile — он слишком сложный.**

---

## Старая школа: что использовать вместо модных решений

| Модная вещь | Старая школа | Почему |
|-------------|-------------|--------|
| LangChain | Shell pipeline | Меньше абстракций, быстрее debug |
| Vector DB (Pinecone, Weaviate) | PostgreSQL + pgvector | Одна БД, ACID, backup, бесплатно |
| RAG framework | BM25 + pg_trgm | 1ms, не нужен GPU |
| Kubernetes | systemd + rsync | 1-5 серверов не нужен K8s |
| vLLM + Ray | llama.cpp server | C++, mmap, quantized, 1 бинарник |
| HuggingFace Inference API | llama.cpp + nginx | Свой сервер, $5/мес, нет vendor lock |
| Transformer for classification | TF-IDF + LogReg | 0.5ms, интерпретируемый |
| Neural language detect | fastText lid.176 | 0.1ms, 917KB, 176 языков |
| Neural NER | CRF + features | 1ms, нет GPU, стабильный |
| Neural morphology | FST (HFST) | Детерминированный, нет галлюцинаций |
| RLHF | DPO | Проще, дешевле, доказано на казахском |
| SaaS мониторинг | Prometheus + Grafana | Open source, свой сервер |
| CI/CD pipeline | Makefile + rsync | 10 строк vs 500 строк YAML |
| MLflow / W&B | TensorBoard + git | Минимум зависимостей |
| Feature store | PostgreSQL таблица | Не нужна абстракция для 10 features |

---

## Полный стек SozKZ (старая школа)

### Training (Python)
```
Python + PyTorch + HF Transformers
configs/ (YAML)
Makefile для сборки
TensorBoard для мониторинга
git для версий
```

### Inference (C/C++)
```
llama.cpp (GGUF models)
CTranslate2 (NLLB translation)
whisper.cpp (ASR)
nginx (reverse proxy)
```

### Классификация (Python, но без GPU)
```
fastText (lang detect)
scikit-learn (TF-IDF + LogReg, intent)
python-crfsuite (NER)
```

### Морфология (нативные инструменты)
```
HFST / OpenFST (morphology)
hunspell (spellcheck)
apertium (rule-based translation, тюркские)
```

### Хранение
```
PostgreSQL (данные, логи, search, vectors)
Redis (кэш ответов)
Файловая система (модели, корпуса)
```

### Инфраструктура
```
nginx (proxy, rate limit, SSL)
systemd (process management)
rsync + ssh (deployment)
Makefile (build/eval/deploy)
Prometheus + Grafana (мониторинг)
cron (scheduled tasks)
journald (логи)
```

---

## Apertium — забытое оружие для тюркских

**Apertium** — rule-based machine translation система, специально сильная для тюркских языков.

- Пары: kk↔tr, kk↔ky, kk↔tt, tr↔az, tr↔uz
- Морфологический анализ казахского ВСТРОЕН
- Определяет части речи, суффиксы, формы
- Open source, работает оффлайн
- Разрабатывается с 2005 года

**Для SozKZ:**
- Морфологический анализатор казахского → предобработка данных для MorphBPE
- Rule-based перевод kk↔ky, kk↔tr → baseline для SozKZ Translate
- Лемматизация → лучший поиск в PostgreSQL
- POS tagging → features для CRF NER

**Это не замена нейронному переводу. Это фундамент для него.**

---

## Hunspell — проверка орфографии без модели

Hunspell казахский словарь:
- Определяет ошибки орфографии за микросекунды
- Морфологические правила казахского встроены
- Предлагает исправления
- Работает оффлайн, нет GPU

**Для SozKZ GEC pipeline:**
```
Текст → Hunspell (орфография, 0.01ms)
     → Apertium (морфология, 0.1ms)
     → CRF (синтаксис, 1ms)
     → SLM (только сложные случаи, 200ms)
```

95% ошибок ловятся до SLM. SLM работает только над тем, что старая школа не решила.

**Правило: дорогой GPU вызывается последним, не первым.**

---

## Итоговая философия

```
         ┌─────────────────────────────────┐
         │     Простые правила (0.01ms)     │  ← hunspell, regex, rules
         ├─────────────────────────────────┤
         │  Классическая ML (0.1-1ms)      │  ← fastText, TF-IDF, CRF, BM25
         ├─────────────────────────────────┤
         │  Маленькая SLM (10-50ms)        │  ← llama.cpp, GGUF Q4, 150M-300M
         ├─────────────────────────────────┤
         │  Большая SLM (100-500ms)        │  ← llama.cpp, 600M-1B
         ├─────────────────────────────────┤
         │  LLM (1-5s)                     │  ← external API, только когда надо
         └─────────────────────────────────┘

         Каждый уровень вызывается только если
         предыдущий не справился.
```

Это не "у нас ML-система". Это **инженерная система, которая иногда использует ML**.

Unix-подход: каждый компонент делает одно дело. Старая школа первая. Нейросеть — последняя.

Highload-подход: кэш → правила → классика → SLM → LLM. 90% запросов не доходят до GPU.

**Самая быстрая модель — та, которую не пришлось запускать.**
