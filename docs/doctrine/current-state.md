# Текущее состояние проекта SozKZ

> Аудит от 2026-05-17. Маппинг текущих активов на доктрину.

## Что уже построено

### Фундамент (Фаза 1 доктрины — частично завершена)

| Компонент | Статус | Детали |
|-----------|--------|--------|
| Tokenizer BPE-50K | ✅ Готов | Fertility ~1.8, опубликован как sozkz-vocab-gpt2-50k-kk-base-v1 |
| Tokenizer BPE-64K (билингв) | ✅ Готов | Fertility 1.56 kk+ru, ekitil-vocab-bpe-64k-kkru-v1 |
| Tokenizer MorphBPE-256K | 🔄 Эксперимент | exp039, морфемно-ориентированный |
| Llama 50M | ✅ Обучена | Loss 3.185, 9B токенов |
| Llama 150M | ✅ Обучена | Loss 2.985, 9B токенов |
| Llama 300M | ⚙️ Конфиг готов | Не обучена |
| Llama 600M | ✅ Обучена | Base + sentiment SFT (loss 0.10) |
| Llama 1B | ⚠️ Деградирована | exp028: QK-Norm несовместим с HF, checkpoint потерян |
| Llama 900M | 📋 Запланирована | exp019: Chinchilla-optimal, 17.8B токенов |
| Корпус данных | ✅ Собран | ~60M предложений, дедупликация, 12+ источников |
| Pre-tokenized dataset | ✅ Готов | 9B токенов, на HF Hub |

### Eval (Принцип 7 — хорошая база)

| Метрика | Инструмент | Статус |
|---------|-----------|--------|
| Perplexity / BPB | eval_bpb.py | ✅ |
| NER | eval_ner.py (WikiANN) | ✅ |
| Sentiment | eval_sentiment.py (KazSAnDRA) | ✅ |
| Multiple-Choice | eval_mc_bench.py | ✅ |
| Reading Comprehension | eval_belebele.py | ✅ |
| Topic Classification | eval_sib200.py | ✅ |
| Model Registry | model_registry.py | ✅ |
| Batch Eval | launch_batch_eval.py | ✅ |
| Морфология казахского | — | ❌ Нет |
| Галлюцинации | — | ❌ Нет |
| Latency / стоимость | — | ❌ Нет |
| Regression tests | — | ❌ Нет |

### GEC — грамматическая коррекция (специализация)

| Модель | Статус | Проблема |
|--------|--------|----------|
| 150M GEC v1-v4 | ✅ Опубликованы | Качество ограничено размером |
| 300M GEC v1-v4 | ✅ Опубликованы | 78% false positive (v3), улучшено в v4 |
| Qwen 500M GEC v3-v4 | ✅ Опубликованы | Лучше, но per-tag accuracy 6-31% |
| GEC production-grade | ❌ Не достигнут | Высокий false positive rate |

### MoE и Router (Принцип 9 — ранняя стадия)

| Компонент | Статус |
|-----------|--------|
| MoE upcycle code | ✅ Есть (moe_upcycle.py) |
| MoE trainer | ✅ Есть (moe_trainer.py) |
| MoE merge (3 стратегии) | ✅ Есть |
| Expert selection | ✅ Есть |
| Rule-based router (nano) | ✅ Прототип (langdetect, 100% routing) |
| Cascading LLM router | ✅ Прототип (nano exp_014-015, accuracy 79-92%) |
| Production router | ❌ Нет |

### Distillation (Принцип 8 — код готов)

| Модуль | Статус |
|--------|--------|
| distill_e2e.py | ✅ Есть |
| distill_progressive.py | ✅ Есть |
| distill_moe.py | ✅ Есть |
| distill_moe_ffn.py | ✅ Есть |
| Реальная дистилляция | ❌ Не проведена |

### Облачная инфраструктура

| Платформа | Статус |
|-----------|--------|
| vast.ai pipeline | ✅ Работает |
| RunPod (runpodctl) | ✅ Работает |
| CloudRift | ✅ Документирован |
| Google TPU (TRC grant) | ❌ Истёк |

## Чего нет

| Компонент доктрины | Статус | Критичность |
|--------------------|--------|-------------|
| Микромодели (10-100M, Уровень 1) | ❌ Нет | Высокая — нужны для router |
| Классификатор intent | ❌ Нет | Высокая |
| Детектор языка (обученный) | ❌ Нет (есть langdetect) | Средняя |
| Детектор токсичности | ❌ Нет | Средняя |
| Production router | ❌ Нет | Высокая |
| Model registry (inference) | ❌ Нет (есть eval registry) | Высокая |
| Inference gateway | ❌ Нет | Средняя |
| Feedback loop | ❌ Нет | Высокая |
| Мониторинг качества | ❌ Нет | Средняя |
| Regression tests | ❌ Нет | Высокая |
| Тест на морфологию | ❌ Нет | Высокая |
| Тест на галлюцинации | ❌ Нет | Средняя |
| Changelog моделей | ❌ Нет | Низкая |
| Datamix analysis | ⚠️ Частично (contamination.py) | Средняя |
| EkiTil bilingual model | ❌ Tokenizer готов, модель нет | Высокая |
| 300M base model | ❌ Конфиг есть, не обучена | Высокая |
| 900M/1B рабочая модель | ❌ exp028 деградирована | Высокая |
