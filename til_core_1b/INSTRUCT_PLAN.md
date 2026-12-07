# Til Core Instruct — план (две модели: 1B + мелкая on-device)

> **For agentic workers:** REQUIRED SUB-SKILL: use superpowers:subagent-driven-development or
> superpowers:executing-plans to implement task-by-task. Steps use `- [ ]` checkboxes.

**Goal:** превратить базовую `Til-Core-1B` в инструктивную модель (`Til-Core-1B-Instruct`)
и обучить **мелкую** инструктивную сестру (`Til-Core-300M-Instruct`) для on-device,
с примерами и README, опубликовать обе на HF.

**Architecture:** SFT (full-finetune) поверх base-1B; мелкую — pretrain-distill из 1B
затем SFT. Чат-формат ChatML. Всё на 8×H200, FSDP, `NCCL_IB_DISABLE=1`, ручной `run8.sh`.

**Tech Stack:** transformers 5.x, datasets, FSDP (manual launcher), morphbpe-256k tokenizer.

---

## Phase 0 — данные для инструктинга

### Task 0.1: Собрать Kazakh instruction-датасет
**Files:** Create `scripts/build_sft.py`, Output `data/sft_kk/{train,val}.parquet`
- [ ] Источники: (a) перевод open instruct-наборов (Alpaca/Dolly/OASST) en→kk через base-prompt
      или готовые kk-наборы; (b) свои seed-инструкции (QA, переписывание, суммаризация,
      грамматика — переиспользовать GEC-корпус `sozkz-corpus-gec-benchmark-kk-v1` как
      "исправь ошибки" задачи); (c) self-instruct от gemma-3-27b (топ kk-модель из sweep).
- [ ] Формат: `{messages:[{role,content}...]}`, ChatML. Минимум 50–100k пар.
- [ ] Дедуп (MinHash, переиспользовать `scripts/minhash_dedup.py`), фильтр по длине ≤2048.
- [ ] Split 99/1 train/val.

### Task 0.2: Добавить chat-шаблон в токенайзер
**Files:** Modify tokenizer config (ChatML template)
- [ ] `tok.chat_template = ChatML` (`<|im_start|>role\n...<|im_end|>`).
- [ ] Спецтокены `<|im_start|>`/`<|im_end|>` — добавить (resize_token_embeddings в SFT).

---

## Phase 1 — Til-Core-1B-Instruct (SFT поверх base)

### Task 1.1: SFT-скрипт
**Files:** Create `scripts/sft_1b.py` (адаптация `train_1b.py`)
- [ ] Load base `model_1b`, resize embeddings под новые спецтокены.
- [ ] Маскирование loss: считать loss только по токенам ассистента (label=-100 на prompt).
- [ ] Collator: применять chat_template, truncate 2048, pad.
- [ ] Hyperparams: LR 1e-5 cosine, 3 эпохи, eff batch 128, warmup 3%, bf16, grad-ckpt.
- [ ] Запуск: `NP=8 ./run8.sh` (reuse, поменять script на sft_1b.py).

### Task 1.2: Обучить + валидировать
- [ ] Прогнать SFT (8×H200). Логи loss по ассистент-токенам.
- [ ] Тест-генерации на held-out инструкциях (QA, summarize, rewrite, grammar-fix).
- [ ] Сравнить с base на тех же промптах (должна следовать инструкции).

### Task 1.3: README + публикация
**Files:** Create `model_1b_instruct/README.md`
- [ ] Карта: chat-формат, примеры (вход→выход), train-детали, ограничения.
- [ ] Примеры: 5–6 диалогов (вопрос-ответ kk, суммаризация, исправление грамматики).
- [ ] `create_repo stukenov/Til-Core-1B-Instruct` (private) + upload.

---

## Phase 2 — Til-Core-300M-Instruct (мелкая on-device)

### Task 2.1: Конфиг мелкой base
**Files:** Modify `train_1b.py` → `train_300m.py`
- [ ] ~300M: hidden 1024, layers 12, heads 16/4 GQA, interm 2816, tied embed, ctx 2048.
      (с vocab 256k tied embed = 262M, +трансформер ~40M → ~300M.)
- [ ] Param-print подтвердить ≈0.3B.

### Task 2.2: Pretrain мелкой (быстро) ± distill
- [ ] Вариант A (просто): pretrain 300M на том же `tok_1b` (6.26B tok), ~2ч на 8×H200.
- [ ] Вариант B (лучше): KD — учить логиты base-1B (teacher) на том же корпусе
      (`KLDiv` + CE), temp 2.0. Дороже, но мелкая сильнее.
- [ ] Выбрать A для скорости MVP, B как улучшение.

### Task 2.3: SFT мелкой + публикация
- [ ] Тот же SFT-набор (Phase 0), `sft_300m.py` (reuse sft_1b, поменять модель).
- [ ] Тест-генерации, README с примерами + замер скорости (tok/s на 1 GPU / CPU).
- [ ] `create_repo stukenov/Til-Core-300M-Instruct` (private) + upload.

---

## Phase 3 — оценка обеих

### Task 3.1: Бенч на Kazakh-наборах
- [ ] Прогнать через `gemma_eval/run_gemma_bench.py` (understanding MC + GEC chrF +
      translation chrF) обе instruct-модели; добавить строки в `til-leaderboard.html`.
- [ ] Сравнить 1B-Instruct vs 300M-Instruct vs base vs топ open-модели из sweep.

---

## Заметки по железу (важно)
- `NCCL_IB_DISABLE=1` обязателен (IB-проба бокса крашит NCCL).
- `torchrun` сломан → ручной `run8.sh` (8 proc, env-rendezvous).
- venv: `/data/slm/exp039_qwen_500m_morphbpe256k/.venv` (torch 2.11, tf 5.10).
- HF_TOKEN нужен для gated morphbpe-токенайзера.
- Все репо — **private** по умолчанию (флип публично — одна команда).
