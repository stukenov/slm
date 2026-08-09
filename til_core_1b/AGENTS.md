# til_core_1b — GEC-часть уехала

Папка **не опустела**: base и instruct остались, уехала только GEC-линия.

## Уехало 2026-08-09 → `~/qazgramma/ml/training/til-core-gec/`

- `README_gec.md`
- `TIL-CORE-GEC-README.md`
- `gec_compare.py`
- `gec_ft.py`

Вместе с ними из соседней папки уехал весь `../scripts/gec/`:
`train_gec_tilcore.py`, `til_core_gec_lora.py`, `eval_gec_compare.py`.

## Что осталось

`README_base.md`, `README_instruct.md`, `TIL-CORE-README.md`,
`TIL-CORE-INSTRUCT-README.md`, `INSTRUCT_PLAN.md`, `sft_1b.py`,
`gen_sft.py`, `gen_instruct.py`, `gen_test.py`, `publish_base.py`
и три html — они про базовую и instruct-модели, не про GEC.

## Одна оговорка

`TIL-CORE-GEC-README.md` ссылался на `scripts/gec/til_core_gec_lora.py`
как на «mirrors `autoresearch/exp039_gec_qwen_500m.py`». Сам
`autoresearch/exp039_gec_qwen_500m.py` **остался здесь** — он часть
autoresearch, не Qazgramma.

## Если понадобится вернуть

`~/backups/qazgramma-migration-2026-08-09/slm.bundle` — полная история.
Журнал переезда — `~/qazgramma/MIGRATION.md`.
