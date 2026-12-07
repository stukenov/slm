# SozUZ Manual BPE v2

Единый токенизатор для узбекской латиницы и кириллицы. Ручная грамматика защищает границы морфем в обоих письмах. Сборка создаёт один словарь на **10 167 токенов** и одну таблицу на **9 732 слияния**. Корпус при сборке не используется.

| Вход | Токены |
|---|---|
| `kitoblarimizdan` | `kitob · lar · imiz · dan` |
| `китобларимиздан` | `китоб · лар · имиз · дан` |
| `қишлоққа` | `қишлоқ · қа` |
| `келмаяпти` | `кел · ма · яп · ти` |
| `ўқияпти` | `ўқи · яп · ти` |

Грамматика использует ручные соответствия букв и исключения, чтобы подобрать разбор. Токены сохраняют исходное письмо. Общие морфемные правила работают для обоих написаний. Для редких слов и смешивания письменностей внутри слова действует обычный BPE с байтовым резервом. Все 6 216 прежних ID и служебные ID сохранены. На проверке по FLORES-200 латинские последовательности ID полностью совпали с v1.

```sh
PYTHONPATH=src python -m slm.uzbek_tokenizer build \
  --config configs/experiments/exp068_uz_manual_bpe_biscript.yaml
PYTHONPATH=src python -m slm.uzbek_tokenizer encode \
  --bundle tokenizers/uzbek-manual-bpe-v2 "китобларимиздан kitoblarimizdan"
```

[Релиз на Hugging Face](https://huggingface.co/stukenov/sozuz-vocab-bpe-10k-uz-latn-cyrl-manual-v2) · [Карточка релиза](MODEL_CARD.md) · [Результаты сравнения](benchmark.json) · [Проверки правил](report.json) · [Источники](../../docs/references/uzbek/README.md).
