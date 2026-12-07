# SozKZ Uzbek Manual BPE v1

Токенизатор для современного литературного узбекского в латинице. На вход принимает строку Unicode, на выходе возвращает идентификаторы, строки токенов и их позиции в исходном тексте. Лицензия кода и правил соответствует MIT в проекте SLM. Версия v1 от 7 декабря 2026 года. Источники собраны в [отдельной папке](../../docs/references/uzbek/README.md).

В [grammar.yaml](grammar.yaml) вручную записаны основы, формы аффиксов, порядок их присоединения и исключения. Например, именная цепочка допускает множественное число, принадлежность и падеж в этом порядке. После `k` дательный падеж пишется `-ka`, после `q` — `-qa`, в остальных случаях — `-ga`. Формы `-ler/-dar/-ter` не входят в парадигму множественного числа литературного узбекского.

| Вход | Токены |
|---|---|
| `kitoblarimizdan` | `kitob · lar · imiz · dan` |
| `qishloqqa` | `qishloq · qa` |
| `kelmayapti` | `kel · ma · yap · ti` |
| `ishchilarimizdan` | `ish · chi · lar · imiz · dan` |
| `O‘ZBEKISTONDA` | `O‘ZBEKISTON · DA` |

Сборщик превращает выбранные вручную единицы в упорядоченные бинарные слияния BPE. Частоты, корпус и BPE Trainer для сборки не используются. При токенизации правила сначала находят границы морфем, затем BPE работает внутри каждого фрагмента. Для незнакомой основы правило требует цепочку `-lar` с принадлежностью или падежом. В остальных случаях действуют обычные слияния BPE. Запасные токены представляют UTF-8, поэтому текст восстанавливается с исходным регистром, апострофами и пробелами.

Сборка и пробный запуск из корня репозитория с установленными зависимостями проекта:

```bash
PYTHONPATH=src python -m slm.uzbek_tokenizer build \
  --config configs/experiments/exp066_uz_manual_bpe.yaml

PYTHONPATH=src python -m slm.uzbek_tokenizer encode \
  --bundle tokenizers/uzbek-manual-bpe-v1 "Kitoblarimizdan qishloqqa"
```

Для обработки данных используйте загрузчик, который подключает грамматику. Сам по себе `bpe.json` загружается стандартной библиотекой Hugging Face Tokenizers и содержит слияния BPE. Грамматические границы подключает `load_uzbek_bpe` в Python.

```python
from pathlib import Path
from slm.uzbek_tokenizer import load_uzbek_bpe

tokenizer = load_uzbek_bpe(Path("tokenizers/uzbek-manual-bpe-v1"))
result = tokenizer.encode("kitoblarimizdan")
assert tokenizer.decode(result.ids, skip_special_tokens=False) == "kitoblarimizdan"
```

Морфологический слой работает со словом без контекста предложения. В омонимии выбирается один разбор, например `unga` разбирается как местоимение `u · n · ga`. Охват ограничен перечисленными правилами и основами, а кириллические тексты поддерживают обратимое кодирование без морфологического разбора. Размер словаря определяется его содержимым. [Результаты проверок](report.json) относятся к ручному набору примеров, качество на произвольном корпусе не измерялось.

[Новая версия на Hugging Face](https://huggingface.co/stukenov/sozuz-vocab-bpe-10k-uz-latn-cyrl-manual-v2) · [Сравнение v1 на FLORES-200](MODEL_CARD.md#comparison) · [Результаты в JSON](benchmark.json).
