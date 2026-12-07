# Источники по узбекской морфологии и орфографии

В [downloads](downloads/) собраны четыре книги в PDF и официальные правила орфографии в HTML. Книги нужны для сверки правил. Сборка токенизатора читает только вручную заполненный [YAML](../../../tokenizers/uzbek-manual-bpe-v1/grammar.yaml). Копии источников хранятся локально, а ссылки и контрольные суммы входят в репозиторий.

| Источник | Местная копия | Что сверялось |
|---|---|---|
| Кабинет министров Узбекистана. [Oʻzbek tilining asosiy imlo qoidalari, № 339](https://lex.uz/uz/docs/-1625271), 1995 | [HTML](downloads/lexuz-339.html) | §§ 26, 31–37, 55. Узбекские буквосочетания, апостроф, изменение основы, выбор `g/k/q`, написание `-da/-dan/-di`, частицы. |
| N. Mahmudov, A. Nurmonov, A. Sobirov, D. Nabiyeva. [Ona tili, 6-sinf](https://static.oliygoh.uz/uploads/4/ona_tili_6_uzb.pdf), 4-е изд., 2017 | [PDF, 208 с.](downloads/mahmudov-et-al-ona-tili-6-2017.pdf) | С. 20–32, 37–101, 121–131, 133–173. Порядок морфем, залог, формы глагола, словообразование, число, прилагательные, числительные. |
| N. Mahmudov и др. [Ona tili, 7-sinf](https://static.oliygoh.uz/uploads/4/ona_tili_7_uzb.pdf), 4-е изд., 2017 | [PDF, 160 с.](downloads/mahmudov-et-al-ona-tili-7-2017.pdf) | С. 20–23, 45–70, 109–120. Местоимения, чередования при добавлении суффиксов, принадлежность, падеж, частицы. |
| K. Ismatulla, L. Clark. [Uzbek: Language Competencies for Peace Corps Volunteers in Uzbekistan](https://eric.ed.gov/?id=ED353829), 1992 | [PDF, 215 с.](downloads/ismatulla-clark-1992.pdf) | Введение, с. x–xiii. Категории числа, падежа, принадлежности и основы спряжения. Узбекские примеры в дореформенной кириллице. |
| A. F. Sjoberg. [Uzbek Structural Grammar](https://wals.info/refdb/record/Sjoberg-1963), 1963 | [PDF, 173 с. в скане](downloads/sjoberg-uzbek-structural-grammar.pdf) | Главы 4–6. Классы слов, типы аффиксов, именное и глагольное словоизменение. Транскрипция используется как справочная. |
| R. R. Sayfullayeva и др. [Hozirgi o‘zbek adabiy tili](https://lib.jdpu.uz/storage/uploads/files/Hozirgi%20o%60zbek%20adabiy%20tili.2020.pdf), 2020, ISBN 978-9943-6727-1-0 | Просмотрено онлайн. Прямая загрузка в рабочую папку недоступна. | Разделы о принадлежности и падежах, глагольных категориях, числе существительных и частицах. |

Прямые ссылки на [пособие Peace Corps](https://files.eric.ed.gov/fulltext/ED353829.pdf) и [скан Sjoberg](https://theswissbay.ch/pdf/Books/Linguistics/Mega%20linguistics%20pack/Turkic/Uzbek%20Structural%20Grammar%20%28Sjoberg%29.pdf) позволяют восстановить локальные копии. Контрольные суммы относятся к копиям, сохранённым 7 декабря 2026 года. Проверка из этой папки выполняется командой `shasum -a 256 -c SHA256SUMS`.

Для кириллической версии дополнительно использован [рабочий документ UNGEGN, 1996](downloads/ungegn-uzbek-romanization-1996.pdf). Он описывает соответствия узбекской кириллицы и латиницы, включая позиционное чтение `е` и буквы `ё/ю/я/ў/қ/ғ/ҳ`. [Версия в архиве](https://arhiiv.eki.ee/wgrs/v1_3/rom2_uz.pdf).
