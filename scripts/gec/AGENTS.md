# Переехало в `~/qazgramma`

**Уехало 2026-08-09 → `~/qazgramma/ml/training/til-core-gec`**

## Что тут лежало

GEC на TIL-CORE: `train_gec_tilcore.py`, `til_core_gec_lora.py`, `eval_gec_compare.py`.

## Почему переехало

Всё по проекту Qazgramma собрано в один репозиторий `~/qazgramma`:
код трёх приложений, GEC-обучение, документы, инфраструктура,
доступы и переписки с Claude. Раньше это лежало в четырёх местах.

Вместе с ними уехали `til_core_1b/README_gec.md`, `TIL-CORE-GEC-README.md`, `gec_compare.py`, `gec_ft.py`. Base- и instruct-части TIL-CORE остались на месте — они не про GEC.

## Доступы к серверам этого куска

| Домен | Сервер | Вход |
|---|---|---|
| `turbo.qazgramma.kz:35035` | tilserver, RTX 5090 | `ssh -i ~/.ssh/id_rsa -p 31098 til_qazyna@178.89.109.22` |
| `qazgramma.kz`, `new.`, `app.` | шлюз tilalemi | `ssh -p 31022 rymbek@178.89.109.22` |
| `qazgramma-turbo.adapto.kz` | web | `ssh -p 2222 deploy@91.224.74.233` |

Пароль от первых двух — `til23serv`, он же `sudo`-пароль.

> ⚠️ Этот пароль лежит в `ansible/inventory.ini` коммита `798d0e2`, а это
> `origin/main` — то есть он уже на GitHub. Разбор в `~/qazgramma/SECURITY.md`.
> Пароль надо сменить.

Полная карта серверов, сертификатов и граблей — `~/qazgramma/infra/access/SERVERS.md`.


## Если что-то пошло не так

Полные бэкапы до переезда — в `~/backups/qazgramma-migration-2026-08-09/`:
bundle-ы всех трёх репозиториев и tar рабочих деревьев вместе
с незакоммиченным. Журнал переезда с проверками — `~/qazgramma/MIGRATION.md`.
