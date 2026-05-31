#!/usr/bin/env bash
# exp051 — summary stage via codex CLI (no local LLM: zero extra RAM on 8 GB Macs).
# Takes a plain TXT transcript ([hh:mm:ss] SPEAKER_XX: text) and produces summary.md.
#
# Usage: summarize_codex.sh <transcript.txt> [work_dir]
set -euo pipefail
TXT="$1"
WORK="${2:-$HOME/codex_summary_exp051}"
mkdir -p "$WORK"
cp "$TXT" "$WORK/transcript.txt"

cat > "$WORK/PROMPT.md" <<'EOF'
Прочитай файл `transcript.txt` в этой папке.

Это диаризованный транскрипт казахско-русского подкаста:
- формат строки: `[чч:мм:сс,мс] SPEAKER_XX: текст`
- спикеров несколько (групповой подкаст)
- речь смешанная: казахский + русский + code-switching внутри фраз
- текст СЫРОЙ из ASR (без пунктуации, строчными буквами, возможны ошибки распознавания)
- строки отсортированы по времени; реплики разных спикеров могут перекрываться

Сделай саммари на **русском** языке:
1. **О чём выпуск** — 4-6 предложений.
2. **Ключевые тезисы** — список.
3. **Участники** — что можно сказать по ролям спикеров (SPEAKER_XX), кто о чём говорит.
4. **Заметки по качеству** — если есть явные места, где ASR/диаризация ошиблись.

Не переписывай весь транскрипт. Только саммари. Сохрани результат в файл `summary.md`.
EOF

echo "[codex] summarizing -> $WORK/summary.md"
codex exec -C "$WORK" -s workspace-write --skip-git-repo-check \
  "Выполни инструкции из файла PROMPT.md в этой папке."
echo "[codex] done: $WORK/summary.md"
