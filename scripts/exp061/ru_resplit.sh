#!/usr/bin/env bash
# Split the 2 giant ru raw shards by line-count (pipe-safe) → many small shards → clean_par all cores.
set -u
cd /root/til
LOG=/root/til/ru_resplit.log
echo "=== ru resplit START $(date -u) ===" >> "$LOG"
rm -rf exp061_raw_ru_split exp061_clean/ru
mkdir -p exp061_raw_ru_split/ru
for f in ru_c4 ru_fineweb2; do
  echo "split $f $(date -u)" >> "$LOG"
  zcat exp061_raw/ru/$f.jsonl.gz | split -l 500000 -d -a3 - exp061_raw_ru_split/ru/${f}_
done
echo "raw parts: $(find exp061_raw_ru_split/ru -type f | wc -l) $(date -u)" >> "$LOG"
# parallel gzip → .jsonl.gz
find exp061_raw_ru_split/ru -type f ! -name '*.gz' | xargs -P 28 -I{} bash -c 'gzip -c "{}" > "{}.jsonl.gz" && rm "{}"'
echo "gz shards: $(ls exp061_raw_ru_split/ru/*.jsonl.gz 2>/dev/null | wc -l) $(date -u)" >> "$LOG"
/root/til/venv/bin/python /root/til/exp055/clean_par.py --in exp061_raw_ru_split --out exp061_clean/ru --procs 28 >> "$LOG" 2>&1
echo "=== ru reclean DONE $(date -u) ===" >> "$LOG"
