#!/bin/sh
# exp064 — dedup_study.py for several languages in a row on a farm runner (from ~/build/exp064).
#   setsid nohup scripts/run_dedup.sh kaz_Cyrl kir_Cyrl > /dev/null 2>&1 < /dev/null &
for lang in "$@"; do
  docker run --rm --name "exp064-dedup-$lang" -m 4g -u "$(id -u):$(id -g)" -e HF_HOME=/work/hf_cache \
    -v "$HOME/build/exp064:/work" -w /work/scripts exp064-tok python -u dedup_study.py "$lang" \
    > "outputs/dedup_$lang.log" 2>&1
  echo "exit=$?" >> "outputs/dedup_$lang.log"
done
