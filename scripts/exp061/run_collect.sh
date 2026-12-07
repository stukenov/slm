#!/usr/bin/env bash
# exp061 — launch ru/en/math/code collection in 4 screens → /root/til/exp061_raw.
# Caps sized to variant A (final ru8/en8/code8/math6.4 B) with ~1.3x margin (clean/dedup loss).
# Tokenization deferred to H100; this only collects raw clean-able jsonl.
set -u
export HF_TOKEN="$(cat /root/til/.hf_token 2>/dev/null)"
OUT=/root/til/exp061_raw
V=/root/til/venv/bin/python
M=/root/til/exp061/sources_exp061.yaml

screen -S c_ru   -dm bash -c "$V /root/til/exp053/collect_kk.py --manifest $M --only ru_fineweb2   --out $OUT --max-docs 17000000 >> /root/til/exp061_ru.log 2>&1"
screen -S c_en   -dm bash -c "$V /root/til/exp053/collect_kk.py --manifest $M --only en_finewebedu --out $OUT --max-docs 17000000 >> /root/til/exp061_en.log 2>&1"
screen -S c_math -dm bash -c "$V /root/til/exp053/collect_kk.py --manifest $M --only math_owm,math_finemath --out $OUT --max-docs 15000000 >> /root/til/exp061_math.log 2>&1"
screen -S c_code -dm bash -c "$V /root/til/exp061/collect_code.py --out $OUT --max-docs 26000000 >> /root/til/exp061_code.log 2>&1"
sleep 2
screen -ls | grep -E "c_ru|c_en|c_math|c_code"
echo "launched exp061 collectors"
