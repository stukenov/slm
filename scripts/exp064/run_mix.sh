#!/bin/sh
# exp064 — one mix end to end on a farm runner: sample → BPE 128K → 64K cut → eval.
#   scripts/run_mix.sh v1a        (from ~/build/exp064, eval set already in outputs/eval)
set -e
mix=$1
D="docker run --rm -m 4g -u $(id -u):$(id -g) -e HF_HOME=/work/hf_cache -v $HOME/build/exp064:/work -w /work/scripts exp064-tok"
$D python build_sample.py --eval /work/outputs/eval --out "/work/outputs/sample_$mix" --total-mb 250 --mix "$mix" \
  > "outputs/build_sample_$mix.log" 2>&1
docker run --rm -m 4g -u "$(id -u):$(id -g)" -e RAYON_NUM_THREADS=4 -v "$HOME/build/exp064:/work" -w /work/scripts exp064-tok \
  python train_tok.py --sample "/work/outputs/sample_$mix/sample" --out "/work/outputs/tok/bpe128k_$mix" --vocab 131072 \
  > "outputs/train_bpe128k_$mix.log" 2>&1
$D python truncate_tok.py "/work/outputs/tok/bpe128k_$mix" "/work/outputs/tok/bpe64k_$mix" 65536
$D python eval_tok.py --eval /work/outputs/eval --out /work/outputs/results \
  "/work/outputs/tok/bpe128k_$mix" "/work/outputs/tok/bpe64k_$mix"
echo "done $mix"
