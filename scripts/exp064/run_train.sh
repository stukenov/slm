#!/bin/sh
# exp064 — train one BPE in a memory-capped container on a farm runner, log peak memory.
#   scripts/run_train.sh <name> <vocab> <fraction>      (from ~/build/exp064)
set -e
name=$1 vocab=$2 fraction=$3
mkdir -p outputs/tok
docker run -d --name "exp064-$name" -m 4g -u "$(id -u):$(id -g)" -e RAYON_NUM_THREADS=4 \
  -v "$HOME/build/exp064:/work" -w /work/scripts exp064-tok \
  python train_tok.py --out "/work/outputs/tok/$name" --vocab "$vocab" --fraction "$fraction" >/dev/null
start=$(date +%s)
while [ "$(docker inspect -f '{{.State.Running}}' "exp064-$name")" = true ]; do
  docker stats --no-stream --format '{{.MemUsage}}' "exp064-$name" >> "outputs/mem_$name.log"
  sleep 10
done
docker logs "exp064-$name" > "outputs/train_$name.log" 2>&1
echo "exit=$(docker inspect -f '{{.State.ExitCode}}' "exp064-$name") oom=$(docker inspect -f '{{.State.OOMKilled}}' "exp064-$name") seconds=$(( $(date +%s) - start ))" >> "outputs/train_$name.log"
docker rm "exp064-$name" >/dev/null
