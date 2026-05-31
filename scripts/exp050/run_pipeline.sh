#!/usr/bin/env bash
# exp050 — full cascade PoC: ASR A/B + diarization + speaker-merge + Sherkala summary.
# Usage: run_pipeline.sh <clip_16k_wav>
set -uo pipefail
cd /root/exp050
CLIP="${1:?clip wav required}"
OUT=results; mkdir -p "$OUT"
export HF_TOKEN=$(cat ~/.cache/huggingface/token)
MAIN=.venv/bin/python
NEMO=.venv_nemo/bin/python

echo "##### 1. ASR A — NVIDIA FastConformer (KK+RU) #####"
$NEMO asr_nemo.py    "$CLIP" "$OUT/asr_nemo.json"    || echo "NEMO ASR FAILED"

echo "##### 2. ASR B — whisper-turbo-kaz-rus (LoRA) #####"
$MAIN asr_whisper.py "$CLIP" "$OUT/asr_whisper.json" || echo "WHISPER ASR FAILED"

echo "##### 3. Diarization — pyannote 3.1 #####"
$MAIN diarize.py     "$CLIP" "$OUT/diar.json"        || echo "DIAR FAILED"

echo "##### 4. Merge ASR+diarization #####"
[ -f "$OUT/asr_nemo.json" ]    && $MAIN merge.py "$OUT/asr_nemo.json"    "$OUT/diar.json" "$OUT/merged_nemo.json"    "$OUT/transcript_nemo.txt"
[ -f "$OUT/asr_whisper.json" ] && $MAIN merge.py "$OUT/asr_whisper.json" "$OUT/diar.json" "$OUT/merged_whisper.json" "$OUT/transcript_whisper.txt"

echo "##### 5. Summary — Sherkala-8B (on whisper transcript) #####"
SRC="$OUT/transcript_whisper.txt"; [ -f "$SRC" ] || SRC="$OUT/transcript_nemo.txt"
$MAIN summarize.py "$SRC" "$OUT/summary.txt" ru || echo "SUMMARY FAILED"

echo "##### DONE — artifacts in $OUT/ #####"
ls -la "$OUT"
