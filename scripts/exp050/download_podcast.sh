#!/usr/bin/env bash
# exp050 — download a RU-KK podcast clip and convert to 16kHz mono WAV for ASR/diarization.
# Usage: download_podcast.sh <youtube_url> [start_seconds] [duration_seconds] [out_basename]
# Example: download_podcast.sh "https://youtu.be/XXXX" 60 600 podcast01
set -euo pipefail

URL="${1:?youtube url required}"
START="${2:-0}"
DUR="${3:-600}"          # default 10 min clip
NAME="${4:-podcast01}"
OUTDIR="/root/exp050/data"
mkdir -p "$OUTDIR"

VENV=/root/exp050/.venv
COOKIES=""
[ -f /root/exp050/cookies.txt ] && COOKIES="--cookies /root/exp050/cookies.txt"

echo "== downloading bestaudio =="
"$VENV/bin/yt-dlp" $COOKIES -f "bestaudio/best" --extract-audio --audio-format wav \
  -o "$OUTDIR/${NAME}_full.%(ext)s" "$URL"

FULL="$OUTDIR/${NAME}_full.wav"
CLIP="$OUTDIR/${NAME}.wav"

echo "== clipping ${START}s +${DUR}s, resample 16kHz mono =="
ffmpeg -y -ss "$START" -t "$DUR" -i "$FULL" -ac 1 -ar 16000 -c:a pcm_s16le "$CLIP" 2>/dev/null

echo "== result =="
ffprobe -v error -show_entries format=duration -of default=noprint_wrappers=1:nokey=1 "$CLIP"
ls -lh "$CLIP"
echo "CLIP_PATH=$CLIP"
