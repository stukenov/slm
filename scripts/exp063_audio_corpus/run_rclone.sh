#!/usr/bin/env bash
# exp063 — authenticated rclone pull of the Drive "AUDIO CORPUS" onto kaznu.
# remote 'gdrive' has root_folder_id = AUDIO CORPUS, so gdrive: == its contents.
set -uo pipefail
DEST="/root/til/gdrive_254/AUDIO CORPUS"
mkdir -p "$DEST"
rclone copy gdrive: "$DEST" \
  --transfers=8 --checkers=16 \
  --drive-acknowledge-abuse --drive-chunk-size=64M \
  --log-file=/root/til/rclone.log --stats=15s --stats-one-line -v
echo "RCLONE_EXIT=$?" >> /root/til/rclone.log
