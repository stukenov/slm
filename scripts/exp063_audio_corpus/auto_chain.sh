#!/usr/bin/env bash
# exp063 — autonomous chain on kaznu: wait for the rclone copy to finish, then
# build + verify + upload to HF. Runs in its own screen so it completes even if
# the operator's session is stopped.
set -uo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"

echo "[auto_chain] waiting for rclone copy to finish ..."
while ! grep -q RCLONE_EXIT /root/til/rclone.log 2>/dev/null; do sleep 30; done
echo "[auto_chain] rclone done: $(grep RCLONE_EXIT /root/til/rclone.log | tail -1)"

# guard: only proceed if the copy exited 0
if ! grep -q "RCLONE_EXIT=0" /root/til/rclone.log; then
  echo "[auto_chain] rclone did NOT exit 0 — aborting publish. Inspect /root/til/rclone.log"
  exit 1
fi

exec bash "$DIR/publish.sh"
