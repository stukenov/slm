#!/bin/bash
# Robust upload of okulyk's 13GB assets to HF under a saturated/flaky network.
# timeout per attempt so a hung hf-upload gets killed and retried; xet resumes
# from cached chunks so each attempt makes incremental progress.
cd /root/crawl_kk
REPO=TilQazyna/Til-Web-Raw-KK-v1
for i in $(seq 1 80); do
  on=$(python3 -c "from huggingface_hub import list_repo_files as L; print('okulyk.kz/assets.tar.zst' in L('$REPO',repo_type='dataset'))" 2>/dev/null)
  if [ "$on" = "True" ]; then
    echo "OKULYK ASSETS ON HF (attempt $i) $(date +%H:%M:%S)" > okulyk_assets.done
    echo "[okulyk] DONE attempt $i $(date +%H:%M:%S)"
    break
  fi
  echo "[okulyk] attempt $i start $(date +%H:%M:%S)"
  resolvectl flush-caches 2>/dev/null
  timeout 1500 flock /root/crawl_kk/.hf_upload.lock \
    hf upload "$REPO" okulyk.kz/assets.tar.zst okulyk.kz/assets.tar.zst \
    --repo-type dataset --commit-message "okulyk assets (13G)" >> okulyk.kz/upload4.out 2>&1
  echo "[okulyk] attempt $i rc=$? $(date +%H:%M:%S)"
  sleep 150
done
