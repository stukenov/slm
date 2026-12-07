#!/usr/bin/env python3
"""exp038 download-only: grab raw audio from YouTube, upload to HF in shards.

No GPU required. No Demucs/VAD/Whisper. Just download + upload.
Designed to run slowly on kaznu with throttling.

Safe to stop at any time (Ctrl+C or kill). On signal:
  - uploads partial shard to HF
  - syncs state (downloaded.jsonl, failed.jsonl) to HF
  - exits cleanly

Resume: just run again. Skips already-downloaded videos automatically.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import HfApi, create_repo

ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

logger = logging.getLogger("exp038_dl")

REPO_ID = "stukenov/sozkz-corpus-raw-kk-youtube-speech-v1"
SHARD_SIZE = 50
SLEEP_BETWEEN = 45
MAX_RETRIES = 3

# Global flag for graceful shutdown
_shutdown_requested = False


def _handle_signal(signum, frame):
    global _shutdown_requested
    _shutdown_requested = True
    logger.info("Shutdown requested (signal %d). Finishing current video...", signum)


signal.signal(signal.SIGINT, _handle_signal)
signal.signal(signal.SIGTERM, _handle_signal)


def get_hf_token() -> str:
    token = os.environ.get("HF_TOKEN")
    if not token:
        token_path = Path.home() / ".cache" / "huggingface" / "token"
        if token_path.exists():
            token = token_path.read_text(encoding="utf-8").strip()
    if not token:
        raise RuntimeError("HF_TOKEN required")
    return token


def resolve_yt_dlp() -> list[str]:
    yt_dlp = shutil.which("yt-dlp")
    if yt_dlp:
        return [yt_dlp]
    return [sys.executable, "-m", "yt_dlp"]


def cookies_opt() -> list[str]:
    backup = Path("/workspace/cookies_original.txt")
    target = Path("/workspace/cookies.txt")
    if backup.exists():
        shutil.copy2(backup, target)
        return ["--cookies", str(target)]
    for candidate in [target, Path.home() / "cookies.txt", Path("cookies.txt")]:
        if candidate.exists():
            return ["--cookies", str(candidate)]
    return []


def download_audio_opus(video: dict, output_dir: Path) -> Path | None:
    """Download audio as opus (compressed). Returns path or None on failure."""
    stem = f"{video.get('upload_date') or 'unknown'}_{video['video_id']}"
    opus_path = output_dir / f"{stem}.opus"
    if opus_path.exists():
        return opus_path

    yt_dlp_cmd = resolve_yt_dlp()
    cookies = cookies_opt()

    with TemporaryDirectory(prefix="exp038_dl_") as tmpdir_str:
        tmpdir = Path(tmpdir_str)
        tmp_out = tmpdir / f"{stem}.%(ext)s"

        cmd = yt_dlp_cmd + cookies + [
            "-f", "bestaudio/best",
            "--extract-audio",
            "--audio-format", "opus",
            "--audio-quality", "5",
            "--sleep-interval", "2",
            "--max-sleep-interval", "5",
            "--no-overwrites",
            "-o", str(tmp_out),
            video["webpage_url"],
        ]

        for attempt in range(MAX_RETRIES):
            try:
                subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=600)
                break
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
                if attempt < MAX_RETRIES - 1:
                    wait = 60 * (2 ** attempt)
                    logger.warning("Download failed attempt %d/%d for %s, retry in %ds",
                                   attempt + 1, MAX_RETRIES, video["video_id"], wait)
                    time.sleep(wait)
                else:
                    logger.error("Failed all retries for %s: %s", video["video_id"], exc)
                    return None

        downloaded = sorted(tmpdir.glob(f"{stem}.*"))
        if not downloaded:
            logger.error("No output file for %s", video["video_id"])
            return None

        shutil.move(str(downloaded[0]), str(opus_path))

    return opus_path


def load_seen_ids(state_dir: Path) -> set[str]:
    """Load already-processed video IDs from local state."""
    seen = set()
    for fname in ["downloaded.jsonl", "failed.jsonl"]:
        path = state_dir / fname
        if path.exists():
            with path.open("r") as f:
                for line in f:
                    if line.strip():
                        row = json.loads(line)
                        vid = row.get("video_id")
                        if vid:
                            seen.add(vid)
    return seen


def sync_seen_from_hub(api: HfApi, token: str, state_dir: Path) -> set[str]:
    """Load seen IDs from HF state (from full pipeline + download-only runs)."""
    seen = set()
    from huggingface_hub import hf_hub_download

    remote_files = [
        "state/processed_videos.jsonl",
        "state/rejected_videos.jsonl",
        "state/dl/downloaded.jsonl",
        "state/dl/failed.jsonl",
    ]
    for w in range(1, 5):
        remote_files.append(f"state/w{w}/processed_videos.jsonl")
        remote_files.append(f"state/w{w}/rejected_videos.jsonl")

    for remote_file in remote_files:
        try:
            path = hf_hub_download(REPO_ID, remote_file, repo_type="dataset", token=token)
            with open(path) as f:
                for line in f:
                    if line.strip():
                        row = json.loads(line)
                        vid = row.get("video_id")
                        if vid:
                            seen.add(vid)
        except Exception:
            pass
    return seen


def hf_retry(fn, *, max_retries: int = 3):
    for attempt in range(max_retries):
        try:
            return fn()
        except Exception as exc:
            if "429" in str(exc) and attempt < max_retries - 1:
                wait = 120 * (2 ** attempt)
                logger.warning("HF rate limit, retry in %ds", wait)
                time.sleep(wait)
            else:
                raise


def upload_shard(api: HfApi, token: str, shard_dir: Path, shard_name: str) -> bool:
    """Upload a shard folder to HF."""
    try:
        hf_retry(lambda: api.upload_folder(
            folder_path=str(shard_dir),
            repo_id=REPO_ID,
            repo_type="dataset",
            path_in_repo=f"raw_audio/{shard_name}",
            token=token,
            commit_message=f"exp038: raw audio {shard_name}",
        ))
        return True
    except Exception as exc:
        logger.error("Upload failed for %s: %s", shard_name, exc)
        return False


def sync_state_to_hf(api: HfApi, token: str, state_dir: Path) -> None:
    """Push local state files to HF for resume from any machine."""
    for fname in ["downloaded.jsonl", "failed.jsonl"]:
        local = state_dir / fname
        if not local.exists():
            continue
        try:
            hf_retry(lambda f=local, n=fname: api.upload_file(
                path_or_fileobj=str(f),
                path_in_repo=f"state/dl/{n}",
                repo_id=REPO_ID,
                repo_type="dataset",
                token=token,
                commit_message=f"exp038: sync dl state {n}",
            ))
        except Exception as exc:
            logger.warning("State sync failed for %s: %s", fname, exc)


def graceful_shutdown(api: HfApi, token: str, current_shard: Path, shard_count: int, state_dir: Path) -> None:
    """Upload partial work and sync state before exit."""
    logger.info("Graceful shutdown: uploading partial shard + state...")

    if shard_count > 0:
        shard_name = current_shard.name
        logger.info("Uploading partial shard %s (%d files)...", shard_name, shard_count)
        if upload_shard(api, token, current_shard, shard_name):
            shutil.rmtree(current_shard)
            logger.info("Partial shard uploaded and cleaned")

    sync_state_to_hf(api, token, state_dir)
    logger.info("State synced to HF. Safe to stop.")


def main():
    parser = argparse.ArgumentParser(description="Download-only audio collection (resumable)")
    parser.add_argument("--data-dir", default="./data/exp038_raw_download",
                        help="Local working directory")
    parser.add_argument("--max-videos", type=int, default=0,
                        help="Stop after N videos (0 = unlimited)")
    parser.add_argument("--sleep", type=int, default=SLEEP_BETWEEN,
                        help="Seconds between downloads")
    parser.add_argument("--shard-size", type=int, default=SHARD_SIZE,
                        help="Files per upload shard")
    parser.add_argument("--no-upload", action="store_true",
                        help="Skip HF upload, just download locally")
    parser.add_argument("--sync-every", type=int, default=5,
                        help="Sync state to HF every N shards")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(str(data_dir / "download.log"), mode="a"),
        ],
    )

    state_dir = data_dir / "state"
    state_dir.mkdir(exist_ok=True)

    token = get_hf_token()
    api = HfApi(token=token)

    create_repo(REPO_ID, repo_type="dataset", private=True, exist_ok=True, token=token)

    # Load selected videos from HF
    logger.info("Loading selected videos from HF...")
    from huggingface_hub import hf_hub_download
    manifest_path = hf_hub_download(REPO_ID, "state/selected_videos.jsonl", repo_type="dataset", token=token)
    videos = []
    with open(manifest_path) as f:
        for line in f:
            if line.strip():
                videos.append(json.loads(line))
    logger.info("Loaded %d selected videos", len(videos))

    # Load seen IDs (local + hub)
    logger.info("Syncing seen IDs...")
    seen_ids = load_seen_ids(state_dir)
    local_seen = len(seen_ids)
    hub_seen = sync_seen_from_hub(api, token, state_dir)
    seen_ids.update(hub_seen)
    logger.info("Already seen: %d (local %d, hub %d new)", len(seen_ids), local_seen, len(hub_seen) - local_seen if len(hub_seen) > local_seen else 0)

    # Filter to unseen
    todo = [v for v in videos if v.get("video_id") not in seen_ids]
    logger.info("Videos to download: %d", len(todo))

    if args.max_videos > 0:
        todo = todo[:args.max_videos]
        logger.info("Limited to %d videos", len(todo))

    downloaded_log = state_dir / "downloaded.jsonl"
    failed_log = state_dir / "failed.jsonl"

    # Find next shard index from local dirs
    shard_index = 0
    existing_shards = sorted(data_dir.glob("shard-*"))
    if existing_shards:
        last = existing_shards[-1].name
        try:
            shard_index = int(last.split("-")[1]) + 1
        except (ValueError, IndexError):
            pass

    current_shard = data_dir / f"shard-{shard_index:05d}"
    current_shard.mkdir(exist_ok=True)
    shard_count = len(list(current_shard.glob("*.opus")))

    total_downloaded = 0
    total_failed = 0
    shards_since_sync = 0
    start_time = time.time()

    for i, video in enumerate(todo):
        if _shutdown_requested:
            break

        vid_id = video["video_id"]
        logger.info("[%d/%d] Downloading %s | %s", i + 1, len(todo), vid_id, video.get("title", "")[:60])

        result_path = download_audio_opus(video, current_shard)

        if result_path and result_path.exists():
            size = result_path.stat().st_size
            total_downloaded += 1
            shard_count += 1

            record = {
                "video_id": vid_id,
                "channel": video.get("channel"),
                "title": video.get("title"),
                "upload_date": video.get("upload_date"),
                "file": result_path.name,
                "shard": current_shard.name,
                "size_bytes": size,
                "downloaded_at": datetime.now(timezone.utc).isoformat(),
            }
            with downloaded_log.open("a") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

            # Shard full → upload + rotate
            if shard_count >= args.shard_size:
                if not args.no_upload:
                    shard_name = current_shard.name
                    logger.info("Uploading shard %s (%d files)...", shard_name, shard_count)
                    if upload_shard(api, token, current_shard, shard_name):
                        shutil.rmtree(current_shard)
                        logger.info("Shard %s uploaded and cleaned", shard_name)
                        shards_since_sync += 1
                        if shards_since_sync >= args.sync_every:
                            sync_state_to_hf(api, token, state_dir)
                            shards_since_sync = 0
                    else:
                        logger.warning("Shard upload failed, keeping local")

                shard_index += 1
                current_shard = data_dir / f"shard-{shard_index:05d}"
                current_shard.mkdir(exist_ok=True)
                shard_count = 0
        else:
            total_failed += 1
            record = {
                "video_id": vid_id,
                "channel": video.get("channel"),
                "title": video.get("title"),
                "failed_at": datetime.now(timezone.utc).isoformat(),
            }
            with failed_log.open("a") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

        # Progress
        elapsed = time.time() - start_time
        rate = total_downloaded / (elapsed / 3600) if elapsed > 0 else 0
        logger.info("Progress: %d downloaded, %d failed, %.0f videos/hour", total_downloaded, total_failed, rate)

        # Throttle (skip if shutting down)
        if not _shutdown_requested and i < len(todo) - 1:
            time.sleep(args.sleep)

    # Graceful exit: upload remaining + sync state
    if not args.no_upload:
        graceful_shutdown(api, token, current_shard, shard_count, state_dir)

    elapsed = time.time() - start_time
    logger.info("Finished. %d downloaded, %d failed in %.1f hours. Exited cleanly.",
                total_downloaded, total_failed, elapsed / 3600)


if __name__ == "__main__":
    main()
