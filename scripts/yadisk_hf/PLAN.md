# Plan — Yandex Disk → personal HF (gated, no README)

**Source:** https://disk.yandex.ru/d/s--pBcbU28UG3Q
Root "Загрузки" → 2 dirs: `курсы`, `Қазақша 600 кітап`.

**Target:** HF personal namespace `stukenov`, dataset repo, **private+gated (manual)**, **no README**.

**Worker:** kaznu `root@164.138.46.36:15126` (qazyna-126, 56 cores, 265G free, rclone/python3/curl).

## Steps
1. [enumerate] Walk Yandex public tree via public API (stdlib urllib). Print file count + total bytes. No download. → decide it fits in 265G.
2. [download] `yadl.py --download /root/yadisk_dl/data` on kaznu, mirror dir structure, resume-safe (skip if local size==remote). ThreadPool 12 workers. Run in screen/nohup, log to file.
3. [verify] Compare downloaded file count/bytes vs enumeration. Spot-check.
4. [repo] `hf repos create stukenov/<name> --type dataset --private`. (HF_TOKEN from stukenov login.)
5. [upload] `hf upload-large-folder stukenov/<name> /root/yadisk_dl/data --type dataset --no-report`. Resumable. NO README created.
6. [gate] `hf repos settings stukenov/<name> --type dataset --gated manual`.
7. [confirm] `hf datasets info` shows gated+private, file list matches. Report.

## Notes
- No README: do not pass any card; upload-large-folder won't synthesize one. Verify no README.md ends up in repo.
- Repo name: `stukenov/yadisk-kk-books600-courses` (dataset).
- Everything on kaznu so local machine bandwidth/disk untouched.
- Stoppable: download runs in screen `yadl`; kill with `screen -S yadl -X quit`.
