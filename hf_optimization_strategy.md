# HF Account Optimization Strategy — stukenov

**Date:** 2026-06-11
**Scope:** personal account `stukenov` only (78 models, 60 datasets, 6 spaces). TilQazyna / rtrk orgs untouched.
**Total used storage:** ~2.23 TB (1.55 TB excl. yadisk + ~0.68 TB yadisk)

## Key findings

1. **338 GB dead git history** (orphaned LFS blobs from overwritten revisions) — recoverable via `super_squash_history`, no re-download needed, content unchanged.
2. **170 GB training checkpoints** sitting in model repo trees (omniaudio ASR/CTC, ekitil-checkpoints, kzcalm) — most repos have 20–87 intermediate checkpoints, several have NO final model at root.
3. **~680 GB `yadisk-kk-books600-courses`** — 741.9 GB "курсы" (29,108 video files) + 3.7 GB "Қазақша 600 кітап". PUBLIC repo. Course videos = likely copyright/ToS risk, not NLP data.
4. **~250 GB superseded tokenized corpora** — regenerable on kaznu from clean corpus + tokenizer.
5. **Paper integrity gaps** (gec-paper/til-core references):
   - `stukenov/sozkz-core-gpt2-50k-kk-base-v1` — referenced in paper, repo is EMPTY (0 bytes)
   - `stukenov/kazakh-bpe-32k` — referenced in paper, repo DOES NOT EXIST (local copy at `~/slm/tokenizers/kazakh-bpe-32k`)
6. **10 empty (0-byte) repos** — junk.
7. **~158 GB in private repos** (youtube-speech 125, KazATTSD 15, puh-datasets 6, puh-junk 5, nllb-ckpt 5.5, myqaz 1.7) — private storage above free quota is billed; check https://huggingface.co/settings/billing

## Must keep (paper / active)

| Repo | Why |
|---|---|
| sozkz-corpus-clean-v3 (35 GB tree) | referenced in paper, dl=172 |
| sozkz-corpus-tokenized-kk-morphbpe256k-v1 (49.6 GB) | referenced in paper |
| sozkz-morphbpe-256k-kk-v1 | referenced in paper |
| all sozkz-*-gec-* models (llama-300m v1–v4, qwen-500m v1–v4, 600m, 1b, mt5, nllb) | EXPERIMENT_LOG / GEC paper lineage, each <2.6 GB |
| sozkz-corpus-segmented-kk-v1 | dl=236, active |
| sozkz-corpus-gec-benchmark-kk-v1 | paper benchmark, dl=92 |
| myqaz-data (priv) | active project |

## Phase 0 — Fix paper gaps (no deletions)
- Upload weights to `sozkz-core-gpt2-50k-kk-base-v1` (find ckpt on kaznu/local) or fix paper reference.
- Create `stukenov/kazakh-bpe-32k` from `~/slm/tokenizers/kazakh-bpe-32k` (tiny) or fix paper reference.

## Phase 1 — Super-squash (≈ 230 GB freed, zero content loss)
`HfApi.super_squash_history()` on repos staying as-is (skip repos slated for deletion/pruning):

| Repo | Dead history |
|---|---|
| sozkz-core-llama-1b-kk-base-v1 | 90.5 GB |
| sozkz-asr-mels-kk-v1 | 51.4 GB |
| sozkz-corpus-clean-v3 | 35.2 GB |
| kaznet-crawl-raw | 31.0 GB |
| sozkz-corpus-clean-enkk-fineweb-edu-v1 | 17.2 GB |
| sozkz-core-llama-1b-kk-instruct-v1 | 8.6 GB |
| sozkz-corpus-tokenized-kk-morphbpe100k-v1 | 2.3 GB |
| misc small | ~3 GB |

Caveat: squash erases revision history (old commits unrecoverable). Content of current revision fully preserved.

## Phase 2 — Checkpoint pruning via kaznu (≈ 150 GB freed)
For each repo: identify final/best ckpt → download to kaznu → promote to repo root with proper config → delete `checkpoint-*` dirs → super-squash.

| Repo | Ckpt bloat | Action |
|---|---|---|
| ekitil-core-qwen3-600m-kkru-checkpoints | 40.4 GB | final already lives in `ekitil-core-qwen3-600m-kkru-base-v1` → DELETE whole repo (or keep step_4500 only) |
| sozkz-core-omniaudio-150m-kk-asr-v1 | 34.2 GB | promote final ckpt, prune rest |
| sozkz-core-omniaudio-1b-kk-ctc-v1 | 21.5 GB | same |
| sozkz-core-omniaudio-300m-kk-asr-v1 | 17.6 GB | same |
| kzcalm-baseline-v1 | 16.4 GB | keep checkpoint-45000 + root .pt |
| sozkz-core-omniaudio-50m-kk-asr-v1 | 12.4 GB | same |
| sozkz-core-omniaudio-600m-kk-ctc-v1 | 10.8 GB | same |
| sozkz-core-omniaudio-600m-kk-asr-v1 | 7.7 GB | same |
| ekitil-core-qwen3-300m-kkru-checkpoints | 4.4 GB | final in base-v1 → delete repo |
| omniaudio ctc 150m/300m/50m | ~5 GB | prune |

## Phase 3 — Superseded tokenized corpora (≈ 200–300 GB, NEEDS CONFIRM)
All regenerable on kaznu from clean corpus + tokenizer:

| Repo | Used | Verdict |
|---|---|---|
| sozkz-corpus-tokenized-enkk-200k-v1 | 124.9 GB | delete (Feb, superseded) |
| sozkz-corpus-tokenized-kk-llama50k-v6-part1 | 107.8 GB | delete if 1b-base training done (it is, v1 published 04-03) |
| sozkz-corpus-tokenized-kk-llama50m-v1 | 35.8 GB | delete |
| sozkz-corpus-tokenized-enkk-fineweb-edu-v1 | 35.7 GB | delete (v2 = 15.7 GB exists) |
| sozkz-corpus-tokenized-kk-llama50k-v3 | 31.0 GB | delete (in EXPERIMENT_LOG — confirm) |
| sozkz-corpus-tokenized-kk-multidomain-200k-v1 | 12.9 GB | delete |
| sozkz-corpus-tokenized-kk-llama50k-v5 | 6.0 GB | delete |
| sozkz-corpus-tokenized-kk-200k-v1 | 4.4 GB | delete |
| sozkz-corpus-tokenized-kk-llama50k-v4 | 2.2 GB | delete |
| KEEP: morphbpe256k (paper), morphbpe100k (whitepaper), t5-50m, morph-v1 | | |

Optional extra: `sozkz-asr-mels-kk-v1` (171 GB used) — derived features, raw audio exists in `sozkz-corpus-raw-kk-youtube-speech-v1` (priv), regenerable on kaznu (56 cores). Delete if ASR training cycle closed.

## Phase 4 — yadisk-kk-books600-courses (≈ 680 GB, USER DECISION)
- "курсы" 741.9 GB public video courses → copyright/ToS exposure + biggest storage item. Original source = Yandex Disk.
- Options: (a) delete "курсы", keep "Қазақша 600 кітап" → rename `kk-books600`; (b) make private (moves 680 GB into billed private storage — bad); (c) delete whole repo.
- kaznu has only 265 GB free → full local backup impossible there.

## Phase 5 — Hygiene
- Delete empty repos: sozkz-vocab-bpe-32k-kk-base-v1, sozkz-core-gpt2-60m-kk-base-v1, ekitil-vocab-bpe-64k-kkru-v1, sozkz-omniaudio-v2-scratch-kk-v1 (priv), omniff (model), sozkz-fineweb-edu-10bt-en-kk, sozkz-fineweb-edu-10bt-parallel-en-kk, offline-data-results. (NOT gpt2-50k — fill it, Phase 0. morphbpe-100k-kk-v1 0 B but liked — fill with tokenizer or delete.)
- Spaces: omniff / omniff-demo / omniff-runtime — 3 spaces for one project → consolidate to 1.
- Naming: GEC version sprawl (v1–v4 across 3 families) is fine for paper provenance; do NOT merge paper-referenced repos (links would break).

## Projected result
| Phase | Freed |
|---|---|
| 1 squash | ~230 GB |
| 2 ckpt prune | ~150 GB |
| 3 tokenized | ~250 GB |
| 4 yadisk | ~680 GB |
| 5 hygiene | ~0 GB (count) |
| **Total** | **~1.3 TB → account ~0.9 TB** |

## Execution notes
- kaznu: `ssh -p 15126 root@164.138.46.36`, 265 GB free, rclone/python3 present. Needs HF token + `pip install huggingface_hub[hf_transfer]`.
- Order: Phase 0 → 2 (prune before squash) → 1 → 3 → 4 → 5.
- Before each deletion: snapshot repo file listing to `~/slm/hf_cleanup_manifest/` for recovery reference.
