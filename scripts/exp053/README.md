# exp053 — Kazakh raw-corpus collection (HF-first, runs on kaznu)

Collect raw Kazakh text up to ~45B clean tokens (raw target ~60B; floor 32B) from
HuggingFace, sharded to disk on **kaznu** (`qazyna-126`, 749 GB free, HF egress OK).

- **Source of truth:** [`docs/doctrine/national-foundation-1b.md`](../../docs/doctrine/national-foundation-1b.md)
- **Experiment doc:** [`docs/experiments/2026-06-06_exp053_corpus_kk_45b.md`](../../docs/experiments/2026-06-06_exp053_corpus_kk_45b.md)
- **Config:** [`configs/experiments/exp053_corpus_kk_45b.yaml`](../../configs/experiments/exp053_corpus_kk_45b.yaml)
- **Output:** `TilQazyna/Til-corpus-raw-kk-multi-v1` (after pack/upload)

## Files
| File | Purpose |
|------|---------|
| `sources_kk.yaml` | HF dataset manifest (web/news/legal/books/wiki/dialog/synthetic) |
| `collect_kk.py` | streaming collector → `{out}/{block}/{name}.jsonl.gz` + `_state/*.json` |
| `setup_kaznu.sh` | venv + deps on kaznu |

## kaznu access
```
ssh -o StrictHostKeyChecking=no -p 15126 root@164.138.46.36   # NAT → 192.168.103.126
```

## Run
```bash
# on Mac: push code
scp -P 15126 -r scripts/exp053 root@164.138.46.36:/root/til/exp053
# (gated sources) push token without printing it
hf auth token > /tmp/hftok && scp -P 15126 /tmp/hftok root@164.138.46.36:/root/til/.hf_token && rm /tmp/hftok

# on kaznu
bash /root/til/exp053/setup_kaznu.sh
export HF_TOKEN=$(cat /root/til/.hf_token)
# smoke (tiny, non-gated):
/root/til/venv/bin/python /root/til/exp053/collect_kk.py --only kk_literature,wiki_kk --max-docs 500
# full run under screen (survives disconnect):
screen -S exp053 -dm bash -c 'export HF_TOKEN=$(cat /root/til/.hf_token); \
  /root/til/venv/bin/python /root/til/exp053/collect_kk.py --out /root/til/exp053_kk_raw \
  > /root/til/exp053_kk_raw/collect.log 2>&1'
# monitor
ssh -p 15126 root@164.138.46.36 'tail -n 40 /root/til/exp053_kk_raw/collect.log; \
  ls /root/til/exp053_kk_raw/_state'
```

## Notes
- Web sources (HPLT2.0 `kaz_Cyrl`, GlotCC `kaz-Cyrl`, CulturaX kk, mC4 kk, OSCAR kk) are
  **CommonCrawl-derived → overlap heavily**. Net unique ≪ sum; real dedup is exp055.
- Gated (CulturaX, OSCAR) need `HF_TOKEN` + accepted terms on the Hub as `stukenov`.
- Eval sets (KazakhMMLU, LLM_Eval, *-mc) are excluded here → used in exp059 + decontaminated in exp055.
- `_state/<name>.json` makes the run resumable: a finished source is skipped on re-run.
