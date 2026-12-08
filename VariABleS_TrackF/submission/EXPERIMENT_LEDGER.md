# Experiment ledger (Track F)

One row for every run or check that used GPU time or produced a result, including failed pilots. Never delete a row; add a new one if something is corrected. The rules for this file are in `AGENTS.md` ("Keep a concise experiment ledger") and `docs/DELIVERABLES.md` (raw evidence).

Status: **proposed** (planned), **running**, **completed** (finished, numbers not yet checked) or **verified** (numbers checked and reproducible).

## Environment

| Item | Value |
|---|---|
| Course repo commit | `99aa2da` (23 Nov 2026) |
| GPU / instance | From 8 Dec: Vast.ai instance 64793363, 1× RTX 3090 24 GB, host 34031 / machine 152460 (Sweden), 6 CPU, 32 GB RAM, 150 GB disk, on-demand, reliability 99.5%. (5 Dec: instance 64304466, UAE, never used; its GPU was taken while stopped, destroyed 8 Dec.) |
| Driver / CUDA | driver 595.91.07, host CUDA 13.2; PyTorch built for CUDA 12.8; image `vastai/base-image` (template NVIDIA CUDA) |
| Python / PyTorch / FlashAttention / Liger | 3.12.3 / 2.8.0+cu128 / 2.8.3.post1 / 0.8.4 (`datasets` 5.0.1), from the course `scripts/install.sh`; full list `results/gpu_environment.txt` |
| Price per hour (USD) | 0.323 running (instance 64793363), about 0.07 storage while stopped; old instance 0.228 |

## Runs and checks

| # | Date | What was run | Exact command | Code commit | Seed | Tokens (Italian / English) | Data and checkpoint SHA256 | Wall-clock time | GPU-hours | Cost (USD) | Result | Status | Decision |
|---|---|---|---|---|---:|---:|---|---|---:|---:|---|---|---|
| 0a | 2026-12-05 | Rented instance 64304466, checked it was running, then stopped it (no work done) | — | — | — | — | — | minutes | ~0 | <0.05 | — | completed | Start again for a 2–4 h setup block |
| 0 | 2026-12-05 | Starter checks on the Mac (no GPU) | `python3 scripts/check_starter.py`; `python3 scripts/verify_artifacts.py --checkpoints none` | `99aa2da` | — | — | frozen validation and tokenizer hashes matched | seconds | 0 | 0 | Both PASS | verified | Continue setup |
| 1 | 2026-12-06 | CPU checks after the repo reorganisation (course repo as submodule `miniple-challenge_original/`) | from the root: `python -m unittest discover -s VariABleS_TrackF/tests`; inside the submodule: `python -m unittest discover -s tests`, `scripts/verify_artifacts.py --checkpoints none`, `scripts/check_starter.py` (with `/opt/anaconda3/bin/python`; the `.venv` path has spaces) | `203475c` (course `99aa2da`) | — | — | frozen validation and tokenizer hashes matched | seconds | 0 | 0 | 4/4 and 44/44 tests pass; both scripts PASS | verified | Layout final |
| 2 | 2026-12-06 | Rough Italian size estimate: 700 FineWeb-2 `ita_Latn` docs (7 blocks of 100 from the dataset-viewer API) tokenized with the frozen tokenizer, `<\|bos\|>` per doc | inline script (see `planning/data_research.md`) | `a6d446c` | — | — | FineWeb-2 revision `af9c133`; tokenizer = frozen course tokenizer | seconds | 0 | 0 | 0.364 tokens/byte, 2.38 tokens/word, median 705 tokens/doc | completed (estimate; clustered sample, not T3) | Size the slice at ~1.2B tokens (task 21) |
| 3 | 2026-12-07 | Download Italian slice on the Mac (no GPU): first 700 row groups of a seed-1337 permutation over all 238,995 `ita_Latn` train row groups | `python VariABleS_TrackF/src/download_italian.py --out-dir VariABleS_TrackF/data/fineweb2_ita_slice_v1` | `3a4beaa` | 1337 | — | FineWeb-2 `af9c133`; `slice.parquet` `15d7e6afe0b0…`; manifest copy in `results/italian_v1/slice_manifest.json` | ~10 min | 0 | 0 | 700,000 documents, 700 unique row groups from 79 of 85 files, SHA256 matches manifest | verified | Build |
| 4 | 2026-12-07 | Build `italian_v1` on the Mac: exact dedup, document split (test/dev ≥ 5M, rest train), tokenize with the frozen tokenizer, pack | `python VariABleS_TrackF/src/build_italian.py --slice-dir VariABleS_TrackF/data/fineweb2_ita_slice_v1 --out-dir VariABleS_TrackF/data/italian_v1` | `eb8da0c` | 1337 | 831,386,968 train / 5,002,252 dev / 5,000,106 test (Italian) | train `745588a3cc53…`, dev `6349fd931e60…`, test `298bff5a3772…`; full hashes in `results/italian_v1/metadata.json` | ~4 min | 0 | 0 | 0 empty, 0 exact duplicates; 691,591 / 4,259 / 4,150 documents; no shared ids or texts between splits; one `<\|bos\|>` per document; `load_italian_metadata` accepts it; 78–79% of dev/test docs come from a site also in train | verified | Train ≥ 800M met (831M); use for pilots/M1/M2 |
| 5 | 2026-12-07 | T3 tokenizer statistics: Italian dev vs frozen English validation | `python VariABleS_TrackF/src/tokenizer_stats.py --out VariABleS_TrackF/results/tokenizer_stats.json` | `051efee` | — | — | Italian dev `6349fd931e60…`; English `val_l2.bin` (frozen) | 17 s | 0 | 0 | tokens/byte 0.363 vs 0.214; tokens/word 2.32 vs 1.32; word split rate 64.0% vs 9.8% | verified | Into report table T3 |

## Running totals
| 6 | 2026-12-08 | GPU setup (tasks 11–14): copy repo to the box with rsync, course installer, both test suites, download + verify the 50B checkpoint | `bash scripts/install.sh`; `python -m unittest discover -s tests` (course) and `-s VariABleS_TrackF/tests` (ours); `scripts/download_checkpoints.py --checkpoint 50b`; `scripts/verify_artifacts.py --checkpoints 50b` | `d922071` (course `99aa2da`) | — | — | 50B `957249a427b3…` (matches course manifest) | ~10 min | ~0.17 | ~0.06 | 44/44 and 15/15 tests pass on GPU; checkpoint and validation PASS | verified | Reproduce M0 |
| 7 | 2026-12-08 | **Reproduce M0 English CE** (task 15) | in `miniple-challenge_original/`: `python scripts/evaluate_loss.py --checkpoint baselines/50b/final_l3_mix.pt --batch-size 20 --out ../VariABleS_TrackF/results/m0/english_ce_evaluate_loss.json` | `d922071` (course `99aa2da`) | — | 262,144 English (evaluation) | checkpoint `957249a427b3…`; validation `cd9b0e5cbf20…`; tokenizer `78025606dd6a…` | 9 s | <0.01 | <0.01 | **CE 2.799646** (ppl 16.4388) vs supplied 2.799718: difference 0.00007, within the course's 0.001 BF16 tolerance (`docs/VERIFICATION.md`); BF16, flash + liger | verified | Setup works; next smoke run (task 39) |

- GPU-hours so far: ~0.2 (8 Dec session still running)
- Cost so far: about 0.15 USD (rows 0a, 6, 7) plus storage; 8 Dec session still running
