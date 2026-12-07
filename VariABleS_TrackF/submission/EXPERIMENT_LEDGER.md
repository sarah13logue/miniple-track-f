# Experiment ledger (Track F)

One row for every run or check that used GPU time or produced a result, including failed pilots. Never delete a row; add a new one if something is corrected. The rules for this file are in `AGENTS.md` ("Keep a concise experiment ledger") and `docs/DELIVERABLES.md` (raw evidence).

Status: **proposed** (planned), **running**, **completed** (finished, numbers not yet checked) or **verified** (numbers checked and reproducible).

## Environment

| Item | Value |
|---|---|
| Course repo commit | `99aa2da` (23 Nov 2026) |
| GPU / instance | Vast.ai instance 64304466, 1× RTX 3090 24 GB, host 153828 (UAE), 20 CPU, 32 GB RAM, 150 GB disk, on-demand, reliability 99.73% |
| Driver / CUDA | host Max CUDA 13.2; image `vastai/base-image_cuda-13.2.1-auto` (template NVIDIA CUDA) |
| Python / PyTorch / FlashAttention / Liger | |
| Price per hour (USD) | 0.228 GPU, plus storage while stopped |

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

- GPU-hours so far: ~0
- Cost so far: under 0.05 USD (row 0a), plus storage while the instance is stopped
