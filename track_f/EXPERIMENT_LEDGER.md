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

## Running totals

- GPU-hours so far: 0
- Cost so far: 0 USD
