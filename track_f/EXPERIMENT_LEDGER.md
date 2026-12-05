# Experiment ledger (Track F)

One row for every run or check that used GPU time or produced a result, including failed pilots. Never delete a row; add a new one if something is corrected. The rules for this file are in `AGENTS.md` ("Keep a concise experiment ledger") and `docs/DELIVERABLES.md` (raw evidence).

Status: **proposed** (planned), **running**, **completed** (finished, numbers not yet checked) or **verified** (numbers checked and reproducible).

## Environment

| Item | Value |
|---|---|
| Course repo commit | `99aa2da` (23 Nov 2026) |
| GPU / instance | _not rented yet_ |
| Driver / CUDA | |
| Python / PyTorch / FlashAttention / Liger | |
| Price per hour (USD) | |

## Runs and checks

| # | Date | What was run | Exact command | Code commit | Seed | Tokens (Italian / English) | Data and checkpoint SHA256 | Wall-clock time | GPU-hours | Cost (USD) | Result | Status | Decision |
|---|---|---|---|---|---:|---:|---|---|---:|---:|---|---|---|
| 0 | 2026-12-05 | Starter checks on the Mac (no GPU) | `python3 scripts/check_starter.py`; `python3 scripts/verify_artifacts.py --checkpoints none` | `99aa2da` | — | — | frozen validation and tokenizer hashes matched | seconds | 0 | 0 | Both PASS | verified | Continue setup |

## Running totals

- GPU-hours so far: 0
- Cost so far: 0 USD
