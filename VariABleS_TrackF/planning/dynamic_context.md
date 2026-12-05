# Dynamic context: Track F (where we are now)

Update this file at the end of every work session: move finished items to "Done", record decisions with their date,
and keep "Next" short and in order. Permanent facts belong in `fixed_context.md`; run details belong in `EXPERIMENT_LEDGER.md`.

**Last updated:** 6 Dec 2026, end of session (Sarah + AI)

## Pick up here

1. Get the latest code: `git pull && git submodule update --init` (first time: clone with `--recurse-submodules`, see the top-level README).
2. Read `fixed_context.md` (rules), then this file, then `data_research.md` (the Italian data findings).
3. Check the tests still pass: `python -m unittest discover -s VariABleS_TrackF/tests` from the repo root.
4. **The next task is 21: decide the Italian slice with the group.** Recommendations are at the end of `data_research.md`.
   Once agreed, write the decision in "Decisions made" below and start task 22 (download script).
   Tasks 3, 5, 6, 8 (invites, AI guideline, presentation date, cost ceiling) need no code and can be done in parallel.

## Status at a glance

- Phase: **setup and data preparation**. The training-stage code is written and tested on CPU; the Italian source is researched
  but not downloaded. No GPU work yet.
- M0 English CE **not yet reproduced** on our GPU (this is the next GPU milestone).
- GPU spend so far: under $0.05 (plus storage while the instance is stopped).
- Nothing is in progress: no task is `doing`, no job is running.

## Done

- 5 Dec:
  - Cloned the course repo at commit `99aa2da`; `check_starter.py` and `verify_artifacts.py --checkpoints none` pass.
  - Created the private group repo (`origin`), with the course repo as `upstream` (push disabled; replaced on 6 Dec by the submodule).
  - Created the tracking files: AI log, ledger, proposal draft, README.
  - Created a Vast.ai account and SSH key.
  - Rented a 3090 instance and stopped it immediately (details in the ledger).
  - Wrote `track_f/continue_pretraining.py` and its CPU tests (48/48 tests pass, course + ours). Then:
    - reviewed it and fixed three issues: atomic output folder, timer from launch, evaluation time excluded from throughput;
    - added per-language training loss, early evaluations (1M/2M/5M/10M tokens) and library-version logging.
  - Moved all group work into `track_f/`.
  - Wrote `fixed_context.md`, `dynamic_context.md` and `TASKS.md`.
- 6 Dec:
  - **Repo reorganised.** The top level now holds only `README.md`, `VariABleS_TrackF/` (our work) and `miniple-challenge_original/`
    (the course repo as a git submodule, pinned at `99aa2da`, unchanged). Old names: `track_f/`, then `course/`. All tests and course checks pass (ledger row 1).
  - **Task 20 done: Italian data research** → `data_research.md`. Key facts:
    - FineWeb-2 `ita_Latn`, pinned revision `af9c13333eb981300149d5ca60a8e9d659b276b9`, licence ODC-By 1.0 (cite arXiv:2506.20920).
    - 85 train files (357 GB, 239M documents) plus a 41k-document test file; already near-duplicate-filtered (MinHash) by FineWeb-2.
    - **Rows are not shuffled** (blocks of rows from one crawl dump), so "first N rows" gives a biased sample.
    - Rough estimate (ledger row 2): 0.364 tokens/byte, median 705 tokens/document, ~3.6B tokens per train file.
  - Clarified **slice vs split**: sampling row groups chooses whole documents; the split assigns whole documents to train/dev/test
    after dedup; the course did the same for English (section in `data_research.md`).

## Current resources

- **Vast.ai instance 64304466:** 1× RTX 3090, 150 GB disk, $0.228/h, image `vastai/base-image_cuda-13.2.1-auto` (host Max CUDA 13.2).
  - **Stopped**: storage is still billed, and the GPU may be taken by someone else when restarted.
  - The SSH port may change on restart; copy the SSH command fresh each time.
  - Nothing is installed on it yet.
- Local Mac (Sarah): `.venv` at the repo root (CPU PyTorch) for running tests; not used for training.
  - It has no `pyarrow` yet; needed for task 22. `pip install -r miniple-challenge_original/requirements.txt` adds it (no new dependency).
  - `miniple-challenge_original/scripts/check_starter.py` fails with this venv (exit 126) because the folder path contains spaces; run it with a Python whose path has none, e.g. `/opt/anaconda3/bin/python`.

## Code state

`VariABleS_TrackF/src/continue_pretraining.py` does the following:

- loads the weights only, then builds a fresh Muon+AdamW optimizer with a WSD schedule (warmup, stable, linear decay to 0);
- trains on Italian `train.bin`, optionally interleaved with English replay (`--english-share`, `--english-replay FILE[:OFFSET]`), with exact Italian/English token accounting and no data reuse;
- evaluates Italian dev CE and English frozen CE (plus perplexity and bits per byte) at step 0, at 1M/2M/5M/10M tokens, every 20M tokens and at the end;
- saves weights-only snapshots every 100M tokens and a full `final.pt`;
- logs cost and GPU-hours.

It expects the Italian data folder to hold `train.bin`, `dev.bin`, `test.bin` (uint16) and a `metadata.json` with `format: track_f_italian_v1`, `vocab_size`, `tokenizer_sha256` and `files` (token counts). That builder does not exist yet (tasks 22–25).

Known limits:

- An interrupted run restarts from zero; there is no resume.
- Sampled softmax is off.
- One extra GPU sync per update; measure it in the first pilot before changing anything.

## Decisions made

| Date | Decision | Why |
|---|---|---|
| 5 Dec | Continued pretraining (not from scratch) | recommended by the course; studies Italian gain vs forgetting |
| 5 Dec | Separate script `continue_pretraining.py` reusing `train.py`'s pieces; `train.py` untouched | the course forbids `--resume` for a new stage; keeps reference scoring intact |
| 5 Dec | English replay from the course's 3B corpus (default: cooldown files `decay_l2`/`decay_l3_qa`/`decay_l3_style` at 50/25/25; fallback: L2 only) | same source as the 50B training, so no second variable; final choice goes in the proposal |
| 5 Dec | Pilots are short runs (~40–50M tokens each, own short schedule) to choose the learning rate | cheap (~$0.05 each) |
| 5 Dec | All group files live in `track_f/` (superseded 6 Dec) | course files stay mergeable with upstream |
| 6 Dec | Top level = `README.md` + `VariABleS_TrackF/` (our work) + `miniple-challenge_original/` (course repo as submodule) | clean top level; course stays unchanged and updates are a submodule bump |
| 6 Dec | Italian source: FineWeb-2 `ita_Latn` at revision `af9c133` | pinned, permissive licence, already filtered and deduplicated per language |

## Open decisions (settle in the proposal or the pilots)

- **Italian slice and filters (task 21, next).** Recommended in `data_research.md`: random row groups (fixed seed) across all 85 files,
  ~1.2B tokens before dedup, dev and test ~5–10M tokens each, no rehydration, no extra quality filter, our own exact dedup anyway.
  Also decide: our own dev/test split (recommended) or FineWeb-2's test file (needs an overlap check first).
- Exact token budget for M1/M2 (300–500M) and the English replay share for M2 (e.g. 20%).
- Peak learning rate (full 8e-4/6e-4 vs lower), warmup and decay lengths.
- Which Italian benchmarks are actually runnable (ITA-Bench, Evalita-LLM).
- Sampled softmax on or off (off now; check speed in the first pilot).

## Next (in order)

The full, detailed list with owners and status is `TASKS.md`; this is the short version.

1. Decide the Italian slice with the group (task 21).
2. Build the Italian data pipeline in `VariABleS_TrackF/src/` (tasks 22–27): download (pinned revision, random row groups, manifest with hashes),
   exact dedup, split by document, tokenize, pack into `track_f_italian_v1`, leakage checks, CPU tests. Then tokenizer statistics (T3, task 29).
3. Write `VariABleS_TrackF/src/prompts.json` (fixed prompts for T4) and commit it before any run.
4. Start the GPU and set it up: install, download the 50B checkpoint, **reproduce M0 English CE ≈ 2.7997**, download the 3B English corpus.
5. Fill in `PROPOSAL.md` with the group.
6. Run the pilots (learning rate, speed, memory), then M1, then M2.
7. Evaluate (test set once), make the figures and tables, write the report, slides and demo.

## Open questions

- Presentation date: not yet known (task 6).
- Exact wording of the course's new AI guideline: to paste into `AI_USE_LOG.md` (task 5).
- Teammates: invited to the GitHub repo? (task 3, Settings → Collaborators.)
- Group cost ceiling and how to split it (task 8).
- What the FineWeb-2 file prefixes `000`–`004` mean (not documented; only matters if we sample by prefix).
