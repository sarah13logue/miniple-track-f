# Dynamic context: Track F (where we are now)

Update this file at the end of every work session: move finished items to "Done", record decisions with their date,
and keep "Next" short and in order. Permanent facts belong in `fixed_context.md`; run details belong in `EXPERIMENT_LEDGER.md`.

**Last updated:** 5 Dec 2026

## Status at a glance

- Phase: **setup**. The code for the training stage is written and tested on CPU. No GPU work and no Italian data yet.
- M0 English CE **not yet reproduced** on our GPU (this is the next GPU milestone).
- GPU spend so far: under $0.05.

## Done

- 5 Dec:
  - Cloned the course repo at commit `99aa2da`; `check_starter.py` and `verify_artifacts.py --checkpoints none` pass.
  - Created the private group repo (`origin`), with the course repo as `upstream` (push disabled).
  - Created the tracking files: AI log, ledger, proposal draft, README.
  - Created a Vast.ai account and SSH key.
  - Rented a 3090 instance and stopped it immediately (details in the ledger).
  - Wrote `track_f/continue_pretraining.py` and its CPU tests (48/48 tests pass, course + ours). Then:
    - reviewed it and fixed three issues: atomic output folder, timer from launch, evaluation time excluded from throughput;
    - added per-language training loss, early evaluations (1M/2M/5M/10M tokens) and library-version logging.
  - Moved all group work into `track_f/`.
  - 6 Dec: swapped the layout: our work at the repo root (`planning/`, `submission/`, `src/`, `tests/`), course repo as the submodule `course/` (pinned `99aa2da`, unchanged). All tests and course checks pass. Then moved our four folders into `VariABleS_TrackF/` so the top level has only `README.md`, `VariABleS_TrackF/` and `course/`. Folder renamed from `track_f/` to `VariABleS_TrackF/` the same day, and `course/` renamed to `miniple-challenge_original/`.

## Current resources

- **Vast.ai instance 64304466:** 1× RTX 3090, 150 GB disk, $0.228/h, image `vastai/base-image_cuda-13.2.1-auto` (host Max CUDA 13.2).
  - **Stopped**: storage is still billed, and the GPU may be taken by someone else when restarted.
  - The SSH port may change on restart; copy the SSH command fresh each time.
  - Nothing is installed on it yet.
- Local Mac: `.venv` at the repo root (CPU PyTorch) for running tests; not used for training. `miniple-challenge_original/scripts/check_starter.py` fails with this venv (exit 126) because the folder path contains spaces; run it with a Python whose path has none, e.g. `/opt/anaconda3/bin/python`.

## Code state

`VariABleS_TrackF/src/continue_pretraining.py` does the following:

- loads the weights only, then builds a fresh Muon+AdamW optimizer with a WSD schedule (warmup, stable, linear decay to 0);
- trains on Italian `train.bin`, optionally interleaved with English replay (`--english-share`, `--english-replay FILE[:OFFSET]`), with exact Italian/English token accounting and no data reuse;
- evaluates Italian dev CE and English frozen CE (plus perplexity and bits per byte) at step 0, at 1M/2M/5M/10M tokens, every 20M tokens and at the end;
- saves weights-only snapshots every 100M tokens and a full `final.pt`;
- logs cost and GPU-hours.

It expects the Italian data folder to hold `train.bin`, `dev.bin`, `test.bin` (uint16) and a `metadata.json` with `format: track_f_italian_v1`, `vocab_size`, `tokenizer_sha256` and `files` (token counts). That builder does not exist yet.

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

## Open decisions (settle in the proposal or the pilots)

- Italian slice and filters (task 21): research done, recommendations in `data_research.md` (random row groups across all files, ~1.2B tokens before dedup, no rehydration, no extra filter).
- Exact token budget for M1/M2 (300–500M) and the English replay share for M2 (e.g. 20%).
- Peak learning rate (full 8e-4/6e-4 vs lower), warmup and decay lengths.
- Which Italian benchmarks are actually runnable (ITA-Bench, Evalita-LLM).
- Sampled softmax on or off (off now; check speed in the first pilot).

## Next (in order)

The full, detailed list with owners and status is `TASKS.md`; this is the short version.

1. ~~Italian dataset research~~ done 6 Dec: `data_research.md` (FineWeb-2 `ita_Latn` pinned at `af9c133`, ODC-By 1.0, rows not shuffled, ~0.36 tokens/byte estimate).
2. Decide the slice with the group (task 21, recommendations in `data_research.md`).
3. Build the Italian data pipeline in `VariABleS_TrackF/src/`: download, deduplicate, split by document, tokenize, pack into `track_f_italian_v1`. Then compute tokenizer statistics (T3).
4. Write `VariABleS_TrackF/src/prompts.json` (fixed prompts for T4) and commit it before any run.
5. Start the GPU and set it up: install, download the 50B checkpoint, **reproduce M0 English CE ≈ 2.7997**, download the 3B English corpus.
6. Fill in `PROPOSAL.md` with the group.
7. Run the pilots (learning rate, speed, memory), then M1, then M2.
8. Evaluate (test set once), make the figures and tables, write the report, slides and demo.

## Open questions

- Presentation date: not yet known.
- Exact wording of the course's new AI guideline: to paste into `AI_USE_LOG.md`.
- Teammates: invited to the GitHub repo? (Settings → Collaborators.)
