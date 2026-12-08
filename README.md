# Track F: Italian continued pretraining

Our group's work for the MiniPLE challenge (Fundamentals of Data Science, Sapienza). The course repository
([spindro/miniple-challenge](https://github.com/spindro/miniple-challenge)) is included unchanged as a git submodule in
`miniple-challenge_original/`, pinned at commit `99aa2da`.

**Start here:** `VariABleS_TrackF/planning/fixed_context.md` (permanent facts, rules, deadlines), then `VariABleS_TrackF/planning/dynamic_context.md` (current status, to-do).

| Path | What it is |
|---|---|
| `VariABleS_TrackF/` | Everything our group creates |
| `VariABleS_TrackF/planning/fixed_context.md` | Everything permanent: course rules, deadlines, experiment design, reference numbers |
| `VariABleS_TrackF/planning/dynamic_context.md` | Everything that changes: progress, decisions, open questions, next steps (update every session) |
| `VariABleS_TrackF/planning/data_research.md` | Italian data source research (FineWeb-2 `ita_Latn`): revision, licence, layout, size, slicing advice |
| `VariABleS_TrackF/planning/benchmarks.md` | Italian benchmark research and proposed set (task 31) |
| `VariABleS_TrackF/planning/TASKS.md` | Full task list with owner, status and evidence; claim a task before starting it |
| `VariABleS_TrackF/submission/REPORT.md` | Report draft (course template) with `[TODO #NN]` placeholders; claim sections on their `Owners:` line |
| `VariABleS_TrackF/submission/SLIDES.md` | Slide outline with placeholders; claim slides on their `Owners:` line |
| `VariABleS_TrackF/submission/PROPOSAL.md` | Experiment proposal (course template) |
| `VariABleS_TrackF/submission/EXPERIMENT_LEDGER.md` | Every run and check, including failed pilots, with cost |
| `VariABleS_TrackF/submission/AI_USE_LOG.md` | Record of AI assistance |
| `VariABleS_TrackF/src/download_italian.py` | Downloads the decided FineWeb-2 Italian slice (pinned revision, seeded row groups) with a provenance manifest |
| `VariABleS_TrackF/src/build_italian.py` | Dedups, splits by document, tokenizes and packs the slice into `train/dev/test.bin` + `metadata.json` (format `track_f_italian_v1`) with leakage checks |
| `VariABleS_TrackF/src/tokenizer_stats.py` | Table T3: tokenizer statistics, Italian dev vs frozen English validation (writes `VariABleS_TrackF/results/tokenizer_stats.json`) |
| `VariABleS_TrackF/src/eval_ce.py` | Per-sequence CE of a checkpoint on a token file (Italian test, English validation), with standard error and bits per byte |
| `VariABleS_TrackF/src/eval_italian.py` | Italian benchmarks (task 32): the suite in `src/italian_suite.py`, scored with the course's `MiniPLEHarness`, pinned dataset revisions (`src/italian_benchmarks.lock.json`), per-question results |
| `VariABleS_TrackF/src/eval_tasks/` | ITA-Bench task files (vendored unchanged, Apache-2.0) and thin wrappers for the pinned harness |
| `VariABleS_TrackF/src/continue_pretraining.py` | New training stage from the 50B weights: fresh optimizer/schedule, Italian + optional English replay, joint Italian/English evaluation |
| `VariABleS_TrackF/tests/` | CPU tests for our code |
| `miniple-challenge_original/` | The course repository, unchanged (submodule) |

## Setup

```bash
git clone --recurse-submodules https://github.com/sarah13logue/miniple-track-f.git
cd miniple-track-f
git -C miniple-challenge_original remote set-url --push origin DISABLED_no_push_to_course_repo   # never push to the course repo
```

Already cloned without `--recurse-submodules`? Run `git submodule update --init`.

## Running things

Our commands run from this top folder (outputs go in `VariABleS_TrackF/data/` and `VariABleS_TrackF/runs/`, never committed); course commands (`train.py`, `scripts/...`, `prepare_data.py`) run inside `miniple-challenge_original/`,
exactly as the course docs describe.

```bash
python -m unittest discover -s VariABleS_TrackF/tests         # our tests
(cd miniple-challenge_original && python -m unittest discover -s tests)  # course tests
python VariABleS_TrackF/src/continue_pretraining.py --help
```

The course launcher `miniple-challenge_original/scripts/train.sh` uses `miniple-challenge_original/.venv/bin/python` unless `PYTHON` is set. If your venv is
elsewhere, run it as `PYTHON=/path/to/python bash scripts/train.sh`.

## Course updates

```bash
git -C miniple-challenge_original fetch && git -C miniple-challenge_original checkout <new-commit>
git add course && git commit -m "course: update to <new-commit>"
```

To confirm the course code is unchanged: `git -C miniple-challenge_original status` prints nothing to commit.

## AI assistants

Read and follow `miniple-challenge_original/AGENTS.md` (its paths are relative to `miniple-challenge_original/`), then `VariABleS_TrackF/planning/fixed_context.md`.
Never edit anything in `miniple-challenge_original/`. Log every AI-assisted session in `VariABleS_TrackF/submission/AI_USE_LOG.md`.
