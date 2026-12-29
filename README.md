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
| `VariABleS_TrackF/src/shuffle_italian_train.py` | Seed-specific copy of the Italian data with the training documents reshuffled (extra seeds; `--seed` alone does not change a run) |
| `VariABleS_TrackF/src/eval_ce.py` | Per-sequence CE of a checkpoint on a token file (Italian test, English validation), with standard error and bits per byte |
| `VariABleS_TrackF/src/eval_italian_benchmarks.py` | Four-family Italian benchmark evaluator: MultiBLiMP-ita, ITA-Bench HellaSwag-ita, ITA-Bench PIQA-ita, and Evalita FAQ prompts 1/2/5/6; saves summary JSON and per-question JSONL |
| `VariABleS_TrackF/src/eval_english_benchmarks.py` | Task 33 wrapper for the course English HellaSwag, PIQA, ARC-Easy and ARC-Challenge evaluations; preserves course scoring and saves per-question JSONL |
| `VariABleS_TrackF/src/eval_tasks/` | Local ITA-Bench HellaSwag/PIQA task YAMLs and source attribution/licence; Evalita FAQ uses the course-pinned built-in tasks |
| `VariABleS_TrackF/src/continue_pretraining.py` | New training stage from the 50B weights: fresh optimizer/schedule, Italian + optional English replay, joint Italian/English evaluation |
| `VariABleS_TrackF/src/plot_runs.py` | Figures F1–F3 from the runs' `metrics.jsonl` (see "Figures" below) |
| `VariABleS_TrackF/src/plot_benchmarks.py` | Figure F4: benchmark bars with ±2 SE and chance lines (see "Figures" below) |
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
python VariABleS_TrackF/src/eval_italian_benchmarks.py --help
python VariABleS_TrackF/src/eval_english_benchmarks.py --help
```

After installing the course evaluation requirements and downloading the required checkpoint, run both evaluators
from the repository root. Use the same `--data-dir` as the course evaluator:

```bash
# Task 32: four-family Italian suite
python VariABleS_TrackF/src/eval_italian_benchmarks.py \
  --checkpoint <checkpoint.pt> \
  --data-dir <course-validation-dir> \
  --out VariABleS_TrackF/results/italian_benchmarks/m0.json

# Task 33: course's original English retention benchmarks, with per-question logs
python VariABleS_TrackF/src/eval_english_benchmarks.py \
  --checkpoint <checkpoint.pt> \
  --data-dir <course-validation-dir> \
  --out VariABleS_TrackF/results/english_benchmarks/m0.json
```

The Task 32 suite has four Italian benchmark families: MultiBLiMP-ita, ITA-Bench HellaSwag-ita, ITA-Bench PIQA-ita, and Evalita FAQ
prompts 1, 2, 5 and 6. The English retention evaluation is separate in Task 33. FAQ uses the course-pinned official prompts; the harness scores the full answer texts from fields A-D, not A/B/C/D label tokens. Report each prompt and their unweighted mean without treating repeated questions as independent samples.
See `VariABleS_TrackF/planning/benchmarks.md` for the precise task definitions, pins and scoring details. Task 33 keeps the course's
four original English tasks and scoring unchanged; it only enables per-question sample logging.

Add `--limit 8` only for a smoke test; never report limited results.

The course launcher `miniple-challenge_original/scripts/train.sh` uses `miniple-challenge_original/.venv/bin/python` unless `PYTHON` is set. If your venv is
elsewhere, run it as `PYTHON=/path/to/python bash scripts/train.sh`.

## Figures (F1–F4)

| Script | Makes |
|---|---|
| `VariABleS_TrackF/src/plot_runs.py` | F1 trade-off, F2 learning curves, F3 training loss by language (from each run's `metrics.jsonl`) |
| `VariABleS_TrackF/src/plot_benchmarks.py` | F4 benchmark bars with ±2 SE and chance lines (from the benchmark JSONs) |

CPU only. Every figure is saved as PNG and SVG with its data as CSV and a JSON manifest with input hashes.

```bash
pip install matplotlib
python -m unittest discover -s VariABleS_TrackF/tests -p "test_plot*"   # 13 tests

R=VariABleS_TrackF/results/runs
python VariABleS_TrackF/src/plot_runs.py \
  --run M1=$R/m1_s1337/metrics.jsonl --run M1=$R/m1_s1338/metrics.jsonl --run M1=$R/m1_s1339/metrics.jsonl \
  --run M2=$R/m2_s1337/metrics.jsonl --run M2=$R/m2_s1338/metrics.jsonl --run M2=$R/m2_s1339/metrics.jsonl \
  --out-dir VariABleS_TrackF/results/figures/final

B=VariABleS_TrackF/results
python VariABleS_TrackF/src/plot_benchmarks.py \
  --english M0=$B/english_benchmarks/m0.json \
  --english M1=$B/english_benchmarks/m1_s1337.json --english M1=$B/english_benchmarks/m1_s1338.json --english M1=$B/english_benchmarks/m1_s1339.json \
  --english M2=$B/english_benchmarks/m2_s1337.json --english M2=$B/english_benchmarks/m2_s1338.json --english M2=$B/english_benchmarks/m2_s1339.json \
  --italian M0=$B/italian_benchmarks/m0.json \
  --italian M1=$B/italian_benchmarks/m1_s1337.json --italian M1=$B/italian_benchmarks/m1_s1338.json --italian M1=$B/italian_benchmarks/m1_s1339.json \
  --italian M2=$B/italian_benchmarks/m2_s1337.json --italian M2=$B/italian_benchmarks/m2_s1338.json --italian M2=$B/italian_benchmarks/m2_s1339.json \
  --out-dir VariABleS_TrackF/results/figures/final
```

The 1B curves (`results/figures/1b/`) use the same `plot_runs.py` with the 500M and 1B runs of seed 1337 (ledger row 38).

## Course updates

```bash
git -C miniple-challenge_original fetch && git -C miniple-challenge_original checkout <new-commit>
git add course && git commit -m "course: update to <new-commit>"
```

To confirm the course code is unchanged: `git -C miniple-challenge_original status` prints nothing to commit.

## AI assistants

Read and follow `miniple-challenge_original/AGENTS.md` (its paths are relative to `miniple-challenge_original/`), then `VariABleS_TrackF/planning/fixed_context.md`.
Never edit anything in `miniple-challenge_original/`. Log every AI-assisted session in `VariABleS_TrackF/submission/AI_USE_LOG.md`.
