# Track F: Italian continued pretraining

Our group's work for the MiniPLE challenge (Fundamentals of Data Science, Sapienza). The course repository
([spindro/miniple-challenge](https://github.com/spindro/miniple-challenge)) is included unchanged as a git submodule in
`course/`, pinned at commit `99aa2da`.

**Start here:** `track_f/planning/fixed_context.md` (permanent facts, rules, deadlines), then `track_f/planning/dynamic_context.md` (current status, to-do).

| Path | What it is |
|---|---|
| `track_f/` | Everything our group creates |
| `track_f/planning/fixed_context.md` | Everything permanent: course rules, deadlines, experiment design, reference numbers |
| `track_f/planning/dynamic_context.md` | Everything that changes: progress, decisions, open questions, next steps (update every session) |
| `track_f/planning/TASKS.md` | Full task list with owner, status and evidence; claim a task before starting it |
| `track_f/submission/PROPOSAL.md` | Experiment proposal (course template) |
| `track_f/submission/EXPERIMENT_LEDGER.md` | Every run and check, including failed pilots, with cost |
| `track_f/submission/AI_USE_LOG.md` | Record of AI assistance |
| `track_f/src/continue_pretraining.py` | New training stage from the 50B weights: fresh optimizer/schedule, Italian + optional English replay, joint Italian/English evaluation |
| `track_f/tests/` | CPU tests for our code |
| `course/` | The course repository, unchanged (submodule) |

## Setup

```bash
git clone --recurse-submodules https://github.com/sarah13logue/miniple-track-f.git
cd miniple-track-f
git -C course remote set-url --push origin DISABLED_no_push_to_course_repo   # never push to the course repo
```

Already cloned without `--recurse-submodules`? Run `git submodule update --init`.

## Running things

Our commands run from this top folder (outputs go in `track_f/data/` and `track_f/runs/`, never committed); course commands (`train.py`, `scripts/...`, `prepare_data.py`) run inside `course/`,
exactly as the course docs describe.

```bash
python -m unittest discover -s track_f/tests         # our tests
(cd course && python -m unittest discover -s tests)  # course tests
python track_f/src/continue_pretraining.py --help
```

The course launcher `course/scripts/train.sh` uses `course/.venv/bin/python` unless `PYTHON` is set. If your venv is
elsewhere, run it as `PYTHON=/path/to/python bash scripts/train.sh`.

## Course updates

```bash
git -C course fetch && git -C course checkout <new-commit>
git add course && git commit -m "course: update to <new-commit>"
```

To confirm the course code is unchanged: `git -C course status` prints nothing to commit.

## AI assistants

Read and follow `course/AGENTS.md` (its paths are relative to `course/`), then `track_f/planning/fixed_context.md`.
Never edit anything in `course/`. Log every AI-assisted session in `track_f/submission/AI_USE_LOG.md`.
