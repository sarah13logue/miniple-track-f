# Track F: Italian continued pretraining (our work)

Everything our group creates lives in this folder. Everything outside it is the course repository
([spindro/miniple-challenge](https://github.com/spindro/miniple-challenge), commit `99aa2da`), left unchanged so
the course scripts keep working and instructor updates merge cleanly. To confirm nothing outside this folder was edited:

```bash
git fetch upstream && git diff --stat upstream/main -- . ':!track_f'   # prints nothing if untouched
```

**Start here:** `fixed_context.md` (permanent facts, rules, deadlines) and `dynamic_context.md` (current status, to-do).

| Path | What it is |
|---|---|
| `fixed_context.md` | Everything permanent: course rules, deadlines, experiment design, reference numbers |
| `TASKS.md` | Full task list with owner, status and evidence; claim a task before starting it |
| `dynamic_context.md` | Everything that changes: progress, decisions, open questions, next steps (update every session) |
| `continue_pretraining.py` | New training stage from the 50B weights: fresh optimizer/schedule, Italian + optional English replay, joint Italian/English evaluation |
| `tests/` | CPU tests for our code |
| `PROPOSAL.md` | Experiment proposal (course template) |
| `EXPERIMENT_LEDGER.md` | Every run and check, including failed pilots, with cost |
| `AI_USE_LOG.md` | Record of AI assistance |

Run commands from the repository root (the folder containing `train.py`):

```bash
python -m unittest discover -s track_f/tests     # our tests
python -m unittest discover -s tests             # course tests
python track_f/continue_pretraining.py --help
```
