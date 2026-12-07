# CLAUDE.md — MiniPLE Track F (Italian continued pretraining)

Group project for Fundamentals of Data Science (Sapienza), group VariABleS, 4 members. Repo: `sarah13logue/miniple-track-f` (private).

## Start of every session
1. Read `VariABleS_TrackF/planning/fixed_context.md` (permanent rules, deadlines, design, reference numbers).
2. Read `VariABleS_TrackF/planning/dynamic_context.md` (status, decisions, next steps).
3. Check `VariABleS_TrackF/planning/TASKS.md` and claim a task before starting it.
4. Course rules: `miniple-challenge_original/AGENTS.md` (paths there are relative to that folder).

## End of every session
- Add a row to `VariABleS_TrackF/submission/AI_USE_LOG.md` (the course requires it).
- Update `dynamic_context.md` and `TASKS.md`. Every run or check goes into `EXPERIMENT_LEDGER.md`, failed ones included.

## Hard rules (details in fixed_context.md)
- Never modify `miniple-challenge_original/` (pinned submodule at `99aa2da`, push disabled).
- Italian data: deduplicate, then split by **whole documents**. Never train on dev or test. Use the test set once.
- Never use `--resume` on the reference checkpoint: load the weights only, then use a fresh optimizer and schedule.
- Never invent scores, timings or runs.
- Never put tokens or keys in code. Never rent, stop or pay for GPUs: explain the step and a group member does it.
- If time runs short, cut M2, never the M0 vs M1 comparison.

## Commands (from this folder)
- Our tests: `python -m unittest discover -s VariABleS_TrackF/tests`
- Course tests: `(cd miniple-challenge_original && python -m unittest discover -s tests)`
- Data and runs go to `VariABleS_TrackF/data/` and `VariABleS_TrackF/runs/<name>/`, never committed.
