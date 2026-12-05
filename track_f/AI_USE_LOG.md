# AI use log

The course allows AI help provided it is acknowledged. This log records every session in which AI (Claude) helped with the project: what it did, and which files it produced or changed. Group members check and take responsibility for all submitted work.

- Tool: Claude (Anthropic): planning chat on claude.ai, then Claude Code (model Claude Opus 5.5) in VS Code. From 2026-12-05 Claude Code also runs the Ponytail plugin (DietrichGebert/ponytail v5.3.3, MIT), which steers it towards minimal code.
- Exact wording of the course's current AI guideline: _TODO: paste here when available._

| Date | Who | What the AI did | Files produced or changed | Checked by a human? |
|---|---|---|---|---|
| 2026-12-05 | (planning chat) | Explained concepts (tokens, cross-entropy, perplexity, forgetting, data splits); helped draft the Track F experiment design and analysis plan; wrote `TRACK_F_HANDOFF.md`. | `TRACK_F_HANDOFF.md` (kept outside the repo) | |
| 2026-12-05 | Claude Code | Cloned the course repo at commit `99aa2da`; ran `check_starter.py` and `verify_artifacts.py --checkpoints none` (both passed); read and summarised the repo rules; created the tracking files. | `track_f/AI_USE_LOG.md`, `track_f/EXPERIMENT_LEDGER.md`, `track_f/PROPOSAL.md` (copy of the template) | |
| 2026-12-05 | Claude Code | Set the git identity; created the private group repo `sarah13logue/miniple-track-f` with `gh`; course repo kept as `upstream` with pushing disabled; pushed the first commit. | git configuration only | |
| 2026-12-05 | Claude Code | Read `train.py`, `scripts/train.sh`, `model.py`, `muon.py`, `scripts/evaluate_loss.py`; wrote the continued-pretraining script (weights-only init, fresh optimizer and WSD schedule, Italian + optional English replay with exact token accounting, joint Italian/English evaluation with bits per byte, step-0 check, weights-only snapshots, cost logging) and its CPU tests (4 tests; full suite 48/48 pass). | `continue_pretraining.py`, `tests/test_continue_pretraining.py` (moved to `track_f/` on 2026-12-05) | |
| 2026-12-05 | Claude Code (Ponytail review) | Reviewed `continue_pretraining.py`; applied fixes 1–3: atomic output-folder creation (no two runs in one folder), timer starts at launch (honest GPU-hours/cost), evaluation time excluded from throughput. Fix 4 (per-step GPU sync) deferred until a pilot measures it. 48/48 tests pass. | `continue_pretraining.py`, `tests/test_continue_pretraining.py` (moved to `track_f/` on 2026-12-05) | |
| 2026-12-05 | Claude Code | Added logging that cannot be recovered after a run: training loss split into Italian and English-replay batches; extra evaluations at 1M/2M/5M/10M tokens; library versions (torch, numpy, flash_attn, liger_kernel) in the start event. Tests extended; 48/48 pass. | `continue_pretraining.py`, `tests/test_continue_pretraining.py` (moved to `track_f/` on 2026-12-05) | |
| 2026-12-05 | Claude Code | Reorganised: all group files moved into `track_f/` (course files untouched, verified with `git diff upstream/main`); added `track_f/README.md`. | `track_f/` | |
