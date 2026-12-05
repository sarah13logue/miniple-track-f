# Track F task list

Everything needed to finish the project, in order. Rules and background are in `fixed_context.md`; the current status is in `dynamic_context.md`.

## How to use this list

1. **Before starting a task:** `git pull`, put your name in **Owner** and set **Status** to `doing`. Commit and push right away (`git commit -am "TASKS: G1 doing"`), so nobody else picks the same task.
2. **When it is finished:** set **Status** to `done` and fill in **Done (who, date)**. In **Evidence**, write where the proof is: a commit hash, a ledger row (`L3`), or a file.
3. **If you are stuck,** set `blocked` and write why in Evidence.
4. Commit the task-list update together with the work itself, then update `dynamic_context.md` at the end of the session.
5. **To see what is open:** `grep -E "\| (todo|doing|blocked) \|" track_f/TASKS.md`.

Statuses: `todo`, `doing`, `blocked`, `done`.

- **Who:** write first names. "+ AI" marks AI-assisted work, which also needs a row in `AI_USE_LOG.md`.
- **Due:** target dates from the plan. If time runs short, cut M2 (R5), never M0 vs M1.
- **Depends on:** what must be `done` first.

---

## S. Group setup and admin (target: 8 Dec)

| ID | Task | Depends on | Owner | Status | Done (who, date) | Evidence |
|---|---|---|---|---|---|---|
| S1 | Clone course repo at `99aa2da`; `check_starter.py` and `verify_artifacts.py --checkpoints none` pass | — | Sarah | done | Sarah + AI, 5 Dec | ledger row 0 |
| S2 | Private group repo with course repo as `upstream` (push disabled) | S1 | Sarah | done | Sarah + AI, 5 Dec | github.com/sarah13logue/miniple-track-f |
| S3 | Invite the 3 teammates (repo → Settings → Collaborators); each accepts | S2 | Sarah | todo | | |
| S4 | Tracking files: AI log, ledger, proposal draft, README, fixed/dynamic context, this list | S2 | Sarah | done | Sarah + AI, 5 Dec | `track_f/` |
| S5 | Get the exact wording of the course's current AI guideline; paste it into `AI_USE_LOG.md` | — | | todo | | |
| S6 | Find the presentation date; add it to `dynamic_context.md` | — | | todo | | |
| S7 | Vast.ai account, credit, SSH key added | — | Sarah | done | Sarah, 5 Dec | |
| S8 | Agree a group cost ceiling (e.g. $40) and how to split it; record it in `dynamic_context.md` | — | all | todo | | |
| S9 | Each teammate: clone the repo, read `fixed_context.md` and `dynamic_context.md`, run `python -m unittest discover -s track_f/tests` | S3 | all | todo | | |
| S10 | Decide who has GPU access (Vast account owner, shared SSH keys) and how results are backed up off the instance | S7 | all | todo | | |

## G. GPU setup and reproducing M0 (target: 8 Dec) (costs money: start the instance only for a work block)

| ID | Task | Depends on | Owner | Status | Done (who, date) | Evidence |
|---|---|---|---|---|---|---|
| G1 | Start the instance; connect with VS Code Remote-SSH; learn tmux (`tmux new -s work`, detach with Ctrl-b then d, `tmux attach -t work`) | S7 | | todo | | |
| G2 | First commands: `touch ~/.no_auto_tmux`, install git/tmux/python3-venv; `nvidia-smi`; check Python 3.12 (install with `uv` if missing) | G1 | | todo | | |
| G3 | Clone the **group** repo on the instance (`gh auth login`); `bash scripts/install.sh`; `pip freeze > environment.txt`; run course and `track_f` tests; record versions in the ledger | G2 | | todo | | |
| G4 | Download and verify the 50B checkpoint (`download_checkpoints.py --checkpoint 50b`, `verify_artifacts.py --checkpoints 50b`) | G3 | | todo | | |
| G5 | **Reproduce M0 English CE ≈ 2.799718** with `scripts/evaluate_loss.py` (batch 20); record the result, hash and time in the ledger. Setup is not done until this matches | G4 | | todo | | |
| G6 | Download and verify the 3B English corpus (needed for replay): `download_data.py`, `--validate-data-only`, `sha256sum --check` | G3 | | todo | | |
| G7 | Sanity generations from M0 (one English prompt, one Italian prompt) to see the "before" behaviour | G4 | | todo | | |
| G8 | `pip install -r requirements-eval.txt`; functional check of `scripts/evaluate.py --limit 2` on M0 (never report `--limit` scores) | G4 | | todo | | |
| G9 | Backup routine: push code; copy `runs/` results to a Mac or cloud with `rsync`/`scp`; test it once | G3 | | todo | | |

## D. Italian data and tokenizer statistics (target: 9 Dec)

| ID | Task | Depends on | Owner | Status | Done (who, date) | Evidence |
|---|---|---|---|---|---|---|
| D1 | Research FineWeb-2 `ita_Latn`: size, licence (ODC-By 1.0), file layout, revision hash to pin, fields available (URL, language score) | — | | todo | | |
| D2 | Decide the slice and filters: source files, document count, a token target with headroom (train ≥ largest budget + pilots; dev and test ≥ 262,145 tokens each, larger is better for test); any quality filter | D1 | | todo | | |
| D3 | Download script in `track_f/` (pinned revision, bounded slice, provenance manifest with file names and hashes) | D2 | | todo | | |
| D4 | Exact deduplication (hash of normalised text) **before** splitting; record documents removed | D3 | | todo | | |
| D5 | Split by whole document into train/dev/test with a fixed seed; shuffle train document order; record document and token counts | D4 | | todo | | |
| D6 | Tokenize with the frozen tokenizer, `<\|bos\|>` before each document (as `prepare_data.py` does); pack as uint16 `train.bin`/`dev.bin`/`test.bin` in a new `data/` folder; write `metadata.json` (`track_f_italian_v1`) and SHA256s | D5 | | todo | | |
| D7 | Leakage checks: no document in two splits; no exact duplicates across splits; optional near-duplicate check (e.g. MinHash) | D6 | | todo | | |
| D8 | CPU tests for the data pipeline (dedup, split disjointness, packing format readable by `continue_pretraining.py`) | D6 | | todo | | |
| D9 | Choose the English replay slice (files, offsets, 50/25/25 cooldown mix or L2 only) and record it; check the slice has no duplicates with the frozen English validation | G6 | | todo | | |
| D10 | Tokenizer statistics (**T3**, required): tokens per character and per byte, characters per token, document length in tokens (median, mean), number of documents, word split rate; Italian vs English; script committed | D6 | | todo | | |
| D11 | (Optional, **F5**) plot of the tokens-per-word distribution, Italian vs English | D10 | | todo | | |

## E. Evaluation tools and M0 baselines (target: 10 Dec)

| ID | Task | Depends on | Owner | Status | Done (who, date) | Evidence |
|---|---|---|---|---|---|---|
| E1 | Find Italian benchmarks that actually run with our model (ITA-Bench, Evalita-LLM tasks via lm-eval-harness); pick a fixed set; record task versions, prompts, metrics, n and chance level | G8 | | todo | | |
| E2 | Italian benchmark evaluator in `track_f/` (separate from `scripts/evaluate.py`) saving **per-question** results | E1 | | todo | | |
| E3 | Save per-question results for the English benchmarks too (`scripts/evaluate.py` stores only totals; wrap it from `track_f/` without changing the scoring) | G8 | | todo | | |
| E4 | Per-sequence CE evaluator for the Italian test set and English validation (for error bars); must match `evaluate()`'s mean exactly | — | | todo | | |
| E5 | `track_f/prompts.json`: ~5 Italian and 1–2 English prompts, sampling settings and seed. **Commit before any adaptation run; never edit afterwards** | — | | todo | | |
| E6 | M0 baselines: full English benchmarks, Italian benchmarks, Italian dev CE, generations from `prompts.json` | E2, E3, E5, D6 | | todo | | |

## P. Proposal (target: 10 Dec, before the pilots)

| ID | Task | Depends on | Owner | Status | Done (who, date) | Evidence |
|---|---|---|---|---|---|---|
| P1 | Fill in `PROPOSAL.md`: question, hypothesis, control, treatments, metrics and success criteria, token budget, data lineage, correctness checks, stopping rule, risks | D2, E1 | | todo | | |
| P2 | Group review and agreement; commit | P1 | all | todo | | |

## R. Pilots and main runs (target: pilots 11 Dec, M1 and M2 13 Dec)

| ID | Task | Depends on | Owner | Status | Done (who, date) | Evidence |
|---|---|---|---|---|---|---|
| R1 | GPU smoke run of `continue_pretraining.py` (tiny budget): step-0 English CE equals G5's; measure tokens/s, peak memory, evaluation time; decide on sampled softmax and review fix 4 | G5, D6 | | todo | | |
| R2 | Learning-rate pilots: ~3 learning rates × ~40–50M tokens, each with its own short schedule; ledger rows; choose the learning rate on Italian dev CE and English CE (**F6**) | R1, P2 | | todo | | |
| R3 | Fix the final budget from the measured speed; update the proposal | R2 | | todo | | |
| R4 | **M1** main run (Italian only) in tmux; monitor; back up `runs/` and `final.pt`; ledger row | R3 | | todo | | |
| R5 | **M2** main run (same total budget, English replay share from the proposal); back up; ledger row | R3, D9 | | todo | | |
| R6 | (Optional) extra replay shares (e.g. 10%, 30%) for a trade-off curve, or a second seed for M1, if budget and time allow | R4, R5 | | todo | | |

## V. Final evaluation (target: 15 Dec) (the test set is used only here, once)

| ID | Task | Depends on | Owner | Status | Done (who, date) | Evidence |
|---|---|---|---|---|---|---|
| V1 | Italian **test** CE (with per-sequence error bars) for M0, M1, M2 | R4, R5, E4 | | todo | | |
| V2 | English frozen-validation CE for M0, M1, M2 (identical settings) | R4, R5 | | todo | | |
| V3 | Full English benchmarks for M1 and M2 (M0 from E6), per-question results saved | R4, R5, E3 | | todo | | |
| V4 | Italian benchmarks for M1 and M2 (M0 from E6) | R4, R5, E2 | | todo | | |
| V5 | Generations from `prompts.json` for M0/M1/M2; label each error by type (English words, grammar, repetition, invented facts) (**T4**) | R4, R5, E5 | | todo | | |

## A. Analysis, figures and tables (target: 18 Dec) (committed scripts that read the logged JSON)

| ID | Task | Depends on | Owner | Status | Done (who, date) | Evidence |
|---|---|---|---|---|---|---|
| A1 | Plot script: **F1** trade-off (English CE vs Italian dev CE, paths through snapshots), **F2** learning curves (two panels, warmup and cooldown marked), **F3** training objective split by language | R4, R5 | | todo | | |
| A2 | **F4** benchmark bars with chance line and error bars (state ±1 SE or 95% CI) | V3, V4 | | todo | | |
| A3 | Tables: **T1** main results (CE, ppl, Δ vs M0, bits per byte, benchmarks with n and SE, tokens, GPU-hours, cost), **T2** setup and lineage, **T3** tokenizer stats, **T4** errors, **T5** run ledger summary | V1–V5, D10 | | todo | | |
| A4 | Interpretation: what the evidence supports and what it does not; limitations (one seed, short pilots, benchmark noise near chance, possible replay overlap) | A1–A3 | | todo | | |

## W. Write-up and submission (target: report 23 Dec; slides before the presentation)

| ID | Task | Depends on | Owner | Status | Done (who, date) | Evidence |
|---|---|---|---|---|---|---|
| W1 | Report from `templates/REPORT.md`: question, method, control, results, ablation, interpretation, limitations, references with exact versions | A4 | | todo | | |
| W2 | `result.json` from `templates/result.json` | A3 | | todo | | |
| W3 | Final checkpoints with SHA256 and loading instructions, uploaded to the course's artifact storage (not Git) | R4, R5 | | todo | | |
| W4 | Raw evidence: all `metrics.jsonl`, evaluation JSON, data manifests, ledger with total GPU-hours and cost | V1–V5 | | todo | | |
| W5 | Slides: hypothesis, setup, F1/F2/F4, T1, one failure case | A1–A3 | | todo | | |
| W6 | Demo: one reproducible evaluation command and one meaningful failure case, with fixed prompts and settings | V5 | | todo | | |
| W7 | Reproducibility check: fresh clone, run the tests, follow the README commands; fix anything missing | W1–W4 | | todo | | |
| W8 | AI use: `AI_USE_LOG.md` complete; acknowledgement section in the report | — | | todo | | |
| W9 | Submit through the course channel (confirm the channel and format) | W1–W8 | | todo | | |
| W10 | Copy everything off the instance, check the copy, then **destroy** the Vast instance; final cost in the ledger | W3, W4 | | todo | | |
