# Track F task list

Everything needed to finish the project, in order. Rules and background are in `fixed_context.md`; the current status is in `dynamic_context.md`.

## How to use this list

1. **Before starting a task:** `git pull`, add your name to **Owner** and set **Status** to `doing`. Commit and push right away (`git commit -am "TASKS: #11 doing"`).
   **Several people can own one task:** list all names (`Name1, Name2`). If a task already has an owner, add yourself and agree in the group chat who does which part.
   For the report (54) and slides (58), also put your name on the `Owners:` line of each section you take in `submission/REPORT.md` / `submission/SLIDES.md`.
2. **When it is finished:** set **Status** to `done` and fill in **Done (who, date)**. In **Evidence**, write where the proof is: a commit hash, a ledger row (`L3`), or a file.
3. **If you are stuck,** set `blocked` and write why in Evidence.
4. Commit the task-list update together with the work itself, then update `dynamic_context.md` at the end of the session.
5. **To see what is open:** `grep -E "(todo|doing|blocked) \|" VariABleS_TrackF/planning/TASKS.md`.

Statuses (write the icon and the word): ✅ `done`, 🔄 `doing`, ⬜ `todo`, ⛔ `blocked`.

- **Who:** first names, comma-separated when several people share a task. AI-assisted work is recorded in `AI_USE_LOG.md`.
- **Due:** target dates from the plan. If time runs short, cut M2 (43), never M0 vs M1.
- **Depends on:** what must be `done` first.

---

## Group setup and admin (target: 8 Dec; done)

| # | Task | Depends on | Owner | Status | Done (who, date) | Evidence |
|---|---|---|---|---|---|---|
| 1 | Clone course repo at `99aa2da`; `check_starter.py` and `verify_artifacts.py --checkpoints none` pass | — | Sarah | ✅ done | Sarah, 5 Dec | ledger row 0 |
| 2 | Private group repo with course repo as `upstream` (push disabled) | 1 | Sarah | ✅ done | Sarah, 5 Dec | github.com/sarah13logue/miniple-track-f |
| 3 | Invite the 3 teammates (repo → Settings → Collaborators); each accepts | 2 | Sarah | ✅ done | Sarah, 8 Dec | `vtrbrb`, `Bokata1` accepted 7 Dec; `adecocco` 8 Dec |
| 4 | Tracking files: AI log, ledger, proposal draft, README, fixed/dynamic context, this list | 2 | Sarah | ✅ done | Sarah, 5 Dec | `track_f/` |
| 5 | Get the exact wording of the course's current AI guideline; paste it into `AI_USE_LOG.md` | — | Sarah | ✅ done | Sarah, 10 Dec | |
| 6 | Find the presentation date; add it to `dynamic_context.md` | — | Sarah, Bozhidar | ✅ done | Sarah, 8 Dec (date); Bozhidar, 10 Dec (talk length) | **17 Dec 2026, 16:00**; talk length about 8 minutes (Google Classroom post by Siria Sannino, 8 Dec: "Each presentation should last about 8 minutes") |
| 7 | Vast.ai account, credit, SSH key added | — | Sarah | ✅ done | Sarah, 5 Dec | |
| 8 | Agree a group cost ceiling (e.g. $40) and how to split it; record it in `dynamic_context.md` | — | all | ✅ done | Sarah, 10 Dec | ceiling €30 for now |
| 9 | Each teammate: clone the repo with `--recurse-submodules` (see README), read `fixed_context.md` and `dynamic_context.md`, run `python -m unittest discover -s VariABleS_TrackF/tests` | 3 | all | ✅ done | Sarah, 10 Dec | |
| 10 | Decide who has GPU access (Vast account owner, shared SSH keys) and how results are backed up off the instance | 7 | Sarah | ✅ done | Sarah, 10 Dec | Sarah rents the Vast instance; results and checkpoints are copied to Sarah's Mac before the box is destroyed (`dynamic_context.md` Decisions, 10 Dec) |

## GPU setup and reproducing M0 (target: 8 Dec; done) (costs money: start the instance only for a work block)

| # | Task | Depends on | Owner | Status | Done (who, date) | Evidence |
|---|---|---|---|---|---|---|
| 11 | Start the instance; connect with VS Code Remote-SSH; learn tmux (`tmux new -s work`, detach with Ctrl-b then d, `tmux attach -t work`) | 7 | Sarah | ✅ done | Sarah, 8 Dec | instance 64793363 (Sweden); repo copied with rsync (no GitHub token on the box) |
| 12 | First commands: `touch ~/.no_auto_tmux`, install git/tmux/python3-venv; `nvidia-smi`; check Python 3.12 (install with `uv` if missing) | 11 | Sarah | ✅ done | Sarah, 8 Dec | RTX 3090, driver 595.91.07, Python 3.12.3 |
| 13 | Clone the **group** repo with `--recurse-submodules` on the instance (`gh auth login`); in `miniple-challenge_original/`: `bash scripts/install.sh`; `pip freeze > environment.txt`; run course and our tests; record versions in the ledger | 12 | Sarah | ✅ done | Sarah, 8 Dec | install OK; 44 + 15 tests pass; versions in ledger L6, `results/gpu_environment.txt` |
| 14 | Download and verify the 50B checkpoint (`download_checkpoints.py --checkpoint 50b`, `verify_artifacts.py --checkpoints 50b`) | 13 | Sarah | ✅ done | Sarah, 8 Dec | PASS, SHA256 matches (L6) |
| 15 | **Reproduce M0 English CE ≈ 2.799718** with `scripts/evaluate_loss.py` (batch 20); record the result, hash and time in the ledger. Setup is not done until this matches | 14 | Sarah | ✅ done | Sarah, 8 Dec | **2.799646** vs 2.799718, diff 0.00007 ≤ 0.001 (L7) |
| 16 | Download and verify the 3B English corpus (needed for replay): `download_data.py`, `--validate-data-only`, `sha256sum --check` | 13 | Sarah | ✅ done | Sarah, 8 Dec | all 6 files OK (L8) |
| 17 | Sanity generations from M0 (one English prompt, one Italian prompt) to see the "before" behaviour | 14 | Sarah | ✅ done | Sarah, 10 Dec | superseded: covered by task 36 (M0 generations from all 9 frozen prompts, run on the box before M1); no separate run |
| 18 | `pip install -r requirements-eval.txt`; functional check of `scripts/evaluate.py --limit 2` on M0 (never report `--limit` scores) | 14 | Sarah | ✅ done | Sarah, 8 Dec | 4 English tasks run with `--limit 2` (L8; never report these) |
| 19 | Backup routine: push code; copy `runs/` results to a Mac or cloud with `rsync`/`scp`; test it once | 13 | Sarah | ✅ done | Sarah, 10 Dec | tested 8 Dec: run metrics, logs and M0 results copied box → Mac with rsync (`results/m0/`, `results/runs/`); checkpoints go to Sarah's Mac before the box is destroyed (Decisions, 10 Dec) |

## Italian data and tokenizer statistics (target: 9 Dec; done)

| # | Task | Depends on | Owner | Status | Done (who, date) | Evidence |
|---|---|---|---|---|---|---|
| 20 | Research FineWeb-2 `ita_Latn`: size, licence (ODC-By 1.0), file layout, revision hash to pin, fields available (URL, language score) | — | Sarah | ✅ done | Sarah, 6 Dec | `planning/data_research.md` |
| 21 | Decide the slice and filters: source files, document count, a token target with headroom (train ≥ largest budget + pilots; dev and test ≥ 262,145 tokens each, larger is better for test); any quality filter | 20 | Sarah | ✅ done | Sarah, 7 Dec | `planning/data_research.md` (task 21 table) |
| 22 | Download script in `VariABleS_TrackF/src/` (pinned revision, bounded slice, provenance manifest with file names and hashes) | 21 | Sarah | ✅ done | Sarah, 7 Dec | `download_italian.py`, ledger L3 |
| 23 | Exact deduplication (hash of normalised text) **before** splitting; record documents removed | 22 | Sarah | ✅ done | Sarah, 7 Dec | 0 duplicates removed; ledger L4 |
| 24 | Split by whole document into train/dev/test with a fixed seed; shuffle train document order; record document and token counts | 23 | Sarah | ✅ done | Sarah, 7 Dec | ledger L4, `results/italian_v1/metadata.json` |
| 25 | Tokenize with the frozen tokenizer, `<\|bos\|>` before each document (as `prepare_data.py` does); pack as uint16 `train.bin`/`dev.bin`/`test.bin` in a new `data/` folder; write `metadata.json` (`track_f_italian_v1`) and SHA256s | 24 | Sarah | ✅ done | Sarah, 7 Dec | `build_italian.py`, ledger L4 |
| 26 | Leakage checks: no document in two splits; no exact duplicates across splits; optional near-duplicate check (e.g. MinHash) | 25 | Sarah | ✅ done | Sarah, 7 Dec | exact checks pass (L4); optional MinHash check not run |
| 27 | CPU tests for the data pipeline (dedup, split disjointness, packing format readable by `continue_pretraining.py`) | 25 | Sarah | ✅ done | Sarah, 7 Dec | `tests/test_download_italian.py`, `test_build_italian.py` |
| 28 | Choose the English replay slice (files, offsets, 50/25/25 cooldown mix or L2 only) and record it: 99,942,400 tokens (2,440 micro-batches), the same slice for all three M2 seeds; check the slice has no duplicates with the frozen English validation | 16 | Vittorio | ✅ done | Vittorio, 10 Dec | cooldown files 50/25/25 from offset 0, **cleaned**: the raw slice holds 31 exact copies of validation documents and 177 with a shared 50-token run (1.03% of the scored English targets), the cleaned files none; `src/check_replay_overlap.py`, `src/build_clean_replay.py` + tests; `results/replay_overlap*.json`, `results/english_replay_noval_metadata.json`; L16–L17; `PROPOSAL.md` (Data & Tokenizer) |
| 29 | Tokenizer statistics (**T3**, required): tokens per character and per byte, characters per token, document length in tokens (median, mean), number of documents, word split rate; Italian vs English; script committed | 25 | Sarah | ✅ done | Sarah, 7 Dec | `tokenizer_stats.py`, `results/tokenizer_stats.json`, ledger L5 |
| 30 | (**F5**, kept 11 Dec) plot of the tokens-per-word distribution, Italian vs English | 29 | | ⛔ blocked (F5 dropped) | | |

## Evaluation tools and M0 baselines (target: 11 Dec, on the box before M1)

| # | Task | Depends on | Owner | Status | Done (who, date) | Evidence |
|---|---|---|---|---|---|---|
| 31 | Find Italian benchmarks that actually run with our model (ITA-Bench, Evalita-LLM tasks via lm-eval-harness); pick a fixed set; record task versions, prompts, metrics, n and chance level | 18 | Sarah, Bozhidar, Alessandra | ✅ done | group, 10 Dec | set agreed in the group chat 10 Dec (`dynamic_context.md` Decisions) |
| 32 | Italian benchmark evaluator in `VariABleS_TrackF/src/` (separate from `scripts/evaluate.py`) saving **per-question** results | 31 | Alessandra | ✅ done |  | 11 Dec: full runs on all 7 models and 12 snapshots (ledger 30, 32) verify it end to end. `src/eval_italian_benchmarks.py` runs the 7 selected Italian tasks; 13 Task 32 tests + 3 Task 33 tests + 2 task-config tests pass; TaskManager/dataset/checkpoint/GPU smoke test pending; 11 Dec (Sarah): row counts explained: the pinned datasets hold exactly 9,998 (HellaSwag) and 1,713 (PIQA) validation rows, all scored; `expected_n` and `benchmarks.md` corrected, no rerun needed |
| 33 | Save per-question results for the English benchmarks too (`scripts/evaluate.py` stores only totals; wrap it from `VariABleS_TrackF/src/` without changing the scoring) | 18 | | ✅ done | | 11 Dec: full runs on all 7 models and 12 snapshots (ledger 28, 32), M0 reproduces L15. `src/eval_english_benchmarks.py` wraps course scoring and logs per-question metrics; 3 CPU tests pass; course-submodule integration smoke test pending |
| 34 | Per-sequence CE evaluator for the Italian test set and English validation (for error bars); must match `evaluate()`'s mean exactly | — | Sarah | ✅ done | Sarah, 8 Dec | `src/eval_ce.py`; CPU test: mean equals `evaluate()` to 1e-5, bytes match |
| 35 | `VariABleS_TrackF/src/prompts.json`: ~5 Italian and 1–2 English prompts, sampling settings and seed. **Commit before any adaptation run; never edit afterwards** | — | Sarah | ✅ done | Sarah, 10 Dec | frozen 10 Dec; draft committed 8 Dec (6 IT + 3 EN, three IT/EN pairs with identical meaning, incl. the course's example prompt, course default sampling); group to review and freeze |
| 36 | M0 baselines: full English benchmarks, Italian benchmarks, Italian dev CE, generations from `prompts.json` | 32, 33, 35, 25 | Sarah | ✅ done | Sarah, 11 Dec | all on box 65121585: English benchmarks (L28, reproduce L15), Italian benchmarks (L30, after fixes `f25038b`, `850a91e`), generations `results/generations/m0.json`; Italian dev CE 4.1607 at step 0 of every run |

## Proposal (target: 10 Dec; done)

| # | Task | Depends on | Owner | Status | Done (who, date) | Evidence |
|---|---|---|---|---|---|---|
| 37 | Fill in `PROPOSAL.md`: question, hypothesis, control, treatments, metrics and success criteria, token budget, data lineage, correctness checks, stopping rule, risks | 21, 31 | Sarah | ✅ done | Sarah, 10 Dec | `submission/PROPOSAL.md` final 10 Dec |
| 38 | Group review and agreement; commit | 37 | all | 🔄 doing | | done when all four have reviewed `PROPOSAL.md`. Reviewed: Sarah (10 Dec), Vittorio (10 Dec; comments in the group chat),Bozhidar 13 Dec. Still to review: Alessandra |

## Pilots and main runs (target: pilots done 8 Dec; M1 seeds 11 Dec, M2 seeds 12 Dec)

| # | Task | Depends on | Owner | Status | Done (who, date) | Evidence |
|---|---|---|---|---|---|---|
| 39 | GPU smoke run of `continue_pretraining.py` (tiny budget): step-0 English CE equals 15's; measure tokens/s, peak memory, evaluation time; decide on sampled softmax and review fix 4 | 15, 25 | Sarah | ✅ done | Sarah, 8 Dec | step 0 = M0 exactly; 74k tokens/s; 19.25 GiB peak with `--compile` (OOM without, L10); full LR: English CE 3.58 after 10M tokens (L11) |
| 40 | Learning-rate pilots: ~3 learning rates × ~40–50M tokens, each with its own short schedule; ledger rows; choose the learning rate on Italian dev CE and English CE (**F6**) | 39, 38 | Sarah | ✅ done | Sarah, 10 Dec | LR 0.3× chosen 10 Dec; 3 pilots run 8 Dec (L12–L14): 1× / 0.3× / 0.1× → Italian 2.38 / 2.55 / 2.86, English 4.03 / 3.32 / 3.03 at 40M; LR choice pending (group) |
| 41 | Fix the final budget from the measured speed; update the proposal | 40 | Vittorio, Sarah | ✅ done | Sarah, 10 Dec | 500M tokens per run (≈ 1.9 h at 74k tokens/s); in `PROPOSAL.md` |
| 42 | **M1** (Italian only), 3 seeds (1337 on `italian_v1`, 1338 and 1339 on their shuffled copies, task 66): 3,051 updates = 499,875,840 tokens, LR 0.3× (AdamW 1.8e-4, Muon 2.4e-4), warmup 25M, decay 125M, `--compile`, `--eval-every-tokens 8192000`; runs back to back in tmux; copy `runs/` and checkpoints (final + updates 153, 2,289) to Sarah's Mac with SHA256; one ledger row per seed | 41, 64, 65, 66 | Sarah | ✅ done | Sarah, 11 Dec | L21–L23; final checkpoints on Sarah's Mac (SHA256 checked), all checkpoints to the group Drive; hashes `results/checkpoints_sha256.txt`; logs `results/runs/m1_s*/` |
| 43 | **M2** (20% English replay), same 3 seeds and Italian order as M1, same settings; English replay = the cleaned files of task 28 (rebuild them on the box first, SHA256 as in `results/english_replay_noval_metadata.json`; commands in `dynamic_context.md`, Next), `--english-share 0.2`, cycle `decay_l2_noval`, `decay_l3_qa_noval`, `decay_l2_noval`, `decay_l3_style_noval`; check the loader gives exactly 2,440 English and 9,764 Italian micro-batches; copy to Sarah's Mac; one ledger row per seed | 42, 28 |  | ✅ done | Sarah, 11 Dec | L24–L27; 2,440 English / 9,764 Italian micro-batches checked; checkpoints as task 42; logs `results/runs/m2_s*/` |
| 64 | Check `eval_ce.py` on M0: first 128 English sequences must give 2.799646 (L7) within 0.001, before any M1/M2 run | 34 | Sarah | ✅ done | Sarah, 10 Dec | 2.799485, diff 0.00016 (L19) |
| 65 | Seed check: seeds 1337 and 1338 for 50 updates on the same data (losses must match), plus 1338 on its shuffled copy (must differ); ledger rows | 66 | Sarah | ✅ done | Sarah, 10 Dec | same data differs by ≤0.0025 (GPU non-determinism), shuffled by 0.022 (L20); `results/seed_check.json` |
| 66 | Make the seed copies `italian_v1_s1338` and `italian_v1_s1339` on the box (`src/shuffle_italian_train.py`) | 25 | Sarah | ✅ done | Sarah, 10 Dec | `shuffle_italian_train.py` + test committed 10 Dec; made on box 65121585 (L18) |
| 69 | Record the run environment for `result.json`: `nvidia-smi -q` (GPU model, UUID, power and clock policy), driver/CUDA/PyTorch, CPU/RAM/disk, thread and compile settings, compile-cache policy; save to `results/` | 66 | Sarah | ✅ done | Sarah, 10 Dec | `results/env_65121585/` (L18) |
| 70 | Data-order evidence: first 5 document IDs of each seed's Italian order, and the SHA256 of the first 399,933,440 tokens of each seed's `train.bin` (the Italian stream M1 and M2 share); save to `results/` | 66 | Sarah | ✅ done | Sarah, 10 Dec | `results/data_order_evidence.json` (L18) |

## Final evaluation (target: 13 Dec) (the test set is used only here, once)

| # | Task | Depends on | Owner | Status | Done (who, date) | Evidence |
|---|---|---|---|---|---|---|
| 45 | Italian **test** CE on all 2,441 sequences (`eval_ce.py`, per-sequence) for M0 and all six runs, once, after every run is finished | 42, 43, 34 | Sarah | ✅ done | Sarah, 11 Dec | L31, `results/ce/` (per-sequence values inside each JSON) |
| 46 | English frozen-validation CE for M0 and all six runs, two forms: course protocol (first 128 sequences, `evaluate_loss.py`, compared with 3.008) and all 2,441 sequences (`eval_ce.py`, for the replay test; also reported on the other 2,313 alone) | 42, 43 | Sarah | ✅ done | Sarah, 11 Dec | L31, `results/ce/` (per-sequence values inside each JSON) |
| 47 | Full English benchmarks for all six runs (M0 from task 36), per-question results saved | 42, 43, 33 |  | ✅ done | Sarah, 11 Dec | L28; per-question samples in `runs/results_with_samples_2026-12-11.tgz` |
| 48 | Italian benchmarks for all six runs (M0 from task 36) | 42, 43, 32 |  | ✅ done | Sarah, 11 Dec | L30 |
| 68 | Task-specific evaluation curve (F/E deliverable): Italian and English benchmarks on the 100M-token snapshots of M1 and M2 seed 1337 (keep the default `--snapshot-every-tokens`), plotted against tokens | 42, 43, 32, 33 | | ✅ done | Claude Code | 11 Dec, ledger 32 |
| 49 | Generations from `prompts.json` for M0 and all six runs; label each output (English words, grammar, repetition, invented facts, off topic, none) (**T4**) | 42, 43, 35 | Vittorio | ✅ done | Vittorio, 12 Dec | `results/generations/labels.json` (63 outputs, one label each from the frozen list, plus a language-mix flag; rule and counts inside) and `labels_review.md`; M1 mixes Italian into 6 of 9 English outputs, M2 into 1 |

## Analysis, figures and tables (target: 14 Dec, so the slides have results) (committed scripts that read the logged JSON)

| # | Task | Depends on | Owner | Status | Done (who, date) | Evidence |
|---|---|---|---|---|---|---|
| 50 | Plot script: **F1** trade-off (English CE vs Italian dev CE, paths through snapshots), **F2** learning curves (two panels, end of warmup at update 153 and start of cooldown at 2,289 marked, 3.008 line on the English panel), **F3** training objective split by language; every plot saved with its underlying data (CSV/JSON) (spec: `planning/RESULTS_PLAN.md`) | 42, 43 | Bozhidar | ✅ done |Bozhidar,10 Dec,12 Dec (final figures) |`src/plot_runs.py` + `tests/test_plot_runs.py` (7 CPU tests pass), commit `142c3ff`.Done 12 Dec: final F1–F3 in `results/figures/final/`, commits `d3d9e22` (figures) and `3af87cc` (script) |
| 51 | **F4** benchmark bars with chance line and error bars (state ±1 SE or 95% CI) (spec: `planning/RESULTS_PLAN.md`) | 47, 48 |Bozhidar | ✅ done|Bozhidar,12 Dec | `src/plot_benchmarks.py` + `tests/test_plot_benchmarks.py` (6 CPU tests pass); `results/figures/final/F4_benchmarks.png` with `benchmark_means.csv`; error bars ±2 SE (≈ 95% CI), commit `8f1f350`|
| 52 | Tables: **T1** main results (CE, ppl, Δ vs M0, bits per byte, benchmarks with n and SE, tokens, GPU-hours, cost), **T2** setup and lineage, **T3** tokenizer stats, **T4** errors, **T5** run ledger summary (spec: `planning/RESULTS_PLAN.md`) | 45–49, 29 | Vittorio | ✅ done | Vittorio, 12 Dec | `src/make_tables.py` (+ `tests/test_make_tables.py`, 4 tests) fills the marked blocks of `REPORT.md` from the result files and the ledger, copies in `results/tables/`: T1, success criteria, English and Italian benchmarks, Evalita FAQ, T2 (data manifest and model lineage with checkpoint hashes, end of Method), T4, T5 (every ledger run with GPU-hours and cost; ~22.2 GPU-hours, ~$6.37). T3 measured earlier (task 29). All 63 generations with labels: `results/tables/generations_appendix.md`. The script stops if a hash, a run setting or the ledger's hours disagree with the run logs |
| 67 | Statistics script: seed-averaged per-sequence CE, paired standard errors, all-seeds-same-direction checks, the 75% / 90% ratios with 95% paired-bootstrap CIs; applies the proposal's success criteria (spec: `planning/RESULTS_PLAN.md`) | 45, 46 | Vittorio | ✅ done | Vittorio, 11 Dec | `src/stats_ce.py` + `tests/test_stats_ce.py`; `results/statistics/ce_stats.json`, `ce_scorecard.md`: overall and replay hypotheses supported (M2 keeps 0.206 of M1's English rise, 95% CI 0.204–0.209; 0.978 of its Italian gain; same on the 2,313 sequences); Italian cost of replay +0.048 ± 0.001 nats |
| 53 | Interpretation: what the evidence supports and what it does not; limitations (three seeds give only a rough spread, fixed replay slice, M2 sees 100M fewer Italian tokens, short pilots, benchmark noise near chance, possible replay overlap) (spec: `planning/RESULTS_PLAN.md`) | 50–52 | Vittorio | ✅ done | Vittorio, 12 Dec | `submission/REPORT.md`: Question and claim (hypotheses, strongest conclusion, primary target met: yes), Interpretation (what the ablation shows and does not, effects against noise, other explanations, representative failures), Cost and limitations (further limitations, checks not done, next experiment: Italian-only training on M2's 399.9M Italian tokens). Every number from results/ or the ledger |

## Write-up and submission (target: slides 16 Dec for the 17 Dec 16:00 presentation, about 8 min; report and code by 29 Dec, the deadline)

| # | Task | Depends on | Owner | Status | Done (who, date) | Evidence |
|---|---|---|---|---|---|---|
| 54 | Report from `templates/REPORT.md`: question, method, control, results, ablation, interpretation, limitations, references with exact versions (rough draft with placeholders: `submission/REPORT.md`; claim sections there) **12 Dec (TA): the final report is 2 pages, references excluded, in the TA's LaTeX template `submission/report_template/`; references are mandatory.** | 53 | Bozhidar, ? | 🔄 doing | | Bozhidar, 28–29 Dec: Setup paragraph in `main.tex` (Evaluated Approaches), F2/F4 PNGs in `report_template/`, FineWeb2 reference in `main.bib`. Still open: abstract, intro, Results (500M + 1B), author names |
| 55 | `result.json` from `templates/result.json` | 52 | Vittorio | ✅ done | Vittorio, 12 Dec | `src/make_result_json.py` (+ `tests/test_make_result_json.py`, 3 tests) writes `submission/result.json`: the course template filled for each of the six final runs from the logged files (command, data sources and hashes, token counts, schedule, final English CE vs the 3B target, benchmarks, Italian test CE, timing, environment, correctness checks, limitations). Fields that do not apply to Track F are null, with the reason in `not_applicable`. The test fails if the committed file is out of date |
| 56 | Final checkpoints with SHA256 and loading instructions: copied to Sarah's Mac before the box is destroyed (not Git); how to hand them in is decided before submission | 42, 43 | | 🔄 doing | Sarah | 11 Dec: six `final.pt` on Sarah's Mac and all 57 checkpoints on Drive, SHA256 checked (`results/checkpoints_sha256.txt`); box destroyed. Still to do: loading instructions, hand-in method (task 62) |
| 57 | Raw evidence: all `metrics.jsonl`, evaluation JSON, data manifests, ledger with total GPU-hours and cost | 45–49 | | ✅ done | Claude Code | 11 Dec: in git under `results/` (metrics, benchmark and CE JSON, box scripts and logs, data manifests); ledger footer has ~22.2 GPU-hours, ~$6.37; per-question samples as two `.tgz` on Sarah's Mac and the group Drive |
| 58 | Slides: hypothesis, setup, F1/F2/F4, T1, one failure case (outline with placeholders: `submission/SLIDES.md`; claim slides there) | 50–52 | | ✅ done  | Bozhidar| |
| 59 | Demo: one reproducible evaluation command and one meaningful failure case, with fixed prompts and settings (spec: `planning/RESULTS_PLAN.md`) | 49 | Bozhidar| ✅ done |Bozhidar, 29 Dec  |submission/DEMO.md |
| 60 | Reproducibility check: fresh clone, run the tests, follow the README commands; fix anything missing | 54–57 | | ⬜ todo | | 11 Dec: **documentation check only, nothing is re-run** (no GPU, no training or evaluation). Not a course requirement itself; it protects the 20% "Reproducibility and communication" grade (`docs/DELIVERABLES.md`: exact commands, environment versions, seeds, configuration). Check that the README setup and the report's Reproduction section list every command exactly as run (box scripts in `results/box_65121585/scripts/`, ledger commands), with versions and seeds. Known gap: README setup lacks `pip install matplotlib` (needed by `plot_runs.py`). About 30 min |
| 61 | AI use: `AI_USE_LOG.md` complete; acknowledgement section in the report | — | Vittorio | 🔄 doing | | |
| 62 | Submit through the course channel (confirm the channel and format) 12 Dec (TA): deliverables go through a Google Form, to be shared. | 54–61 |  | ⬜ todo |  |  |
| 63 | Copy everything off the instance (checkpoints to Sarah's Mac), check the copy against SHA256, then **destroy** the Vast instance; final cost in the ledger | 56, 57 | | ✅ done | Sarah, Claude Code | 11 Dec: destroyed after full check; ~$6.37 total, ledger footer |
| 71 | 1B branch code: `--start-step`/`--rewarm-tokens` in `continue_pretraining.py` (resume data positions and counters at update 2289 from a weights-only snapshot, 25M-token re-warm), `download_italian.py --first-rank`, `build_italian_extension.py`, with tests | — | Sarah | ✅ done | Sarah, Claude Code | 28 Dec: 73 tests OK, course tests 44 OK |
| 72 | Build `italian_v1x` (v1 + row groups 700–874) on the Mac; commit `results/italian_v1x/metadata.json` as the reference | 71 | Sarah | ✅ done | Sarah, Claude Code | 28 Dec: +211,307,470 tokens, ledger row 33 |
| 73 | Rent a 3090 (on-demand, ≥150 GB disk, Max CUDA ≥12.8); rsync the repo; Cloud-Copy `m1_s1337/snapshots/tokens_00375029760.pt` and `m2_s1337/snapshots/tokens_00375029760.pt` from Drive `MiniPLE_TrackF` to `/root/snapshots/m1_s1337.pt` and `m2_s1337.pt`; run `results/box_1b/scripts/setup_1b.sh`, then `PRICE=<$/h> run_1b.sh` in tmux | 72 | Sarah | ✅ done | Sarah, Claude Code | 28 Dec: instance 68547913, M1 1B and M2 1B complete (ledger rows 34–36); destroy after the triple check |
| 74 | Evaluate the 1B models (Italian test CE, English CE, benchmarks, generations, as in `final_eval.sh`), copy off, destroy the box, add ledger rows and the result to the report | 73 | | ✅ done | Claude Code | 28 Dec: `eval_1b.sh` + HellaSwag fix (row 37); analysis `src/analyze_1b.py`, `results/tables/T_1b.md`, `results/statistics/1b/`, `results/figures/1b/` (row 38) |
