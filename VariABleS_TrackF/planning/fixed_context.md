# Fixed context: Track F (things that do not change)

Read this first, then `dynamic_context.md` for where the project stands now (its "Pick up here" section says what to do next) and `TASKS.md` for the full task list. If you are an AI assistant, also read
`miniple-challenge_original/AGENTS.md` (its paths are relative to `miniple-challenge_original/`) and follow it. Change this file only when a rule or decision is permanently changed, and note why.

## Course and deadlines

- Course: Fundamentals of Data Science (FDS-26/27), Sapienza University of Rome, Prof. Indro Spinelli. Final project: the MiniPLE challenge.
- Group of 4. Track **F: build an Italian model**, starting condition **continued pretraining** of the supplied 50B English checkpoint.
- Presentation **17 Dec 2026, 16:00** (our group's slot, assigned by the professor); talk length **about 8 min**. Final code and report due **29 Dec 2026**.
  These are the latest announced dates (updated 9 Dec, Vittorio); they replace the intro slides (`00_intro.pdf`: project
  9 Nov – 15 Dec, report and code by 23 Dec). Dates have changed several times: the latest announcement wins over the slides.
- Final report (TA, Google Classroom, read 12 Dec): **2 pages, references excluded**, in the TA's LaTeX template
  (two-column CVPR style) in `VariABleS_TrackF/submission/report_template/` (its README has the TA's post). The
  references section is **mandatory**. Deliverables will be collected with a Google Form (not shared yet).
- If time runs short: cut M2, never the M0 vs M1 comparison.
- Graded as research, not a leaderboard; a well-explained negative result is acceptable. Suggested rubric: experimental validity 30%, implementation and correctness 25%, analysis and ablation 25%, reproducibility and communication 20%.
- AI use is allowed but must be acknowledged: every AI-assisted session gets a row in `AI_USE_LOG.md`.

## Source documents (read the originals before relying on a rule)

- Course repo, in `miniple-challenge_original/`: `AGENTS.md`, `README.md`, `docs/SETUP.md`, `docs/PROTOCOL.md`, `docs/TRACKS.md` (section F), `docs/DELIVERABLES.md`, `templates/`.
- Italian data source: FineWeb-2 `ita_Latn` dataset card at the pinned revision; our summary is `data_research.md`.
- Course slides `MiniPLE_Challenge.pdf` and the TA's `vast_quickstart_updated.pdf` (outside the repo, shared by the course).

## Experiment design

| Model | What it is | Purpose |
|---|---|---|
| M0 | supplied 50B checkpoint `miniple-challenge_original/baselines/50b/final_l3_mix.pt`, unchanged | control; evaluated only |
| M1 | M0 + continued pretraining on Italian only | Italian gain vs English forgetting |
| M2 | M0 + same **total** token budget as M1, part Italian and part English replay (share to decide, e.g. 20%) | does replay reduce forgetting, and at what Italian cost? |

- Equal total budgets for M1 and M2 remove the "trained longer" confound (so M2 sees fewer Italian tokens).
- Planned budget: roughly 300–500M tokens per run (~1–2 h each on a 3090; reference speed ≈ 3.5 h per 1B tokens).
- Same tests on all three models:
  1. Italian held-out CE: primary metric; dev for decisions, test **once** at the end.
  2. Italian benchmarks: e.g. ITA-Bench, Evalita-LLM/ItaEval tasks, with original prompts and metrics. Near-chance scores are acceptable if reported honestly; translated English benchmarks alone are not enough.
  3. English CE on the frozen validation set.
  4. The four English benchmarks: HellaSwag `acc_norm`, PIQA `acc`, ARC-Easy `acc`, ARC-Challenge `acc_norm`, run in full (never `--limit`). Report raw and normalised accuracy where both exist.
- Compare Italian with English only in **bits per byte** (the tokenizer splits Italian into more pieces): bpb = CE × tokens / (bytes × ln 2).
- Report changes against M0 as ΔCE and as a perplexity ratio e^(ΔCE).
- Benchmark standard error ≈ √(p(1−p)/n). Never put the training objective on the same axis as validation CE.

## Rules (from the course; do not break)

- Never modify `miniple-challenge_original/` (in particular `miniple-challenge_original/baselines/`: frozen validation, tokenizer, reference checkpoints) or `miniple-challenge_original/data/ultrafineweb_3b/`.
- Never use `--resume` on the reference checkpoint to start the Italian stage. Load the weights only, then start a fresh optimizer and schedule (that is what `VariABleS_TrackF/src/continue_pretraining.py` does).
- Use the existing tokenizer (32,768 vocabulary) and context 2048. Seed 1337 for the controlled comparison.
- Italian train/dev/test: deduplicated, then split by **whole documents**, from a pinned and bounded source. Never train on dev or test. Use the test set exactly once.
- English replay: from the course's prepared 3B corpus training streams, never `val_l2.bin` or `miniple-challenge_original/baselines/validation`. Record the exact files, offsets and share.
- Count every training token honestly, including repeats and failed runs. Record every run in `EXPERIMENT_LEDGER.md`, including failed pilots and cost.
- Never invent scores, timings or runs. Distinguish proposed, running, completed and verified results.
- One RTX 3090 (24 GB). Never put access tokens or keys in code, logs or commits.
- Money and accounts belong to group members: an AI assistant never rents, stops or destroys GPU instances or enters payment details; it explains and the member does it.

## Reference numbers (from the course materials)

| Checkpoint | English frozen CE | HellaSwag | PIQA | ARC-E | ARC-C |
|---|---|---|---|---|---|
| 50B (M0) | 2.799718 (ppl ≈ 16.4) | 39.23% | 67.95% | 58.38% | 27.65% |
| 3B reference | 3.0082439556717873 | 32.60% | 64.85% | 54.63% | 26.37% |

Reproducing M0's English CE ≈ 2.7997 on our GPU is the definition of a working setup. English CE above 3.008 after adaptation would mean forgetting worth more than the 50B model's extra 47B tokens of training.

## Model facts

- 146,496,016 parameters; 18 layers, width 640, vocabulary 32,768, context 2048.
- Optimizer: Muon (hidden matrices, peak LR 8e-4) + AdamW (embeddings and norms, peak LR 6e-4). BF16, FlashAttention, Liger.
- Batch: 20 sequences × 4 accumulation steps × 2048 tokens = 163,840 tokens per update.
- The 50B run decayed its learning rate to zero, so continued pretraining must re-warm it (see Ibrahim et al. 2024, arXiv 2403.08763).
- Full checkpoints are about 1.4 GB (`model`, `model_config`, optimizer, RNG state).

## Required deliverables for Track F

Starting checkpoint and seed; Italian corpus and filtering details; exact adaptation token budget and GPU-hours; before/after Italian and English results; tokenizer statistics; representative errors. Plus the report (2 pages in the TA's template, see above; the long draft in the course's `templates/REPORT.md` structure is `submission/REPORT.md`), `result.json`, raw `metrics.jsonl` and evaluation JSON, plots generated by a committed script, the final checkpoint with SHA256, slides and a short reproducible demo.

Planned figures and tables:

- **F1** trade-off plot: English CE (x) vs Italian dev CE (y), with paths through snapshots.
- **F2** learning curves: Italian dev CE and English CE against adaptation tokens.
- **F3** training objective, split by Italian and English batches.
- **F4** benchmark bars with a chance line and error bars.
- **F5–F6** (optional) tokenizer comparison and learning-rate pilots.
- **T1** main results; **T2** setup and lineage; **T3** tokenizer statistics; **T4** representative errors (fixed prompts in `prompts.json`, committed before the first run); **T5** run ledger.

## Repository conventions

- The top level holds only `README.md`, `VariABleS_TrackF/` (our work: `planning/`, `submission/`, `src/` with code and `prompts.json`, `tests/`) and `miniple-challenge_original/`.
- The course repo is the git submodule `miniple-challenge_original/`, pinned at `99aa2da` and never edited. Check with `git -C miniple-challenge_original status` (nothing to commit).
- Italian data go in a new folder under `VariABleS_TrackF/data/` (never committed). Each run gets a fresh `VariABleS_TrackF/runs/<descriptive_name>/`.
- Remotes: `origin` is the group's private repo. Inside `miniple-challenge_original/`, `origin` is the course repo (pushing to it is disabled).
- Our commands run from the repo root; course commands (`train.py`, `scripts/...`) run inside `miniple-challenge_original/`. Tests: `python -m unittest discover -s VariABleS_TrackF/tests` from the root, and `python -m unittest discover -s tests` inside `miniple-challenge_original/`.
