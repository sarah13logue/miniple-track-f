# Dynamic context: Track F (where we are now)

Update this file at the end of every work session: move finished items to "Done", record decisions with their date,
and keep "Next" short and in order. Permanent facts belong in `fixed_context.md`; run details belong in `EXPERIMENT_LEDGER.md`.

**Last updated:** 11 Dec 2026, afternoon (Sarah: all GPU work done, box destroyed, open tasks listed below); evening: task 67 (Vittorio)

## Pick up here

1. Get the latest code: `git pull && git submodule update --init` (first time: clone with `--recurse-submodules`, see the top-level README).
2. Read `fixed_context.md` (rules), then this file, then `data_research.md` (the Italian data findings).
3. Check the tests still pass: `python -m unittest discover -s VariABleS_TrackF/tests` from the repo root.
4. **All GPU work is done (11 Dec); no GPU is rented.** Training, evaluation and the snapshot curve are in git under
   `results/` (ledger rows 18–32). Checkpoints: the six `final.pt` on Sarah's Mac, all 57 on the group Drive folder
   `MiniPLE_TrackF` (check with `results/checkpoints_sha256.txt`). Per-question samples: two `.tgz` archives on the same Drive.
   What is left is analysis and writing; nothing needs to be re-run.
5. **Open tasks (11 Dec); pick one without an owner, put your name in `TASKS.md` and push:**

   | # | Task | Owner | Waits on | Still to do |
   |---|---|---|---|---|
   | 38 | Proposal review | Alessandra, Bozhidar | | Both review `submission/PROPOSAL.md`, then move your name to "Reviewed" in `TASKS.md` row 38 |
   | 67 | Statistics | Vittorio | | ✅ done 11 Dec: `results/statistics/ce_scorecard.md` (both hypotheses supported) |
   | 56 | Final checkpoints | Sarah | | Loading instructions; decide how to hand them in |
   | 49 | Label the generated texts | Vittorio | | ✅ done 12 Dec: `results/generations/labels.json`, `labels_review.md` |
   | 30 | Tokens-per-word plot (F5) | | | Plot Italian vs English from the task 29 stats |
   | 51 | Benchmark bar chart (F4) | | | Run `plot_runs.py` on the final results and make the chart |
   | 52 | Tables T1–T5 | Vittorio | 49 | Build all five tables; the CE numbers and criteria are in `results/statistics/ce_stats.json` |
   | 53 | Interpretation and limitations | Vittorio | 51, 52 | Write it |
   | 54 | Report | | 53 | Fill in the draft `submission/REPORT.md` |
   | 55 | `result.json` | Vittorio | 52 | Fill in from the course template |
   | 58 | Slides (about 8 min, 17 Dec) | | 51, 52 | Fill in the outline in `submission/SLIDES.md` |
   | 59 | Demo | | 49 | One evaluation command and one failure case |
   | 61 | AI use | Vittorio | | Paste the course's guideline wording; acknowledgement section in the report |
   | 60 | Reproducibility check (documentation only) | | 54–57 | README and report list every command, version and seed; add matplotlib to the README setup |
   | 62 | Submit (29 Dec) | | everything | Confirm the channel and format, then submit |

   Task 44 (extra replay shares) was dropped on 11 Dec (Sarah). Report and slide drafts: put your name on the `Owners:` line
   of the sections you will write; find gaps with `grep -n TODO`.
6. Git (11 Dec): `main` is the only live branch. `italian-eval` is the closed PR #1 (replaced by PR #2), nothing to merge;
   `task32-33-benchmarks-adeco` is merged (PR #2).

## Status at a glance

- **Dates:** **presentation 17 Dec, 16:00, presenting time about 8 min**; final code and report due **29 Dec** (latest announcement; the intro slides'
  15 Dec project end and 23 Dec deadline are superseded).
- Phase: **analysis (11 Dec)**. All six runs finished overnight on instance 65121585: M1 and M2, seeds 1337/1338/1339
  (ledger L21–L27), plus English and Italian benchmarks and generations for M0 and all six (L28, L30). Results and run logs
  are in git (`results/`, `results/runs/<name>/metrics.jsonl`); checkpoints on Sarah's Mac (finals) and the group Drive
  folder `MiniPLE_TrackF` (all, check with `results/checkpoints_sha256.txt`). Per-question samples: `results_with_samples_2026-12-11.tgz` and `snapshot_benchmarks_with_samples_2026-12-11.tgz` in `runs/` on Sarah's Mac and on the group Drive (11 Dec). **Final evaluation done once (tasks 45, 46, L31, `results/ce/`).
  Next: statistics (67), plots and tables (50–53), then report and slides.**
- **First look (not the final evaluation; in-run losses on Italian dev and the first 128 English sequences, update 3,051):**
  Italian dev CE M0 4.161 → M1 2.034–2.035, M2 2.080–2.081; English CE M0 2.800 → M1 3.788–3.809, M2 3.006–3.007.
  So M2's English rise is ~21% of M1's (threshold ≤ 75%) and M2 keeps ~98% of M1's Italian gain (threshold ≥ 90%).
  English benchmarks follow: HellaSwag acc_norm 39.1 / 31.0–31.3 / 35.7, ARC-E 58.4 / 40.3–41.5 / 52.9–54.0 (M0 / M1 / M2).
  Italian: MultiBLiMP 55.5 → ~91 (M1) / ~90 (M2); Evalita FAQ stays at chance (25–27%) for every model.
- **Final CE statistics (task 67, Vittorio, 11 Dec; `results/statistics/ce_scorecard.md`):** overall hypothesis supported
  (Italian test CE 4.215 → 2.037, English 2.820 → 3.813 on all 2,441 sequences, all seeds agree). Replay hypothesis supported:
  M2 is 0.788 ± 0.005 below M1 on English (every seed pair), keeps 0.206 of M1's English rise (95% CI 0.204–0.209; ≤ 0.75)
  and 0.978 of its Italian gain (≥ 0.90); same on the 2,313 sequences not used for the LR choice. Italian cost of replay
  +0.048 ± 0.001 nats. Course protocol: M1 3.798, M2 3.006 vs the 3B model's 3.008.
- **Done 11 Dec:** M1 and M2 ×3 (tasks 42, 43); M0 baselines (36); checks 64, 65, 66, 69, 70; Italian evaluator fixed twice; final evaluation (45, 46); snapshot benchmark curve (68, ledger 32)
  (task YAMLs next to `utils.py`, `f25038b`; Evalita FAQ pin `c78458f`, `850a91e`). ITA-Bench row counts (9,998 / 1,713) are the
  full pinned validation splits; `expected_n` corrected (task 32).
- **Done 10 Dec:** proposal written (Sarah, tasks 37, 40, 41); prompts frozen (35); Italian benchmark set agreed (31) and
  PR #2 merged (evaluators, tasks 32–33); PR #1 closed; decisions LR 0.3×, 500M tokens, warmup 25M / decay 125M, 3 seeds per
  arm, €30 ceiling; code: per-seed data shuffle (`shuffle_italian_train.py`), snapshots at the schedule boundaries, peak
  reserved memory logged; results plan (`RESULTS_PLAN.md`); task list aligned with the proposal (tasks 64–70 added).
- **GPU setup done 8 Dec (tasks 11–15):** M0 English CE reproduced on our GPU: **2.799646** vs 2.799718 (diff 0.00007, course
  tolerance 0.001). Ledger L6–L7.
- **On the GPU box (8 Dec):** 3B English corpus verified; `italian_v1` rebuilt there, byte-identical to the Mac copy; benchmark
  tools work. **Smoke run done (L11):** step-0 English CE equals M0 exactly; 74k tokens/s (≈ 1.9 h per 500M tokens); peak 19.25 GiB.
  **Always pass `--compile`** (without it: out of memory, L10).
- **First finding (smoke run, full original LRs):** Italian dev CE 4.16 → 2.89 in 10M tokens, but English CE 2.80 → 3.58, past the
  3B reference (3.008) after only ~2M tokens. The learning-rate pilots (task 40) should include clearly lower LRs.
- **LR pilots done 8 Dec (task 40, L12–L14):** 40M Italian tokens each, warmup 2M, decay 10M, seed 1337 (start: Italian 4.161, English 2.800).

  | Peak LR (× original 6e-4 / 8e-4) | Italian dev CE | English CE |
  |---|---:|---:|
  | 1× | 2.382 | 4.034 |
  | 0.3× | 2.547 | 3.315 |
  | 0.1× | 2.857 | 3.033 |

  No setting is best on both: lower LR keeps English much better and learns Italian more slowly. **Group chat, 8 Dec:** LR 0.3× proposed for
  M1/M2 (Sarah); replay share agreed at 20%; budget is task 41. Record all three in `PROPOSAL.md`.
- **M0 English benchmarks on our GPU (L15):** HellaSwag 39.07%, PIQA 67.52%, ARC-E 58.38%, ARC-C 27.90%, all within 1 SE of the
  course's numbers. `results/m0/english_benchmarks.json`.
- GPU spend so far: about $0.50 (ledger totals) before 10 Dec; instance 65121585 ran 10 Dec 15:26 UTC to about 12:14 UTC 11 Dec (20.8 h × $0.282 = $5.87), now destroyed. **Total about $6.37, ~22.2 GPU-hours** (estimate from hourly rates, storage not included; ledger footer).
- **Group chat, 8 Dec evening:** English replay share for M2 agreed at **20%** (80% Italian); peak LR **0.3×** proposed by Sarah;
  final runs (M1, M2) planned to start **Thu 10 Dec**, results by the weekend. Italian prompt translations checked (Alessandra,
  Vittorio): Sarah to freeze `prompts.json` (task 35). Alessandra is working out which Italian tests to use (tasks 31–32).
- **9 Dec:** Vittorio took task 28 (English replay slice and its overlap check) and task 41 (budget). No job is running.
- Repo access: all four (`sarah13logue`, `vtrbrb`, `Bokata1`, `adecocco`) have push rights (task 3 done 8 Dec).

## Proposal (written 10 Dec by Sarah; group review pending, task 38): what the runs must follow

Read by the AI 10 Dec. Full text: `submission/PROPOSAL.md`. The key commitments:

- **Arms:** M0 (50B checkpoint, untrained), M1 (500M Italian, r = 0), M2 (r = 0.2: 99,942,400 English + 399,933,440
  Italian, every 5th micro-batch English; the Italian part is the first 399.9M tokens of M1's stream for the same seed).
- **Seeds:** 1337, 1338, 1339 per arm. `--seed` alone does nothing here, so seed s trains on `italian_v1_s<s>`
  (`src/shuffle_italian_train.py`; 1337 uses the original `italian_v1`). M1 and M2 with the same seed share the Italian
  order; the English replay slice is the same for all seeds. Fewer than 3 completed runs in an arm = "preliminary".
- **Budget and schedule:** 3,051 updates × 163,840 = 499,875,840 tokens; warmup 153 updates, stable to 2,289, linear
  decay to 0 over 762; peak 0.3× (AdamW 1.8e-4, Muon 2.4e-4); weights only, fresh optimizer; `--compile` always.
- **In-run evaluation:** every 50 updates (pass `--eval-every-tokens 8192000`; the default is 20M), Italian dev and
  English validation, first 128 sequences each. During training only Italian dev loss may drive a decision.
- **Checkpoints:** final (with SHA256) plus snapshots at updates 153 and 2,289: the trainer now always snapshots the
  end of warmup and the start of cooldown (10 Dec). **Keep the default 100M-token snapshots:** they are needed for the task-specific benchmark curve (task 68).
- **Stopping:** full 3,051 updates, no early stopping. If a run diverges, stop, log it, and any fix is applied to every
  M1 and M2 run, which are all rerun.
- **Correctness checks to record:** `eval_ce.py` on M0, `--sequences 128`, English: mean must give 2.799646 (L7) within
  0.001, before any M1/M2 run; seed check (seeds 1337 and 1338 on the same data, 50 updates: same losses);
  M2's loader yields exactly 2,440 English and 9,764 Italian micro-batches; step 0 = M0.
- **Final evaluation, once, after all six runs:** Italian test CE on all 2,441 sequences (`eval_ce.py`); English CE in two
  forms: course protocol (first 128, `evaluate_loss.py`, compared with 3.008) and all 2,441 (`eval_ce.py`, used for the
  replay test, also reported on the other 2,313 sequences alone as a robustness check). Benchmarks and generations on
  M0 and all six checkpoints.
- **Success criteria (fixed before any M1/M2 run):** overall: M1 mean Italian CE below M0 and English above, each by
  more than 2 paired SE, all three seeds in the same direction. Replay: M2 English below M1 by more than 2 paired SE (mean
  and each seed pair); M2's English rise is at most 75% of M1's; M2 keeps at least 90% of M1's Italian gain. Ratios only
  if M1's effects exceed 2 SE, with a 95% paired bootstrap CI over sequences on seed-averaged per-sequence CE.
- **Cost:** about 17 GPU-hours, about $5.50; ceiling €30.

## Done

- 5 Dec:
  - Cloned the course repo at commit `99aa2da`; `check_starter.py` and `verify_artifacts.py --checkpoints none` pass.
  - Created the private group repo (`origin`), with the course repo as `upstream` (push disabled; replaced on 6 Dec by the submodule).
  - Created the tracking files: AI log, ledger, proposal draft, README.
  - Created a Vast.ai account and SSH key.
  - Rented a 3090 instance and stopped it immediately (details in the ledger).
  - Wrote `track_f/continue_pretraining.py` and its CPU tests (48/48 tests pass, course + ours). Then:
    - reviewed it and fixed three issues: atomic output folder, timer from launch, evaluation time excluded from throughput;
    - added per-language training loss, early evaluations (1M/2M/5M/10M tokens) and library-version logging.
  - Moved all group work into `track_f/`.
  - Wrote `fixed_context.md`, `dynamic_context.md` and `TASKS.md`.
- 6 Dec:
  - **Repo reorganised.** The top level now holds only `README.md`, `VariABleS_TrackF/` (our work) and `miniple-challenge_original/`
    (the course repo as a git submodule, pinned at `99aa2da`, unchanged). Old names: `track_f/`, then `course/`. All tests and course checks pass (ledger row 1).
  - **Task 20 done: Italian data research** → `data_research.md`. Key facts:
    - FineWeb-2 `ita_Latn`, pinned revision `af9c13333eb981300149d5ca60a8e9d659b276b9`, licence ODC-By 1.0 (cite arXiv:2506.20920).
    - 85 train files (357 GB, 239M documents) plus a 41k-document test file; already near-duplicate-filtered (MinHash) by FineWeb-2.
    - **Rows are not shuffled** (blocks of rows from one crawl dump), so "first N rows" gives a biased sample.
    - Rough estimate (ledger row 2): 0.364 tokens/byte, median 705 tokens/document, ~3.6B tokens per train file.
  - Clarified **slice vs split**: sampling row groups chooses whole documents; the split assigns whole documents to train/dev/test
    after dedup; the course did the same for English (section in `data_research.md`).

- 7 Dec:
  - **Task 21 decided** (Sarah for the group): slice = first 700 row groups of a seed-1337 permutation; dev/test ≥ 5M tokens; train ≥ 800M.
  - **Tasks 22–27 done:** `download_italian.py` (ledger L3) and `build_italian.py` (L4), with CPU tests. Result `italian_v1`:
    831,386,968 train / 5,002,252 dev / 5,000,106 test tokens; 691,591 / 4,259 / 4,150 documents; 0 duplicates removed
    (FineWeb-2 had already deduplicated); no shared documents between splits. 78–79% of dev/test documents come from a website that
    also appears in train (reported, not filtered). Crawl years 2013–2024 all present. Optional MinHash near-duplicate check not run.
  - **Task 29 done: T3** (`results/tokenizer_stats.json`, ledger L5). Italian vs English: 0.363 vs 0.214 tokens/byte,
    2.32 vs 1.32 tokens/word, 64.0% vs 9.8% of words split. Accented letters (`è`, `à`) are two byte-tokens each.
  - Task 31 research: candidate Italian benchmarks in the pinned harness, sizes, licences, revisions → `benchmarks.md` (proposal).
  - Started rough drafts of the report (`submission/REPORT.md`, course template) and the slides (`submission/SLIDES.md`), with
    `[TODO #NN]` placeholders tied to tasks and `Owners:` lines per section. Tasks may now have several owners (rules in `TASKS.md`).
  - Reviews/audit of our code: fixed the English-replay duplication bug (new test) and 7 small items (snapshot time out of throughput,
    help path, temp-file cleanup, count of special tokens inside documents, faster/simpler T3 code, shortcut note). 14 tests pass.
  - Fixed the replay test so it checks its own error message ("two different offsets"), not just any exit.
  - AI recommendation, **not yet agreed by the group:** drop optional tasks 30 (F5 plot), 33 (per-question English results; SE from
    totals is enough) and 44 (extra replay shares / second seed) unless time is left, and skip the optional MinHash check in task 26.
- 8 Dec:
  - **Task 3 done:** all four teammates have repo access.
  - **Task 34 done:** `src/eval_ce.py` scores a checkpoint sequence by sequence (batch 1, so each loss is one sequence)
    and saves mean CE, standard error, bits per byte and the per-sequence values (for paired M1-vs-M0 differences).
    CPU test: its mean equals the course `evaluate()`. 15 tests pass.
  - **Task 35 drafted:** `src/prompts.json`, 6 Italian + 3 English continuation prompts (three IT/EN pairs to compare forgetting, one is the course's
    SETUP.md example),
    the course's default sampling settings and seed 1337, error labels for T4. **Group: review, then set `status` to frozen.**
    Edited with Sarah: added the course's SETUP.md prompt and its Italian translation; the story is about an old woman;
    each IT/EN pair now says exactly the same thing (fact pair is about Rome). Italian-only: recipe, news, science.
  - **Task 37 drafted:** `submission/PROPOSAL.md` filled from the decisions so far; open points (hypothesis wording, success
    criteria, replay share, budget, learning rate) marked PROPOSED or `[TODO #NN]` for the group to settle (task 38).

## Current resources

- **Vast.ai instance 65121585** (rented 10 Dec by Sarah, on-demand): 1× RTX 3090, Taiwan, machine 36023, reliability
  99.95%, $0.282/h running, 150 GB disk, 8 CPU, 32 GB RAM, driver 610.57.04. SSH (10 Dec): `ssh -p 50345 root@220.130.209.122`.
  Code rsynced from the Mac at `82cb25c` to `/root/miniple-track-f`; logs in `/root/logs/`. The earlier instance 64793363
  (Sweden) was destroyed 8 Dec.
  - **Destroyed 11 Dec by Sarah**, after a full check: all 57 checkpoints re-hashed on the box = `results/checkpoints_sha256.txt`;
    Drive copy of `runs/` confirmed by Sarah; six `final.pt` on Sarah's Mac with matching SHA256; every result, log, script and code
    file compared with the repo; `data/italian_v1` and `data/english_replay_noval` on Sarah's Mac, identical to the box. Lost with
    it: `italian_v1_s1338/s1339` (rebuild with `shuffle_italian_train.py`). Final cost: about $6.37 in total (task 63, ledger footer).
  - Copying from this box to the Mac is slow (~5 MB/s; macOS `openrsync` hangs on big files, use `scp`). Box → Drive with
    Vast's Cloud Copy is fast.
  - Next session: rent a fresh 3090 and redo the setup (ledger L6-L9): rsync code from the Mac (no GitHub login on the box), course
    venv `miniple-challenge_original/.venv`, 50B checkpoint, 3B corpus, rebuild `italian_v1` and check hashes against
    `results/italian_v1/metadata.json`, reproduce M0 CE ≈ 2.7997. Always train with `--compile`.
  - Lesson (8 Dec): a stopped instance can lose its GPU to another renter ("Scheduling…" for hours to weeks), and storage costs
    ~$0.07/h, so destroy between sessions and keep the setup a short list of commands.
- Local Mac (Sarah): `.venv` at the repo root (CPU PyTorch) for running tests; not used for training.
  - Holds the built Italian data in `VariABleS_TrackF/data/` (3.4 GB with the slice). The GPU box needs it too: rebuild there with the
    same two commands (deterministic; compare hashes with `results/italian_v1/metadata.json`) or copy `italian_v1/` (1.7 GB).
  - 7 Dec: installed the course-pinned `datasets==5.0.1` (brings `pyarrow` 26.0.1; moved `huggingface_hub` 2.6.0 → 1.33.0). All 48 tests still pass.
  - `miniple-challenge_original/scripts/check_starter.py` fails with this venv (exit 126) because the folder path contains spaces; run it with a Python whose path has none, e.g. `/opt/anaconda3/bin/python`.

## Code state

`VariABleS_TrackF/src/continue_pretraining.py` does the following:

- loads the weights only, then builds a fresh Muon+AdamW optimizer with a WSD schedule (warmup, stable, linear decay to 0);
- trains on Italian `train.bin`, optionally interleaved with English replay (`--english-share`, `--english-replay FILE[:OFFSET]`), with exact Italian/English token accounting and no data reuse;
- evaluates Italian dev CE and English frozen CE (plus perplexity and bits per byte) at step 0, at 1M/2M/5M/10M tokens, every 20M tokens and at the end;
- saves weights-only snapshots every 100M tokens and a full `final.pt`;
- logs cost and GPU-hours.

It expects the Italian data folder to hold `train.bin`, `dev.bin`, `test.bin` (uint16) and a `metadata.json` with `format: track_f_italian_v1`, `vocab_size`, `tokenizer_sha256` and `files` (token counts). `build_italian.py` produces exactly that (verified with `load_italian_metadata`).

Known limits:

- An interrupted run restarts from zero; there is no resume.
- Sampled softmax is off.
- One extra GPU sync per update; measure it in the first pilot before changing anything.
- (Fixed 7 Dec) Listing the same file twice in `--english-replay` used to give each entry its own reader from token 0 (every L2 batch
  shown twice). Now one reader per file continues where it stopped; a test fails on the old code.

## Decisions made

| Date | Decision | Why |
|---|---|---|
| 5 Dec | Continued pretraining (not from scratch) | recommended by the course; studies Italian gain vs forgetting |
| 5 Dec | Separate script `continue_pretraining.py` reusing `train.py`'s pieces; `train.py` untouched | the course forbids `--resume` for a new stage; keeps reference scoring intact |
| 5 Dec | English replay from the course's 3B corpus (default: cooldown files `decay_l2`/`decay_l3_qa`/`decay_l3_style` at 50/25/25; fallback: L2 only) | same source as the 50B training, so no second variable; final choice goes in the proposal |
| 5 Dec | Pilots are short runs (~40–50M tokens each, own short schedule) to choose the learning rate | cheap (~$0.05 each) |
| 5 Dec | All group files live in `track_f/` (superseded 6 Dec) | course files stay mergeable with upstream |
| 6 Dec | Top level = `README.md` + `VariABleS_TrackF/` (our work) + `miniple-challenge_original/` (course repo as submodule) | clean top level; course stays unchanged and updates are a submodule bump |
| 6 Dec | Italian source: FineWeb-2 `ita_Latn` at revision `af9c133` | pinned, permissive licence, already filtered and deduplicated per language |
| 7 Dec | Italian slice (task 21): first 700 row groups of a seed-1337 permutation over all train row groups; no extra filter, no rehydration; exact dedup; split by document into test ≥ 5M, dev ≥ 5M, train the rest (≥ 800M tokens). Full table in `data_research.md` | representative of all crawl years; room for runs up to 1.6× the planned 500M; dev/test mirror the course's 5M validation |
| 7 Dec | Report and slides are drafted in the repo as Markdown (`submission/REPORT.md`, `SLIDES.md`) with `[TODO #NN]` placeholders tied to tasks | everyone can edit, versioned, numbers traceable to a task; turned into real slides at the end (task 58) |
| 7 Dec | A task or section can have several owners (`Name1, Name2`) | the whole group writes the report and slides |
| 8 Dec | English replay share for M2: 20% of training tokens (80% Italian) | agreed in the group chat |
| 10 Dec | M1/M2: peak LR 0.3× (Muon 2.4e-4, AdamW 1.8e-4) and 500M tokens per run; warmup 25M, decay 125M tokens (the pilots' 5% / 25%) | pilots L12–L14: 0.3× keeps English far better than 1× and still learns Italian; 500M ≈ 1.9 h ≈ $0.60 per run (Sarah, 10 Dec) |
| 10 Dec | M2 English replay: the 3B corpus's cooldown files `decay_l2`/`decay_l3_qa`/`decay_l3_style` at 50/25/25 from offset 0, the same slice for every seed, **cleaned** of every document that copies a validation document or shares a 50-token run with one | the raw slice holds 31 exact copies of validation documents and passages covering 1.03% of the scored English targets; the cleaned files none (task 28, L16–L17) |
| 10 Dec | Trained checkpoints are copied to Sarah's Mac (`VariABleS_TrackF/runs/<name>/`, git-ignored) and their SHA256 checked **before the GPU box is destroyed** | they exist only on the rented box; the course wants the final checkpoint with its SHA256 |
| 10 Dec | Group GPU spending ceiling: €30 for now | planned total about $5.50 (17 GPU-hours); leaves room for reruns |
| 10 Dec | `prompts.json` frozen (6 Italian + 3 English prompts, course sampling defaults, seed 1337) | group reviewed; must not change before the runs |
| 10 Dec | Italian benchmarks: MultiBLiMP-ita, ITA-Bench HellaSwag-it and PIQA-it, Evalita FAQ prompts 1, 2, 5, 6 (FAQ reported per prompt and as their mean). Dropped: `xcopa_it`, `lambada_openai_mt_it`, ITA-Bench ARC-Easy-it, FAQ prompts 3-4 | group chat (Alessandra's proposal, agreed): few metrics, mostly non-overlapping; FAQ 3-4 ask for a letter, which small models guess |

## Open decisions (settle in the proposal or the pilots)

- Italian benchmarks: **decided 10 Dec** (see Decisions). Evaluator: PR #2 (Alessandra, tasks 32–33) merged 10 Dec; PR #1
  (Bozhidar) closed, its review shaped the final set. Not yet run on the GPU: smoke test on M0 first.
- Sampled softmax on or off (off now; check speed in the first pilot).

## Benchmark evaluator update (9 Dec; current plan supersedes the earlier draft)

- The earlier draft used HellaSwag IT, XCOPA IT, LAMBADA IT and six Evalita FAQ prompt variants. The selected four-family Task 32 suite is: MultiBLiMP-ita, ITA-Bench HellaSwag-ita, ITA-Bench PIQA-ita and Evalita FAQ prompts 1, 2, 5 and 6.
- Task 32 language coverage is Italian only: `multiblimp_ita`, `itabench_hellaswag_it-it`, `itabench_piqa_it-it`, and Evalita FAQ prompts 1, 2, 5 and 6. Task 33 is the separate English retention suite.
- FAQ task review found that the course-pinned official prompts 1, 2, 5 and 6 are question-only prompts; their `doc_to_choice` already supplies full answer texts from fields A-D, and `doc_to_target` selects the correct answer text. Thus official scoring is answer-text likelihood, not A/B/C/D label prediction. We use the built-in official tasks unchanged; prompts 3 and 4 also score answer texts but include option text in the prompt. The four variants each use the same 401 questions; report them separately and by unweighted mean, not as 1,604 independent items.
- Task 32: `src/eval_italian_benchmarks.py` runs only the seven selected Italian tasks (MultiBLiMP-ita, ITA-Bench HellaSwag-ita, ITA-Bench PIQA-ita, and four FAQ prompt variants) and saves a summary JSON plus per-question JSONL. ITA-Bench HellaSwag/PIQA task files and `utils.py` are copied unchanged at commit `9e8bcd3cd8f77a81076a8c47f3ff7d67430bc2e9`, with Apache-2.0 `LICENSE` and `NOTICE.md`. The four Evalita FAQ prompts use the course-pinned official tasks unchanged. Dataset revision prefixes are resolved to full SHAs and logged.
- Task 33: `src/eval_english_benchmarks.py` wraps the course `scripts/evaluate.py` `MiniPLEHarness`, DATASETS, task YAMLs and revisions unchanged; it adds only `log_samples=True` and saves per-question JSONL for HellaSwag, PIQA, ARC-Easy and ARC-Challenge.
- Tests added: 13 Task 32 helper tests, 3 Task 33 wrapper tests and 2 local task-config tests (18 total, all pass in this environment). Both scripts compile and their `--help` commands work. **Not yet verified:** TaskManager loading against the full course-pinned harness, actual dataset downloads, checkpoint loading, full GPU integration or reported scores. Task 31 group confirmation and integration smoke tests remain pending. **11 Dec:** verified end to end by the full runs (ledger 28, 30, 32).

## Next (in order)

The full, detailed list with owners and status is `TASKS.md`; this is the short version.

1. Done 10–11 Dec: setup, checks, M1 and M2 ×3, benchmarks and generations (ledger L18–L30). The M2 replay build and run
   commands are in L24–L27 and `/root/m2.sh` on the box.
2. Done 11 Dec: ITA-Bench row counts explained (full pinned splits), task 68 snapshot benchmarks done (ledger 32, `results/snapshot_benchmarks/`).
3. Done 11 Dec: final evaluation once (L31): Italian test M0 4.215, M1 2.037, M2 2.085; English (all 2,441) M0 2.820,
   M1 3.813, M2 3.025 (seed means). Instance 65121585 destroyed 11 Dec after a full check; no GPU rented now.
4. Statistics (task 67, paired SEs and CIs from the per-sequence values in `results/ce/`), figures and tables, then `REPORT.md` and `SLIDES.md`
   (talk about 8 min) and the demo.
5. Before submission, task 60: a documentation check only, nothing is re-run. Check that the README and the report's Reproduction
   section give every command, version and seed (`docs/DELIVERABLES.md`, 20% of the grade). Known gap: matplotlib missing from the README setup.

## Open questions

- Presentation: **17 Dec 2026, 16:00** (task 6 done 8 Dec). Talk length **about 8 min** (Information from Google Classroom post by Siria Sannino on 08.12).
- Exact wording of the course's new AI guideline: to paste into `AI_USE_LOG.md` (task 5).
- Does the group accept the benchmark set and FAQ prompt selection in `benchmarks.md` (task 31) and the recommended cut (MinHash)? Decided 11 Dec (Sarah): keep task 30 (F5 plot), drop task 44 (extra replay shares), removed from `TASKS.md`.
- What the FineWeb-2 file prefixes `000`–`004` mean (not documented; only matters if we sample by prefix).
