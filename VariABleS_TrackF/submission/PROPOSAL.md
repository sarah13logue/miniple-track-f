# Experiment proposal

Owners:

- **Team / authors:** Team VariABleS: Vittorio Barbusci, Alessandra De Cocco, Sarah Logue, Bozhidar Mihaylov
- **Primary track:** F (build an Italian model), starting condition **continued pretraining** of the supplied 50B-token English
  checkpoint.
- **One-sentence research question:** How much Italian does a short continued-pretraining stage on Italian web text teach the
  50B English MiniPLE model, how much English does it cost, and does mixing English replay data into that stage reduce the cost?
- **Hypothesis and mechanism:** 
  - **H1 (Italian gain).** Continued pretraining on 500M Italian tokens (M1) lowers Italian test cross-entropy relative to the supplied checkpoint which was only trained on 50B tokens of English (M0). Most of the reduction happens in the first tens of millions of tokens.
    *Mechanism:* the model already has general language ability that carries over to Italian. Its tokenizer can also
    already encode Italian, though at 1.7× as many tokens per byte as English (T3).
  - **H2 (English cost).** The same stage (M1) raises English cross-entropy relative to the supplied checkpoint (M0).
    *Mechanism:* the weights are now fitted to a different distribution, and re-warming the learning rate from zero causes
    forgetting of the original training data (Ibrahim et al. 2024).
  - **H3 (Replay).** Running a second pretraining (M2), replacing 20% of the Italian tokens with English text from the pretraining distribution gives a smaller English increase than Italian-only training (M1), at a small cost in Italian cross-entropy.
    *Mechanism:* with replay, the training loss still includes the original distribution, so the weights aren't fitted to
    Italian alone. The Italian cost comes from M2 seeing 100M fewer Italian tokens.



  - **Primary metrics:** **Italian test cross-entropy** (full vocabulary, every whole 2,048-token sequence of `test.bin`, scored once
    at the end), also reported in bits per byte.
  - Success for M1: Italian test CE below M0's by more than 2 paired standard errors (per-sequence CE, `src/eval_ce.py`).
  - English retention: English frozen CE reported for every model; the line we watch is **3.008**, the course's 3B-token
    reference. Above it, adaptation cost more English than the 50B model's extra 47B tokens of training gave.
    We expect M1 to finish above this line: the 0.3× pilot already reached English CE 3.315 after only 40M tokens (ledger
    L13), and M1 trains 12× longer, most of it at the peak learning rate. This is a prediction, not a success condition;
    the question is how far above the line M1 lands and how much of that gap M2's replay closes.
  - Replay (M2 vs M1): M2's English CE rise is smaller than M1's by more than 2 paired standard errors; its Italian cost is
    reported, not required to be zero.
  - Secondary measures, reported for M0, M1 and M2 but not part of the success criterion: the Italian benchmark suite
    (MultiBLiMP-ita, ITA-Bench HellaSwag-ita and PIQA-ita, Evalita FAQ prompts 1/2/5/6), the four course English benchmarks,
    each with n, standard error and chance level, and generations from the frozen prompts with error labels. A model this
    small scores near chance on several benchmarks, so a difference counts only if it exceeds 2 standard errors.
  - A negative or mixed result is reported as such.
  
- **Control and treatment:**

  | Model | What it is | Role |
  |---|---|---|
  | M0 | supplied 50B checkpoint, unchanged | control (evaluated only) |
  | M1 | M0 + continued pretraining on Italian only | main treatment |
  | M2 | M0 + same total token budget, 20% English replay the rest Italian | replay ablation |

  Held fixed across M1 and M2: starting weights, total training tokens, optimizer, learning-rate schedule, batch size, seed 1337,
  Italian data order, evaluation code and settings. Only the English share changes, so M2 sees fewer Italian tokens.
- **Parameters:** 146,496,016 total, all trainable and active, no auxiliary parameters (architecture unchanged). Peak VRAM
  19.25 GiB at micro-batch 20 with `--compile` (measured in the GPU smoke run, ledger L11; without `--compile` it runs out of memory, L10); the course trains this model with the same batch on one RTX 3090.
- **Starting checkpoint and inherited budget:** `miniple-challenge_original/baselines/50b/final_l3_mix.pt`, SHA256
  `957249a427b31e4237063cdc70d789551da6971c3da106a27a8c623d043a7898`; inherited training 49,999,872,000 English tokens (seed 1337,
  learning rate decayed to zero). Only the weights are loaded: fresh optimizer and schedule, not `--resume`.
- **Data sources, tokenizer, splits, mixture, repeat exposure:**
  - Italian: FineWeb-2 `ita_Latn` (Penedo et al. 2025), revision `af9c13333eb981300149d5ca60a8e9d659b276b9`, ODC-By 1.0. Slice:
    first 700 row groups of a seed-1337 permutation of all 238,995 train row groups (all crawl years 2013–2024). Exact
    deduplication (0 duplicates), no extra filtering. Whole-document split: train 831,386,968 / dev 5,002,252 / test 5,000,106
    tokens. Provenance with SHA256s: `VariABleS_TrackF/results/italian_v1/`.
  - English replay (M2 only): from the course's prepared 3B corpus training streams, never the frozen validation.
    [TODO #28: files, offsets; PROPOSED default the cooldown mix `decay_l2` / `decay_l3_qa` / `decay_l3_style` at 50/25/25].
  - Tokenizer: the frozen course tokenizer (32,768 tokens), context 2,048.
  - Repeat exposure: **none planned**. The largest run uses at most 500M of the 831M Italian train tokens, in one pass; replay
    files are read once from the recorded offsets.
- **Training token budget, evaluation grid, learning-rate schedule:**
  - Budget: **500M tokens per run** (decided 10 Dec; ≈ 1.9 h at the measured 74k tokens/s), the same for M1 and M2.
  - Schedule: warmup–stable–decay, linear decay to zero; peak learning rates **0.3× the original** (Muon 2.4e-4 / AdamW 1.8e-4;
    decided 10 Dec from the pilots, ledger L12–L14). Warmup 25M and decay 125M tokens (decided 10 Dec: the pilots' 5% / 25% proportions).
  - Batch: 20 sequences × 4 accumulation steps × 2,048 tokens = 163,840 tokens per update.
  - Evaluation during training: Italian dev CE and English frozen CE (128 × 2,048 tokens each, the course protocol) at step 0, after
    1M, 2M, 5M and 10M tokens, then every 20M tokens and at the end. Weights-only snapshots every 100M tokens (for F1 paths).
- **GPU and hours (measured speed):** one RTX 3090 rented on Vast.ai at $0.323/h. Measured training speed 74k tokens/s
  (ledger L11), so a 500M-token run takes about 1.9 h. Spent so far (setup, pilots, M0 English evaluations): about 1.4 h, about
  $0.50 (ledger). Remaining: M1 + M2 ≈ 3.8 h, setup and evaluations ≈ 2–3 h. Total about **8 GPU-hours, about $2.50**, plus storage. Group ceiling
  [TODO #8].
- **Pilot, correctness check, and ablation:**
  - Correctness: CPU tests of the training and evaluation code (`python -m unittest discover -s VariABleS_TrackF/tests`); M0's
    English CE reproduced on our GPU (≈ 2.799718, task 15); the step-0 evaluation of every run equals M0's own CE (task 39).
  - Pilots: about 3 learning rates × 40–50M tokens, each with its own short schedule, chosen on Italian dev CE and English CE (F6).
  - Ablation: M2 (English replay) against M1 at equal total tokens.
- **Stopping conditions and checkpoint saving (PROPOSED):** a run stops if the loss becomes non-finite (gradient clipping raises an error on a non-finite gradient norm). A
  pilot is stopped early if Italian dev CE is still above its step-0 value after 10M tokens. Main runs are not stopped on English
  CE: the forgetting curve is a result. If time runs short, M2 is cut, never the M0 vs M1 comparison. Every run saves
  weights-only snapshots every 100M tokens and a full `final.pt`; final checkpoints get a SHA256 [TODO #56].
- **Final evaluation / untouched test plan:** after M1 and M2 finish, once each for M0, M1 and M2: Italian test CE with
  per-sequence standard errors (`src/eval_ce.py`), English frozen CE, the four course English benchmarks in full (HellaSwag
  `acc_norm`, PIQA `acc`, ARC-Easy `acc`, ARC-Challenge `acc_norm`) with per-question outputs from Task 33, the four-family
  Italian benchmark suite from Task 32 (MultiBLiMP-ita, ITA-Bench HellaSwag-ita, ITA-Bench PIQA-ita, and Evalita FAQ prompts 1/2/5/6),
  and generations from `src/prompts.json` (frozen 10 Dec). Evalita FAQ reports the official prompt variants 1, 2, 5 and 6 separately
  and by their unweighted mean; each uses the same 401 questions and the official task configs score full answer-text continuations
  with `acc` (not letter tokens; see `planning/benchmarks.md`).
  Decisions use only the dev split; the test split is not read before then.
- **Primary references and code revisions:**
  - Course repository `99aa2da` (submodule `miniple-challenge_original/`, unchanged); our code: this repository, commit recorded in
    every run log.
  - lm-evaluation-harness `d6de81643928d653435c431bae19945d41d32520` (course-pinned).
  - Penedo et al. (2025), FineWeb2, arXiv:2506.20920. Ibrahim et al. (2024), arXiv:2403.08763 (re-warming and replay in continued
    pretraining). Rust et al. (2021), ACL (tokenizer fertility). Magnini et al. (2025), Evalita-LLM, arXiv:2502.02289.
- **Known risks or uncertainties:**
  - One seed per configuration, so differences smaller than evaluation noise cannot be claimed.
  - The Task 32 Italian benchmark suite uses the Italian variants only; English retention is measured separately with the course's four Task 33 benchmarks. A 146M model may score near chance on some tasks. Evalita FAQ uses the course-pinned official answer-text multiple-choice scoring with `acc`.
  - 78–79% of Italian dev/test documents come from websites that also appear in train (no document is shared).
  - The learning rate is chosen from short pilots; the full-length run may behave differently.
  - The replay data are from the model's own pretraining corpus, so M2 partly re-shows text M0 has already seen.
  - The GPU is rented: an interrupted run restarts from zero (no resume), which costs time and money.

## Experiment ledger

Planned runs; every real run, including failed pilots, goes in `EXPERIMENT_LEDGER.md` with its measured tokens, hours and cost.

| Run | Change / hypothesis | Seed | Tokens | GPU-hours | Result / status | Next decision |
|---|---|---:|---:|---:|---|---|
| control (M0) | supplied 50B checkpoint, evaluated only | 1337 (inherited) | 0 (inherits 50B EN) | ~1 (evaluations) | English CE 2.799646 (L7) and benchmarks (L15) reproduced; Italian evaluations to do | — |
| pilots | ~3 peak learning rates, short schedules, Italian only | 1337 | 3 × 40M | 0.5 | done (L12–L14) | chose 0.3× |
| candidate (M1) | Italian only | 1337 | 500M | ~1.9 | proposed | — |
| ablation (M2) | 20% English replay at the same total tokens | 1337 | 500M | ~1.9 | proposed | — |
