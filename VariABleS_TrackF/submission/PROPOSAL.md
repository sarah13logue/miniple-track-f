# Experiment Proposal

## Team VariABleS

Vittorio Barbusci, Alessandra De Cocco, Sarah Logue, Bozhidar Mihaylov

## Track F

Build an Italian model. Starting condition: **continued pretraining**, adapting the supplied 50B-token English base
model on Italian text with a fresh optimizer and a new schedule. We study Italian quality versus English forgetting,
with English replay.

## Research Question

How much Italian does a short continued-pretraining stage on Italian web text teach the 50B English MiniPLE model, how
much English does it cost, and does mixing English replay data into that stage reduce the cost?

## Hypothesis & Mechanism

- **Overall hypothesis:** Continued pretraining on 500M Italian tokens (M1) lowers Italian test cross-entropy relative to
  the supplied checkpoint, which was only trained on 50B tokens of English (M0), and raises English cross-entropy.
  We expect the Italian gain because general language ability learned from English carries over to Italian, even though
  the tokenizer works against it: Italian costs 1.7× as many tokens per byte as English (T3). We expect the English cost
  because the weights are fitted to a different distribution, and re-warming the learning rate causes forgetting of the
  original training data (Ibrahim et al. 2024). This experiment measures the size of both effects; it does not test
  these mechanisms.
- **Tested hypothesis (replay at a fixed budget):** At the same 500M-token budget, replacing 20% of the Italian tokens
  with English text from the pretraining distribution (M2) gives a smaller English increase than Italian-only training
  (M1), while keeping most of M1's Italian gain.
  *Proposed mechanism:* with replay, the training loss still includes the original distribution. M2 also sees 100M fewer
  Italian tokens, so part of any English benefit, and of any Italian cost, may come from lighter Italian training rather
  than from the English data itself. This design compares the two recipes and does not separate those causes.

## Metrics & Success Criteria

### Metrics

- **Italian CE (the Italian gain):** full-vocabulary cross-entropy on every whole 2,048-token sequence of `test.bin`
  (n = 2,441), scored once at the end of each run.
- **English CE (the English cost)** on the frozen English validation set, reported two ways:
  - course protocol (first 128 sequences, `scripts/evaluate_loss.py`): the only form comparable with the 3.008
    reference;
  - all 2,441 whole sequences of the 5M-token set (`src/eval_ce.py`): used for the replay test.
- Both are also reported in bits per byte.

### Statistics

- M1 and M2 are each trained with three seeds. Comparisons are paired over sequences, on per-sequence CE from
  `src/eval_ce.py` averaged over each arm's seeds.
- Every difference is reported with an approximate 95% interval (± 2 paired standard errors) and its spread across
  seeds. Consecutive sequences from the same document are correlated, so the intervals are slightly too narrow.
- The intervals cover the choice of evaluation sequences. The seed spread covers run-to-run variation from the Italian
  data: each seed sets the order of the Italian training documents and, because a run uses 499.9M of the 831.4M
  training tokens, which documents it sees. The English replay slice is the same for all seeds, so its variation is not
  included. Three seeds give only a rough estimate; an arm with fewer than 3 completed runs is labelled preliminary.

### Success Criteria

- **Overall hypothesis:** supported if M1's mean Italian CE is below M0's and its mean English CE is above M0's, each by
  more than 2 paired standard errors, with all three M1 seeds in the same direction. Both are expected, so the result of
  interest is their size: the Italian drop in CE and bits per byte, and the English rise against **3.008**, the course's
  3B-token model, on the course protocol. A model above 3.008 has lost more English than the 50B model gained from its
  extra 47B tokens of training.
- **Replay hypothesis:** supported if all three hold:
  - M2's mean English CE is below M1's by more than 2 paired standard errors, and so is M2's English CE in each of the
    three seed pairs (same seed, same Italian order).
  - M2's mean English rise over M0 is at most 75% of M1's, so replay removes at least a quarter of the English cost.
  - M2 keeps at least 90% of M1's mean Italian gain over M0.
- **Thresholds:** the 75% and 90% thresholds were fixed before any M1 or M2 run and are checked on the seed means. Each
  ratio is computed only if M1's English rise and Italian gain each exceed 2 paired standard errors, and is reported with
  a 95% paired-bootstrap confidence interval over evaluation sequences (on seed-averaged per-sequence CEs) and its range
  across seeds.
- A negative or mixed result is reported as such.

### Secondary Measures

Reported for M0 and every M1 and M2 run; not part of the success criteria.

- Italian dev loss (`dev.bin`) during training of M1 and M2, showing how the Italian gain develops.
- Italian benchmarks: MultiBLiMP-ita, ITA-Bench HellaSwag-ita and PIQA-ita, and Evalita FAQ prompts 1, 2, 5 and 6,
  which use likelihood scoring (prompt selection in Appendix A).
- Course English benchmarks: HellaSwag, PIQA, ARC-Easy and ARC-Challenge.
- Generations from 9 frozen prompts, each labelled by error type (protocol in Appendix B). With one sample per prompt,
  these are illustrations, not a measurement.
- Every benchmark score is reported with n, standard error and chance level. Because a model this small is near chance
  on several benchmarks, a score counts as above chance, and two models as different, only when the gap exceeds 2
  standard errors (paired when both answer the same items). With this many comparisons, about one in twenty will pass 2
  standard errors by chance, so a single isolated difference is not read as an effect.

## Control & Treatment

- **M0 (control):** the supplied 50B-token English checkpoint with no further training. It gives the starting Italian CE
  and the English CE that every forgetting number is measured from.
- **M1 (Italian only, r = 0):** M0's weights trained on 500M tokens of Italian web text from the Italian training split.
- **M2 (Italian + replay, r = 0.2):** as M1, but 20% of the tokens are English text from the pretraining training split:
  99,942,400 English and 399,933,440 Italian (the first 399,933,440 tokens of M1's stream for the same seed). Each
  micro-batch of 20 sequences is all English or all Italian, and every 5th micro-batch (positions 4, 9, 14, …) is
  English: 2,440 of 12,204. Of the 3,051 updates, 2,440 contain one English micro-batch and 611 none; each quarter of
  the run's micro-batches holds exactly 610, so replay is spread evenly across the schedule.
- **What changes:** M1 vs M0 isolates the Italian stage. M2 vs M1 compares the two recipes at a fixed 500M-token budget.
  M2 trains on 100M fewer Italian tokens than M1, so the comparison does not separate the effect of the English data
  from that of lighter Italian training.
- **Held fixed:** starting weights, tokenizer, total tokens, batch size, sequence length, learning-rate schedule,
  optimizer settings and the three seeds (M1 and M2); evaluation sets and scoring scripts (all three models).

## Parameters

- Full-parameter training, so trainable = total and auxiliary = 0 (no adapters or added heads).
- Total: 146,496,016. Active: 146,496,016 (dense model, every parameter used for every token).
- Expected peak VRAM: 19.25 GiB at micro-batch 20 with `--compile`, measured in the GPU smoke run (ledger L11). Without
  `--compile`, the same micro-batch runs out of memory on the 24 GB RTX 3090 (L10).

## Checkpoint & Seeds

- **Checkpoint:** the supplied 50B-token English checkpoint `baselines/50b/final_l3_mix.pt`, SHA256
  `957249a427b31e4237063cdc70d789551da6971c3da106a27a8c623d043a7898`.
- **Inherited training budget:** 50B tokens (49,999,872,000) of English pretraining.
- **Seeds:** 1337, 1338 and 1339, three runs per arm. The weights come from a fixed checkpoint, dropout is 0 and the
  course loader reads the training file in order, so the seed alone does not change a run (checked, see Pilots, Checks &
  Ablation). Each seed therefore also permutes the 691,591 Italian training documents (`src/shuffle_italian_train.py`;
  seed 1337 is the original order, itself a seed-1337 shuffle). M1 and M2 with the same seed share the Italian order, so
  the comparison stays paired; the English replay slice is the same for all seeds.

## Data & Tokenizer

- **Italian:** FineWeb-2 `ita_Latn` (`HuggingFaceFW/fineweb-2`, revision `af9c13333eb981300149d5ca60a8e9d659b276b9`),
  a fixed sample of 700 row groups; FineWeb-2's own filtering only, plus exact deduplication; split by whole documents
  into train 831,386,968 / dev 5,002,252 / test 5,000,106 tokens (`train.bin`, `dev.bin`, `test.bin`).
- **Tokenizer:** the course's frozen tokenizer, unchanged. Tokenizer statistics are in table T3 of our report,
  `VariABleS_TrackF/submission/REPORT.md`, with the data in `results/tokenizer_stats.json`: the English tokenizer
  needs 0.363 tokens per byte on Italian vs 0.214 on English, about 1.7×, and splits 64% of Italian words into several
  tokens vs 10% of English words.
- **English replay (M2 only):** 99,942,400 tokens (19.99% of the budget) from the course's prepared 3B English corpus
  (release `data-3b-v1`), built from `openbmb/Ultra-FineWeb` (revision `02c85641e3d19a854be2e09139c25adaa9518063`) and
  `openbmb/Ultra-FineWeb-L3` (revision `bc3b1ba986fcaef6871b9790a413b16267c2de0f`). It uses the corpus's cooldown files
  in the course's cooldown mix, 50/25/25: the English micro-batches cycle `decay_l2`, `decay_l3_qa`, `decay_l2`,
  `decay_l3_style`, so 1,220 / 610 / 610 micro-batches (49,971,200 / 24,985,600 / 24,985,600 tokens), each file read
  in order from its start. The slice is the same for all seeds.
- **Overlap with the English validation set (task 28):** the course never splits a document between two files, but the
  same text can occur twice in the source. 177 validation documents share at least one 50-token passage with the slice
  above, 31 of them as exact copies (mostly templated web pages); together they cover 1.03% of the 262,144 scored
  English targets (`results/replay_overlap.json`). M2 therefore reads cleaned copies of the three files
  (`src/build_clean_replay.py`): same order and packing, minus every document that copies a validation document or
  shares a 50-token run with one (2.6% of the `decay_l2` tokens read, 0.26% of `decay_l3_qa`, 0.005% of
  `decay_l3_style`). The cleaned files share no document and no 50-token run with the validation set
  (`results/replay_overlap_noval.json`).
- **Repeat exposure:** none for Italian (499,875,840 of the 831,386,968 training tokens, each seen once), and no
  replay token is repeated within a run. The replay is Ultra-FineWeb text like the 50B model's pretraining data, but the
  3B corpus was prepared separately (`baselines/50b/launch_plan.json` names its own data directory; `docs/BASELINE.md`:
  "training data, budget, and schedule differ"), so whether M0 saw these exact documents is not known.

## Training Budget & Schedule

- **Exact budget:** 3,051 updates × 163,840 tokens = 499,875,840 tokens per run (the trainer rounds the 500M request
  down to whole updates). Elsewhere in this proposal, "500M" means this budget.
- **Evaluation grid:** every 50 updates (about 8.2M tokens), full-vocabulary next-token CE (all 32,768 tokens) with
  the course's unchanged `evaluate()`, on the first 128 × 2,048 tokens of the Italian dev split and of the frozen English
  validation set. Step 0 reproduces the course's English reference exactly (L11 = L7). The curves are plotted against
  consumed tokens, with the end of warmup (update 153) and the start of cooldown (update 2,289) marked, and the 3.008
  reference line drawn on the English curve.
- **Final test:** the Italian test CE uses every whole sequence of `test.bin` (`src/eval_ce.py`), scored only at the
  end.
- **Schedule:** warmup, stable phase and cooldown, with the same fractions as our pilots (5%, 70%,
  25%). The learning rate rises from 0 to its peak over 153 updates (25.07M tokens), stays at the
  peak for 2,136 updates (349.96M), then falls linearly to 0 over 762 updates (124.85M).
- **Peak learning rate:** 0.3× the original model's peak, giving Muon 2.4e-4 and AdamW 1.8e-4, chosen in the pilots
  (see Pilots, Checks & Ablation).
- **Starting point:** only the 50B checkpoint's weights are loaded, with a fresh optimizer and a new schedule.

## Compute & Cost

- **GPU model and allocation:** NVIDIA RTX 3090 (24 GB), one GPU rented on Vast.ai, paid by the group: $0.323/h for the
  8 Dec instance, $0.282/h for the current one (from 10 Dec). Group spending ceiling: €30 for now (10 Dec); the plan
  below uses about a fifth of it.
- **Per run:** about 2 h for 500M tokens ($0.56 at the current price, $0.65 at the earlier one): 1.9 h of training at the measured 74k tokens/s (ledger L11), plus
  compilation and in-run evaluations (the 40M-token pilots took 10.2 min each including both, L12–L14).
- **Total:** 6 runs (≈ 12 h) + pilot work (measured: 0.6 h) + seed check (≈ 0.1 h) + evaluation of M0 and the six runs
  (≈ 3.5 h at about 0.5 h each) + machine setup (≈ 1 h per fresh instance) ≈ **17 GPU-hours, about $5–5.50**, plus
  storage. Spent before 10 Dec (before the current instance): about 1.4 h of rented machine time, about $0.50 including
  storage; the runs and evaluations in the ledger account for about 0.7 h of it.

## Pilots, Checks & Ablation

- **Pilot:** already done: a smoke run (L11) and three 40M-token pilots at peak learning rates 1×, 0.3× and 0.1× the
  original (L12–L14), scored on Italian dev loss and English validation loss (results in the ledger). No setting was
  best on both: a higher rate learns Italian faster but forgets much more English. We chose 0.3×, which gets 91% of 1×'s
  Italian gain with 42% of its English rise. The pilots also measured the speed, memory and run time used above.
- **Correctness checks:**
  - **Scoring:** the course's English CE for the 50B checkpoint is reproduced, 2.799646 vs 2.799718, within the 0.001
    tolerance (L7). M0's scores on the four course English benchmarks are all within 1 standard error of the course's
    numbers (L15).
  - **Per-sequence scorer:** `src/eval_ce.py`, which produces every CE used in the statistics, is run on M0 over the
    first 128 English sequences before any M1 or M2 run; its mean must reproduce the course figure (2.799646, L7) within
    the 0.001 tolerance. On CPU its mean already equals the course's `evaluate()` to 5 decimal places (unit test).
  - **Loading:** before any update, the loaded model's English CE equals M0's exactly (L11), which confirms the weights
    loaded correctly.
  - **Mixing:** M2's data loader yields exactly 2,440 English and 9,764 Italian micro-batches.
  - **Replay data:** the cleaned replay files share no document and no 50-token run with the frozen English validation
    set (`results/replay_overlap_noval.json`, task 28). Rebuilt on the GPU box, their SHA256 must match
    `results/english_replay_noval_metadata.json`.
  - **Seeds:** two 50-update runs (seeds 1337 and 1338, same data) confirm that the seed alone does not change a run.
- **Ablation:** M2, which changes one setting of M1's recipe (20% of the tokens replaced with English replay), tests the
  replay hypothesis.

## Stopping & Checkpoints

- Each run stops after its full 3,051 updates (499,875,840 tokens). There is no early stopping, and nothing is decided
  on test data.
- If a run diverges (NaN loss, or a loss spike that does not recover), it is stopped and logged in the ledger, and the
  fix is decided before rerunning. Any fix is applied to every M1 and M2 run, and all are rerun.
- The target checkpoint is the final one of each run, saved with its SHA256. Checkpoints at the end of the warmup
  (update 153) and the end of the stable phase (update 2,289) are also kept for diagnosis.

## Final Evaluation

- Italian `test.bin` and the frozen English validation set are scored once on the target checkpoints of all six M1
  and M2 runs, after every run is finished. M0 is not trained, so scoring it earlier cannot affect any decision; its
  English CE was already computed to check the scoring script (L7).
- The peak learning rate was chosen in the pilots partly on English validation loss over the first 128 sequences of
  the frozen English set, the course-protocol sequences compared with 3.008. The choice applies equally to M1 and M2,
  so it favours neither arm. The other 2,313 sequences were never used for a decision, and the replay test is also
  reported on them alone as a robustness check.
- During M1 and M2, decisions use the Italian dev loss only, English validation loss is logged but never used for a
  decision, and `test.bin` is not scored before the end.
- Benchmarks and generations from the frozen prompts are run on M0 and on all six target checkpoints.

## References & Code

- Ibrahim et al. 2024, *Simple and Scalable Strategies to Continually Pre-train Large Language Models*, arXiv:2403.08763.
- Jumelet et al. 2026, *MultiBLiMP 1.0: A Massively Multilingual Benchmark of Linguistic Minimal Pairs*, TACL 14
  (arXiv:2504.02768).
- Moroni et al. 2024, *ITA-Bench: Towards a More Comprehensive Evaluation for Italian LLMs*, CLiC-it 2024.
- Magnini et al. 2025, *Evalita-LLM: Benchmarking Large Language Models on Italian*, arXiv:2502.02289.
- Penedo et al. 2025, *FineWeb2: One Pipeline to Scale Them All*, arXiv:2506.20920.
- Wang et al. 2025, *Ultra-FineWeb: Efficient Data Filtering and Verification for High-Quality LLM Training Data*,
  arXiv:2505.05427.
- Code revisions: the exact commands and commits for every run are in
  `VariABleS_TrackF/submission/EXPERIMENT_LEDGER.md`.

## Risks & Uncertainties

- The direction of the Italian gain and the English cost is close to certain; the informative results are their sizes
  and the replay comparison.
- The English replay slice is the same for every seed, so the spread across M2 seeds does not include variation from
  which English text is replayed (see Statistics).
- All results hold for a peak learning rate of 0.3× the original. The pilots showed that a higher rate gives more
  Italian gain and much more English loss.
- Italian uses 1.7× as many tokens per byte, so a 2,048-token sequence holds less Italian text than English text.
- About 79% of the Italian test documents come from websites that also appear in the Italian training data
  (`results/italian_v1/metadata.json`). Shared site text such as footers and banners can lower Italian test CE beyond
  general Italian ability, which mostly inflates the size of the Italian gain. M2's Italian tokens are the first 80% of
  M1's, so both arms are affected alike and the replay comparison much less. `src/check_replay_overlap.py` can measure
  the overlap (`test.bin` against the training tokens the runs read) if time allows.
- The course's English training data can contain copies of frozen-validation documents: task 28 found 31 in the slice
  of the 3B corpus that M2 would have read. M0, trained on the same sources, may therefore have seen some validation
  text during pretraining. All arms start from M0 and M2's replay data was cleaned, so this does not favour M2.
- Many benchmarks will be near chance for a model this small, so they may show no differences.
- GPU-hours may exceed the estimate. The pilots measured training speed, so the remaining uncertainty is evaluation
  time and machine setup.

## Experiment Ledger

L-numbers refer to rows of our full run ledger, `VariABleS_TrackF/submission/EXPERIMENT_LEDGER.md`, which also lists the
exact commands, commits and checkpoint hashes; raw metrics are in `VariABleS_TrackF/results/`. Rows already run are copied
below, followed by the two planned runs.

### Change Log

- **Peak learning rate lowered to 0.3× the original:** at the original rate the smoke run forgot English fast (L11), and
  the pilots showed that 0.3× keeps 91% of 1×'s Italian gain with 42% of its English rise (L12–L14).
- **`--compile` always on:** without it, micro-batch 20 runs out of memory on the 3090 (L10).
- **Three seeds per arm instead of one:** so that the replay comparison can be judged against run-to-run variation, as
  the rubric recommends. The seed alone does not change a run here, so each seed also sets the Italian document order.
- **Letter-choice Evalita FAQ variants dropped:** a model of this size picks letters at chance, so only the
  likelihood-scored prompts 1, 2, 5 and 6 are kept (raised in Bozhidar's review of task 31).

| Run | Change / hypothesis | Seed | Tokens | GPU-hours | Result / status | Next decision |
|---|---|---:|---:|---:|---|---|
| control (M0), L7 | supplied 50B checkpoint, English CE only | 1337 (inherited) | 0 | <0.01 | English CE 2.799646 vs course 2.799718 (tolerance 0.001): reproduced | — |
| control (M0), L15 | full course English benchmarks | — | 0 | 0.04 | HellaSwag 39.07%, PIQA 67.52%, ARC-E 58.38%, ARC-C 27.90%; all within 1 SE of the course's numbers | Italian evaluations of M0 next |
| smoke, L10 | 10M Italian tokens, original peak LR, without `--compile` | 1337 | 0 | <0.02 | failed: CUDA out of memory at micro-batch 20 | always use `--compile` |
| smoke, L11 | same as L10 with `--compile` | 1337 | 10M | 0.104 | step-0 English CE equals L7 exactly; 74,158 tokens/s; peak 19.25 GiB; Italian dev CE 4.161 → 2.890, English 2.800 → 3.575 | full LR forgets English fast: pilot lower LRs |
| pilot, L12 | peak LR 1× (AdamW 6e-4, Muon 8e-4), warmup 2M, decay 10M | 1337 | 40M | 0.170 | Italian dev 2.382, English 4.034 | — |
| pilot, L13 | peak LR 0.3× (AdamW 1.8e-4, Muon 2.4e-4), warmup 2M, decay 10M | 1337 | 40M | 0.169 | Italian dev 2.547, English 3.315 | chosen for M1/M2 |
| pilot, L14 | peak LR 0.1× (AdamW 6e-5, Muon 8e-5), warmup 2M, decay 10M | 1337 | 40M | 0.168 | Italian dev 2.857, English 3.033 | — |
| data check, L16–L17 (task 28) | English replay slice vs the frozen English validation; cleaned copies built | — | 0 | 0 | raw slice: 31 exact copies and 177 validation documents with a shared 50-token run (1.03% of scored targets); cleaned files: none | M2 reads the cleaned files |
| candidate (M1) | Italian only, LR 0.3×, warmup 25M, decay 125M | 1337, 1338, 1339 | 500M each | ~2 each (estimate) | proposed | — |
| ablation (M2) | as M1 with 20% English replay | 1337, 1338, 1339 | 500M each | ~2 each (estimate) | proposed | — |

## Appendix

### A. Evalita FAQ Prompt Selection

- Prompts 1, 2, 5 and 6 use likelihood scoring, like the course's English HellaSwag and PIQA: the model sees the
  question without the options and picks the full answer text it finds most likely, which improves as its Italian
  improves.
- Prompts 2 and 6 add a short instruction and 1 and 5 don't, showing whether results depend on wording.
- The letter-choice variants (options A–D, scored on the next token) are excluded: a model of about 146M parameters
  picks letters almost at random, so M0 and M1 would both score about 25% (chance) however much Italian M1 learned.

### B. Generation Protocol

- 9 prompts frozen in `src/prompts.json`: 6 Italian and 3 English, forming three Italian/English pairs with the same
  meaning.
- The course's example settings: max 128 new tokens, temperature 1.0, top-p 0.95, top-k 20, seed 1337, batch size 1.
- Each output gets one label: English words, grammar, repetition, invented facts, off topic, or none.
