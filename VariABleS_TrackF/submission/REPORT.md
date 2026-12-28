<!--
ROUGH DRAFT. Structure follows the course template (miniple-challenge_original/templates/REPORT.md).

How to work on this file (everyone):
- Put your first name on the "Owners:" line of any section you work on. Several names per section are fine: agree in the group
  chat who writes which paragraph.
- Placeholders look like [TODO #NN: ...], where NN is the task in planning/TASKS.md that produces the missing number or figure.
  Find them all with: grep -n "TODO" VariABleS_TrackF/submission/REPORT.md
- Numbers come only from the ledger, metrics.jsonl or results/ files. Never type a number that is not in one of them.
- git pull before editing; commit small and often, so two people rarely edit the same lines. On GitHub you can edit in the browser.
-->

# Continued pretraining of a small English language model on Italian: Italian gain versus English forgetting

Team VariABleS: [TODO #61: names]. Fundamentals of Data Science, Sapienza University of Rome, December 2026. MiniPLE challenge, Track F.

## Question and claim

Owners: Vittorio

- **Track and starting condition:** Track F (build an Italian model), continued pretraining of the supplied 50B-token English
  MiniPLE checkpoint (146,496,016 parameters).
- **Question:** how much Italian ability does a short continued-pretraining stage on Italian web text buy, and how much English
  ability does it cost? Does mixing English "replay" data into the stage reduce the English loss at a given total token budget?
- **Hypotheses (from the proposal):** continued pretraining on 500M Italian tokens (M1) lowers Italian test CE relative
  to M0 and raises English CE; at the same budget, replacing 20% of the Italian tokens with English replay (M2) gives a
  smaller English increase than M1 while keeping most of M1's Italian gain. The success criteria were fixed before the runs.
- **Strongest supported conclusion:** at a 500M-token budget and 0.3× the original peak learning rate, Italian continued
  pretraining cuts Italian test CE from 4.215 to 2.037 nats (bits per byte 2.213 → 1.069) but raises English CE from
  2.820 to 3.813. With 20% English replay, M2 keeps 97.8% of M1's Italian gain and only 20.6% of its English rise, which
  leaves M2's English CE on the course protocol level with the course's 3B model (3.006 vs 3.008). The design does not
  show whether the English data or the 99.9M fewer Italian tokens cause the retention.
- **Primary target met?** Yes: both hypotheses meet every success criterion fixed in the proposal, in every seed and on
  the 2,313 English sequences not used to choose the learning rate (success-criteria table in Results).

## Method

Owners: Bozhidar, Vittorio (English replay)

### Models compared

| Model | What it is | Role |
|---|---|---|
| M0 | Supplied 50B English checkpoint, unchanged | control (evaluated only) |
| M1 | M0 + continued pretraining on Italian only | main treatment |
| M2 | M0 + same total token budget as M1, part Italian, part English replay (20% English: 99,942,400 English and 399,933,440 Italian tokens)| replay ablation |

M1 and M2 use the same total budget (3,051 updates × 163,840 = 499,875,840 tokens per run), so neither is "trained longer"; M2 sees fewer Italian tokens.

### Training stage

A new training stage, not a resume: only the model weights of M0 are loaded; the optimizer (Muon for hidden matrices, AdamW for
embeddings and norms), the learning-rate schedule and the data order start fresh. The 50B run ended with its learning rate decayed
to zero, so the stage re-warms it: warmup over 153 updates (25M tokens), stable phase, linear decay to zero (warmup-stable-decay schedule).
Peak learning rates 0.3× the original (AdamW 1.8e-4, Muon 2.4e-4), chosen in three 40M-token pilots at 1×, 0.3× and 0.1× (ledger L12–L14).. Batch 20 × 4 accumulation × 2,048 tokens = 163,840 tokens per update.
Code: `VariABleS_TrackF/src/continue_pretraining.py`, reusing the course trainer's model, optimizer, loader and evaluation code unchanged.

### Italian data

- **Source:** FineWeb-2 `ita_Latn` (Penedo et al., 2025), revision `af9c13333eb981300149d5ca60a8e9d659b276b9`, ODC-By 1.0.
  Already language-filtered, quality-filtered and MinHash-deduplicated by its authors.
- **Slice:** the first 700 row groups (1,000 documents each) of a seed-1337 random permutation over all 238,995 row groups of the
  85 train files, so all crawl years (2013–2024) are represented. FineWeb-2 rows are stored in blocks from one crawl, so taking
  "the first N rows" would have been a biased sample.
- **Processing:** exact deduplication (SHA256 of the Unicode-NFC, whitespace-collapsed text; 0 duplicates found), no extra
  filtering, no re-weighting by duplicate-cluster size. Documents shuffled (seed 1337) and split as whole documents.
- **Splits:** train 831,386,968 tokens (691,591 documents); dev 5,002,252 (4,259); test 5,000,106 (4,150). No document or text is in
  two splits. 78–79% of dev/test documents come from a website that also appears in train (reported, not filtered).
- Provenance: `results/italian_v1/` (download manifest with every file and row group; build metadata with SHA256s).

### English replay (M2 only)

- **Source:** the course's prepared 3B English corpus (release `data-3b-v1`; Ultra-FineWeb L2 and Ultra-FineWeb-L3 at the
  revisions given in `PROPOSAL.md`), its cooldown files `decay_l2`, `decay_l3_qa` and `decay_l3_style`, mixed 50/25/25 like the
  course's cooldown: the English micro-batches cycle `decay_l2`, `decay_l3_qa`, `decay_l2`, `decay_l3_style`, each file read in
  order from its start, the same slice for every seed.
- **Share:** 20% of the tokens: 2,440 of 12,204 micro-batches, 99,942,400 English and 399,933,440 Italian tokens (the first 80%
  of M1's Italian stream for the same seed).
- **Overlap with the English validation set (task 28):** the course never splits a document between two files, but the same
  text can occur twice in the source. The raw slice held exact copies of 31 validation documents (mostly templated web pages),
  and 177 validation documents shared at least one 50-token passage with it, covering 1.03% of the 262,144 scored English
  targets (`results/replay_overlap.json`). M2 therefore read cleaned copies (`src/build_clean_replay.py`): every document that
  copies a validation document or shares a 50-token run with one was dropped (2.6% of the `decay_l2` tokens read, 0.26% of
  `decay_l3_qa`, under 0.01% of `decay_l3_style`). The cleaned files share no document and no 50-token run with the validation
  set (`results/replay_overlap_noval.json`); rebuilt on the GPU box, their SHA256s matched (ledger L17, L24).

### Evaluation

- **Italian held-out CE** (primary): full-vocabulary next-token cross-entropy on the Italian dev split during training (128 × 2,048
  tokens, the same protocol as the course's English validation); the test split is used once at the end (all 2,441 sequences; ledger L31).
- **English CE** on the frozen course validation set (unchanged).
- Italian and English are compared only in **bits per byte**, because the tokenizer splits Italian into more pieces (see T3).
- **English benchmarks:** HellaSwag (acc_norm), PIQA (acc), ARC-Easy (acc), ARC-Challenge (acc_norm), full sets, zero-shot,
  course-pinned harness.
- **Four-family Italian benchmark suite agreed by the group on 10 Dec:** MultiBLiMP-ita, ITA-Bench HellaSwag-ita,
  ITA-Bench PIQA-ita, and Evalita FAQ Italian prompts 1, 2, 5 and 6.
  Evalita FAQ uses the course-pinned official prompts 1, 2, 5 and 6; their task configs score full answer-text continuations
  with `acc`, not A/B/C/D label tokens. Each prompt uses the same 401 questions; report prompt-level scores and their unweighted
  mean, not a pooled n. See `planning/benchmarks.md` and `src/eval_italian_benchmarks.py`.
- **Generations** from fixed prompts (9 frozen prompts in `src/prompts.json`: 6 Italian, 3 English; course sampling settings, seed 1337) to label typical errors.

### T2: setup and lineage

<!-- table:T2 -->
**Data**

| Data | Source | Processing | Documents | Tokens | Used for | SHA256 |
|---|---|---|---:|---:|---|---|
| Italian train | FineWeb-2 `ita_Latn` (`HuggingFaceFW/fineweb-2`), revision `af9c133`: 700 row groups of a seed-1337 permutation, 700,000 documents | exact deduplication (0 removed), no other filter; shuffled with seed 1337, split as whole documents | 691,591 | 831,386,968 | M1 and M2, seed 1337: the first 499,875,840 (M1) or 399,933,440 (M2) tokens | `745588a3cc53…` |
| Italian train, seeds 1338 and 1339 | the same documents | reshuffled as whole documents with the seed | 691,591 | 831,386,968 | M1 and M2 with that seed, same lengths | `f7f7a5b4661a…` / `1d4e39940315…` |
| Italian dev | the same slice | whole documents | 4,259 | 5,002,252 | evaluation during training: the first 128 × 2,048 tokens | `6349fd931e60…` |
| Italian test | the same slice | whole documents | 4,150 | 5,000,106 | final evaluation, once: 2,441 × 2,048 tokens | `298bff5a3772…` |
| English replay (M2) | course 3B English corpus (`data-3b-v1`): `decay_l2`, `decay_l3_qa`, `decay_l3_style` (`138786abc20a…` / `1c50faaeecd7…` / `4781f76e3726…`) | read from the start; dropped: documents that copy a validation document or share a 50-token run with one (684 / 92 / 3) | — | 60,000,017 / 30,000,402 / 30,000,045; each M2 run reads 49,971,200 / 24,985,600 / 24,985,600 | M2, every seed (the same slice) | `5c065796274e…` / `a15e1877d31f…` / `0e0e1b0e7bbf…` |
| English validation | course, frozen (`val_l2.bin`) | unchanged | 5,809 | 5,000,001 | English CE: the first 128 × 2,048 tokens (course protocol, comparable with the 3B reference) and all 2,441 sequences | `cd9b0e5cbf20…` |
| Tokenizer | course, frozen; vocabulary 32,768 | — | — | — | every file and model above | `78025606dd6a…` |

**Models**

| Model | Starts from | Training data | Tokens (IT / EN) | Updates | Final checkpoint SHA256 (seeds 1337 / 1338 / 1339) | Ledger |
|---|---|---|---:|---:|---|---|
| M0 | supplied by the course: `final_l3_mix.pt`, 146,496,016 parameters, 49,999,872,000 English tokens (305,175 updates) | — | — | — | `957249a427b3…` | L6, L7 |
| M1 | M0's weights only: new optimizer state, schedule and data order | Italian train in the seed's order | 499,875,840 / 0 | 3,051 | `0411ab6ae582…` / `a7895241d1c2…` / `f914ea9754a2…` | L21–L23 |
| M2 | as M1 | the first 399,933,440 Italian tokens of the same order as M1 (SHA256 `aeac43e0dcc5…` / `f5bca200b8fc…` / `57d64b2f0bcd…`), plus 2,440 of the 12,204 micro-batches from the English replay files, cycled `decay_l2`, `decay_l3_qa`, `decay_l2`, `decay_l3_style` | 399,933,440 / 99,942,400 | 3,051 | `95cd53ef9409…` / `34e640cec760…` / `a8682568eabf…` | L25–L27 |

Common to the six runs (from each run's `metrics.jsonl`): batches of 20 sequences × 4 accumulation steps × 2,048 tokens = 163,840 tokens per update; 3,051 updates: warmup over 153 updates (25,000,000 tokens), constant until update 2,289, then linear decay to zero over 762 updates (125,000,000 tokens). Peak learning rates: AdamW 1.8e-4, Muon 2.4e-4 (0.3× the original ones, chosen in the pilots); weight decay 0.1, AdamW betas 0.9 and 0.95, gradient clipping 1.0, Muon momentum 0.95; bfloat16, `torch.compile`. Evaluation every 8,192,000 tokens on the first 128 sequences of the Italian dev and English validation sets. Hardware: NVIDIA GeForce RTX 3090; PyTorch 2.8.0+cu128, FlashAttention 2.8.3.post1, Liger 0.8.4; peak GPU memory reserved 19.52 GiB. Code: `82cb25c` (+ `f4ff0e7` replay scripts), as recorded in the ledger; `metrics.jsonl` logs the revision as `unknown` because git refused to read the copy on the GPU machine ("detected dubious ownership" in `results/box_65121585/logs/`). Data manifests: `results/italian_v1/`, `results/english_replay_noval_metadata.json`, `results/data_order_evidence.json`; every checkpoint hash: `results/checkpoints_sha256.txt`.
<!-- /table:T2 -->

## Reproduction

Owners: Bozhidar

All commands run from the repository root. The exact scripts used on the GPU machine are in
`results/box_65121585/scripts/` (`pipeline.sh` for M1, `m2.sh` for M2, `final_eval.sh` for the final evaluation).

```bash
git clone --recurse-submodules https://github.com/sarah13logue/miniple-track-f.git && cd miniple-track-f
python VariABleS_TrackF/src/download_italian.py --out-dir VariABleS_TrackF/data/fineweb2_ita_slice_v1
python VariABleS_TrackF/src/build_italian.py --slice-dir VariABleS_TrackF/data/fineweb2_ita_slice_v1 --out-dir VariABleS_TrackF/data/italian_v1
python VariABleS_TrackF/src/tokenizer_stats.py --out VariABleS_TrackF/results/tokenizer_stats.json

CK=miniple-challenge_original/baselines/50b/final_l3_mix.pt
D=VariABleS_TrackF/data; R=$D/english_replay_noval
# M1, seed 1337 (seeds 1338 and 1339 use $D/italian_v1_s1338 and _s1339, made with src/shuffle_italian_train.py)
python VariABleS_TrackF/src/continue_pretraining.py --init-checkpoint $CK --italian-dir $D/italian_v1 \
  --out-dir VariABleS_TrackF/runs/m1_s1337 --seed 1337 --total-tokens 500000000 --warmup-tokens 25000000 \
  --decay-tokens 125000000 --lr 1.8e-4 --muon-lr 2.4e-4 --eval-every-tokens 8192000 --compile
# M2: the same command with --out-dir .../m2_s1337 plus 20% English replay (cleaned files from src/build_clean_replay.py)
#   --english-share 0.2 --english-replay $R/decay_l2_noval.bin --english-replay $R/decay_l3_qa_noval.bin \
#   --english-replay $R/decay_l2_noval.bin --english-replay $R/decay_l3_style_noval.bin

# Benchmarks (repeat for every checkpoint with its own output file)
python VariABleS_TrackF/src/eval_italian_benchmarks.py --checkpoint <checkpoint.pt> --data-dir <course-validation-dir> --out VariABleS_TrackF/results/italian_benchmarks/m0.json
python VariABleS_TrackF/src/eval_english_benchmarks.py --checkpoint <checkpoint.pt> --data-dir <course-validation-dir> --out VariABleS_TrackF/results/english_benchmarks/m0.json

# Figures F1–F4 (CPU only): see the "Figures" section of the top-level README
```

- Environment: NVIDIA GeForce RTX 3090 (24 GB), driver 595.91.07, CUDA 12.8, Python 3.12.3, PyTorch 2.8.0+cu128,
  FlashAttention 2.8.3.post1, Liger 0.8.4 (ledger L6, `results/env_65121585/`).
- Checkpoint hashes: M0 `957249a427b31e4237063cdc70d789551da6971c3da106a27a8c623d043a7898`; M1 and M2 in T2 and
  `results/checkpoints_sha256.txt`.
- Correctness checks: CPU tests (`python -m unittest discover -s VariABleS_TrackF/tests`); step-0 evaluation equals M0's own CE
  exactly (ledger L11); M0 English CE reproduced as 2.799646 vs the supplied 2.799718 (ledger L7).
## Results

Owners: Vittorio

### T1: main results

<!-- table:T1 -->
| Model | Training tokens (IT / EN) | Italian test CE (ppl) | Italian bits/byte | English CE, all 2,441 seq. (ppl) | English bits/byte | English CE, course protocol (128 seq.) | ΔCE vs M0, Italian / English (± 2 paired SE) | GPU-hours (cost) per run |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M0 (supplied 50B) | 0 / 0 (inherits 50B English) | 4.215 (67.7) | 2.213 | 2.820 (16.8) | 0.873 | 2.800 | — | 0 |
| M1, Italian only (3 seeds) | 499.9M / 0 | 2.037 (7.7)<br>[2.036–2.037] | 1.069 | 3.813 (45.3)<br>[3.804–3.824] | 1.180 | 3.798<br>[3.788–3.809] | -2.178 ± 0.014 / +0.993 ± 0.007 | 1.92 ($0.54) |
| M2, 20% replay (3 seeds) | 399.9M / 99.9M | 2.085 (8.0)<br>[2.084–2.085] | 1.094 | 3.025 (20.6)<br>[3.024–3.025] | 0.936 | 3.006<br>[3.006–3.007] | -2.131 ± 0.013 / +0.205 ± 0.003 | 1.92 ($0.54) |
| Course 3B model (reference) | 3.0B English, from scratch | — | — | — | — | 3.008 | — | — |

M2 − M1 (the replay test, paired over sequences): Italian +0.048 ± 0.001, English -0.788 ± 0.005. Success criteria: the next table. Brackets: range across the three seeds.
<!-- /table:T1 -->

### Success criteria (fixed in the proposal before the runs)

<!-- table:criteria -->
| Criterion | Threshold | Value | Value on the 2,313 English sequences not used to choose the learning rate | Result |
|---|---|---:|---:|---|
| M1 vs M0: lower Italian test CE (2,441 sequences) | more than 2 paired SE; every seed lower | -2.178 (SE 0.007) | — | pass |
| M1 vs M0: higher English CE (all 2,441 sequences) | more than 2 paired SE; every seed higher | +0.993 (SE 0.003) | +0.993 (SE 0.004) | pass |
| M2 vs M1: lower English CE, seed means | more than 2 paired SE | -0.788 (SE 0.002) | -0.788 (SE 0.002) | pass |
| M2 vs M1: lower English CE in each seed pair | more than 2 paired SE | 3 of 3 seed pairs | 3 of 3 seed pairs | pass |
| Share of M1's English rise that M2 keeps | ≤ 0.75 | 0.206 (95% CI 0.204–0.209) | 0.206 (95% CI 0.204–0.209) | pass |
| Share of M1's Italian gain that M2 keeps | ≥ 0.9 | 0.978 (95% CI 0.978–0.979) | — | pass |

Overall hypothesis (M1 vs M0) supported: yes. Replay hypothesis (M2 vs M1) supported: yes (also on the 2,313 sequences). Italian rows use the whole test set, which no decision used. SE: paired standard error over sequences, after averaging the seeds per sequence; ratio intervals: paired bootstrap (10,000 draws). Per-seed values: `results/statistics/ce_scorecard.md`.
<!-- /table:criteria -->

### English retention benchmarks (Task 33; course scoring unchanged)

<!-- table:english_benchmarks -->
| Model | HellaSwag acc_norm (n = 10,042; chance 25%) | PIQA acc (n = 1,838; chance 50%) | ARC-Easy acc (n = 2,376; chance 25%) | ARC-Challenge acc_norm (n = 1,172; chance 25%) |
|---|---:|---:|---:|---:|
| M0 | 39.1 ± 1.0 | 67.5 ± 2.2 | 58.4 ± 2.0 | 27.9 ± 2.6 |
| M1 | 31.1 ± 0.9<br>[31.0–31.3] | 60.0 ± 2.3<br>[59.6–60.5] | 40.9 ± 2.0<br>[40.3–41.5] | 23.6 ± 2.5<br>[22.8–24.1] |
| M2 | 35.7 ± 1.0<br>[35.7–35.7] | 65.5 ± 2.2<br>[65.3–65.8] | 53.4 ± 2.0<br>[52.9–54.0] | 26.3 ± 2.6<br>[25.0–27.2] |

Accuracy in %. ± = 2 standard errors of one run; brackets: range across the three seeds of M1 and M2.
<!-- /table:english_benchmarks -->

Task 33's wrapper adds per-question JSONL logging to the course `scripts/evaluate.py`; the course task definitions, dataset
revisions, model scoring and aggregate metrics are unchanged.

### Italian benchmark suite (Task 32)

<!-- table:italian_benchmarks -->
| Benchmark | Metric | n | Chance | M0 | M1 | M2 |
|---|---|---:|---:|---:|---:|---:|
| MultiBLiMP-ita | acc_norm | 2,999 | 50% | 55.5 ± 1.8 | 90.9 ± 1.1<br>[90.7–91.0] | 89.8 ± 1.1<br>[89.6–90.0] |
| ITA-Bench HellaSwag-ita | acc_norm | 9,998 | 25% | 28.9 ± 0.9 | 32.1 ± 0.9<br>[32.0–32.2] | 32.2 ± 0.9<br>[32.1–32.3] |
| ITA-Bench PIQA-ita | acc_norm | 1,713 | 50% | 52.7 ± 2.4 | 59.0 ± 2.4<br>[58.4–60.0] | 58.2 ± 2.4<br>[57.9–58.7] |
| Evalita FAQ, mean of prompts 1, 2, 5, 6 | acc | 401 | 25% | 25.7 | 26.2<br>[26.0–26.3] | 26.7<br>[26.6–26.7] |

Accuracy in %. ± = 2 standard errors of one run; brackets: range across the three seeds of M1 and M2.
<!-- /table:italian_benchmarks -->

Evalita FAQ prompt breakdown (the same 401 questions for each prompt):

<!-- table:evalita_faq -->
| Model | P1 acc | P2 acc | P5 acc | P6 acc | Unweighted mean acc |
|---|---:|---:|---:|---:|---:|
| M0 | 25.9 ± 4.4 | 25.4 ± 4.4 | 25.7 ± 4.4 | 25.7 ± 4.4 | 25.7 |
| M1 | 26.0 ± 4.4<br>[25.7–26.2] | 26.4 ± 4.4<br>[26.2–26.4] | 26.2 ± 4.4<br>[25.9–26.4] | 26.2 ± 4.4<br>[26.2–26.2] | 26.2 |
| M2 | 26.7 ± 4.4<br>[26.4–26.9] | 26.4 ± 4.4<br>[25.9–26.7] | 26.8 ± 4.4<br>[26.4–26.9] | 26.9 ± 4.4<br>[26.9–26.9] | 26.7 |
<!-- /table:evalita_faq -->

Evalita FAQ's four prompt formulations are repeated views of the same 401 questions, not 1,604 independent
samples; report each prompt's own standard error and the unweighted prompt mean without a pooled standard error. The official FAQ task uses full answer-text likelihoods with the selected prompt wording; it does not score A/B/C/D letter tokens. Task 33 separately measures English retention using the four course English benchmarks above.
See `planning/benchmarks.md` for dataset revisions, task versions, licences and the exact scoring definitions.

### Figures
- **F1** English CE vs Italian dev CE, each run's path through its in-run evaluations: `results/figures/final/F1_P3_tradeoff.png`.
- **F2** learning curves, Italian dev CE and English CE vs tokens, warmup and cooldown marked: `results/figures/final/F2_P1_P2_learning_curves.png`.
- **F3** training loss split into Italian and English batches: `results/figures/final/F3_P4_training_loss_by_language.png`.
- **F4** benchmark accuracy with chance lines and ±2 SE: `results/figures/final/F4_benchmarks.png`.

Made with `src/plot_runs.py` (F1–F3) and `src/plot_benchmarks.py` (F4), each figure saved with its CSV data (commands in the top-level README).

### T3: tokenizer statistics (measured; `results/tokenizer_stats.json`)

Italian dev split (4,258 documents) vs the frozen English validation set (5,808 documents); last document of each file excluded.

| Statistic | Italian | English |
|---|---:|---:|
| Tokens per byte | 0.3628 | 0.2142 |
| Tokens per character | 0.3675 | 0.2152 |
| Characters per token | 2.721 | 4.646 |
| Tokens per word | 2.319 | 1.322 |
| Word split rate (words of 2+ tokens) | 64.0% | 9.8% |
| Tokens per document (median) | 683 | 451 |

The English-trained tokenizer needs about 1.7× as many tokens per byte for Italian and splits two thirds of Italian words. Accented
letters (`è`, `à`) are two byte-level tokens each, and the pre-tokenizer has rules for English contractions (`'s`, `'ll`) but not
for Italian elision (*l'acqua*). This is why Italian and English are compared in bits per byte.

### T4: representative errors

<!-- table:T4 -->
| Model | Prompts | none | invented facts | repetition | off topic | grammar | English words | wrong-language words |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| M0 | Italian (6) | 0 | 0 | 2 | 0 | 1 | 3 | 4 |
| M0 | English (3) | 2 | 1 | 0 | 0 | 0 | 0 | 0 |
| M1 | Italian (18) | 6 | 6 | 1 | 5 | 0 | 0 | 1 |
| M1 | English (9) | 1 | 0 | 6 | 1 | 1 | 0 | 6 |
| M2 | Italian (18) | 3 | 8 | 2 | 3 | 2 | 0 | 0 |
| M2 | English (9) | 4 | 3 | 2 | 0 | 0 | 0 | 1 |

One output per prompt and run (6 Italian and 3 English prompts; M1 and M2 counted over three seeds), one label each from the frozen list in `prompts.json`; rule and per-output notes in `results/generations/labels.json`. Illustrations, not a measurement. All 63 outputs with their labels: `results/tables/generations_appendix.md`.

Representative outputs (start of the continuation):

- **M0 cannot continue in Italian and falls back to English** (m0, `it_science`, label: english_words): “un caso. Fine, but not much of that here. This is a nice example, and I would like to know how to make it …”
- **M1 forgets English: an English story switches to Italian** (m1_s1338, `en_story`, label: off_topic): “'s a young man, has been left behind. But it'll be very hard to know how she'll be again, and the next time she takes her place. Nel gioco di ruolo, dovrete scegliere l'equivalente di una …”
- **M1's English loops** (m1_s1337, `en_course`, label: repetition): “an apparent way in which the U.S. government’s secret Department of Defence, the U.S. Army, the U.S. Army Corps of Aeronautics and Water Patriots, and the U.S. Army Corps of Aeronautics and Water Patriots were being developed as part of …”
- **fluent Italian, invented facts: a sweet carbonara** (m1_s1339, `it_recipe`, label: invented_facts): “fiocchi di avena, zucchero di canna, acqua, succo e un pizzico di sale. La carbonara con zucchero di canna è una preparazione sfiziosa e leggera per …”
- **M2's English stays fluent and on topic** (m2_s1339, `en_story`, label: none): “had lived for almost 30 years with her husband was in trouble. In the village she was in danger of falling into a hole, and she …”
<!-- /table:T4 -->

## Interpretation

Owners: Vittorio

**What the ablation shows.** Mixing 20% English replay into the stage changes the trade-off sharply at a small Italian
price: M2's English CE is 0.788 ± 0.005 nats below M1's, while its Italian test CE is only 0.048 ± 0.001 above (T1). The
English benchmarks agree, with M2 4.6 to 12.5 points above M1 on HellaSwag, PIQA and ARC-Easy, whereas the Italian
benchmarks barely separate the two arms (MultiBLiMP-ita 90.9 vs 89.8, ITA-Bench HellaSwag-ita 32.1 vs 32.2). M1's English
rise was expected: the 0.3× pilot was already at 3.315 after 40M tokens, above the 3B model's 3.008.

**What it does not show.** Why replay helps. M2 also trains on 99.9M fewer Italian tokens than M1, so the English data
and lighter Italian training are confounded, as the proposal states. The run logs give only a descriptive hint: when M1
had read as many Italian tokens as M2 reads in total (update 2,450), its English CE on the first 128 sequences was 3.849,
far above M2's final 3.006, and its Italian dev CE was 2.087 against M2's 2.081. But M1 was then partway through its
learning-rate decay (at 79% of the peak rate), so this is not a controlled comparison; the next experiment below
would be.

**Effects against noise.** Every effect is far larger than both its ± 2 SE interval and the spread across seeds. The
largest seed spread is M1's English CE on all 2,441 sequences (3.804 to 3.824); the smallest effect, the Italian cost
of replay, is +0.048 ± 0.001 nats, with every seed pair between +0.047 and +0.048. The 2,313 English sequences not used to choose the
learning rate give the same results, so that choice did not bias them. The seeds only change the order of the Italian
documents (same starting weights, same replay slice), so their spread understates the variation that another data slice
or learning rate would bring.

**Other explanations.**

- *Learning rate:* the strongest lever. After 40M tokens, the pilots had English CE 4.034, 3.315 and 3.033 at 1×, 0.3×
  and 0.1× the original peak rate, against Italian dev CE 2.382, 2.546 and 2.857. How much English is lost depends on
  the rate, so every number here holds at 0.3× only.
- *Schedule:* the cooldown undoes part of the forgetting. From the first evaluation after the decay starts (update 2,300)
  to the end, English CE fell by 0.056 in both arms (M1 3.853 → 3.798, M2 3.062 → 3.006), while Italian dev CE kept
  improving (M1 2.102 → 2.035, M2 2.151 → 2.081). M2's English CE was above the 3B model's from 131–139M tokens on,
  peaked at 3.063 and came back to or below it only at update 3,000, 51 updates before the end.
- *Data and measurement:* no Italian test document is in training, but 79% of them come from websites that also are,
  which can make the Italian gain look larger than on unseen sources; it affects both arms, since M2 reads the first 80%
  of M1's Italian stream. The replay files were cleaned of every passage shared with the English validation set, so
  English retention is not a leak. Our evaluation reproduced M0's supplied English CE within 0.00007, and the
  per-sequence scorer matches the course evaluator within 0.0003.
- *Batch, precision and code:* identical in M1 and M2 (T2), so they cannot explain the difference between the arms.

**Representative failures.**

- *Language confusion:* M1 put Italian words into 6 of its 9 English generations, M2 into 1 (T4). In the clearest case
  an English story switches to Italian after two sentences (M1, seed 1338): the forgetting shows in behaviour, not only
  in CE.
- *Fluent but wrong:* both adapted models write fluent Italian that invents facts, such as a carbonara made with cane
  sugar (M1, seed 1339); invented facts are the most frequent label among M2's Italian outputs (8 of 18).
- *No gain where knowledge is needed:* Evalita FAQ stays at chance for every model (25.7% for M0, 26.2% and 26.7% for M1
  and M2; chance 25%), while grammatical acceptability (MultiBLiMP-ita) improves most, from 55.5% to 90.9% (M1).
- *Negative experiments:* at the original learning rate English CE passed the 3B model's after about 2.1M tokens (smoke
  run and 1× pilot); the first smoke run, without `--compile`, ran out of GPU memory; the first Italian benchmark run
  failed on two configuration errors and was run again after the fixes (ledger rows 10–12 and 29).

## Cost and limitations

Owners: Vittorio

- Total GPU-hours and cost, including failed pilots: about 22.2 GPU-hours and about 6.37 USD (estimate from hourly rates, storage not included; ledger footer; every run in T5). Inherited pretraining: 50B English tokens (not ours).
- Three seeds per configuration (1337, 1338, 1339): enough for a rough spread, not a precise one. The seeds only change
  the Italian document order and the replay slice is the same for every seed, so the spread does not include which
  English text is replayed or which Italian slice is used. Only one replay share (20%) was tried.
- Italian benchmarks are mostly translations of English tasks; scores near chance are expected for a 146M model.
- 78–79% of dev/test documents share a website with train data (whole documents never shared).
- One peak learning rate (0.3× the original), chosen on 40M-token pilots with their own short schedule: every
  conclusion holds at this rate only.
- M2 trains on 99.9M fewer Italian tokens than M1, so the effect of the English data is confounded with lighter Italian
  training (see Interpretation).
- English results are on the course's public validation set, a development measurement; no held-out English test set was
  used. The Italian test set was used once.
- Checks not done: the training data was not compared with the benchmark sets, and the 50-token overlap between the
  Italian test set and the Italian training tokens was not measured (`src/check_replay_overlap.py` can do it on a CPU).
- The generated samples are one per prompt and model: illustrations, not measurements.
- **Next experiment:** Italian-only training on the same 399.9M Italian tokens that M2 reads, with the same schedule
  shape and three seeds. Compared with M2 at equal Italian tokens, it would separate the effect of the English data from
  that of training on less Italian, the largest open question. At the measured speed it needs about 1.5 GPU-hours per
  seed, about 4.6 GPU-hours (about $1.30) in total.

### T5: run ledger summary

<!-- table:T5 -->
| What was run | Ledger rows | Tokens trained (IT / EN) | GPU-hours | Cost (USD) |
|---|---|---:|---:|---:|
| **M1**, Italian only (3 seeds) | L21–L23 | 1,499.6M / 0 | 5.76 | 1.63 |
| **M2**, 20% English replay (3 seeds) | L25–L27 | 1,199.8M / 299.8M | 5.76 | 1.63 |
| Development runs: smoke run at the original learning rate; learning-rate pilots 1×, 0.3× and 0.1×; seed check | L11–L14, L20 | 154.5M / 0 | 0.84 | 0.26 |
| Failed attempts: smoke run without `--compile` (out of memory at the first update); first Italian benchmark run (two configuration errors, fixed and run again) | L10, L29 (not timed: L29) | — | <0.02 | <0.01 |
| Evaluations: M0 checks and benchmarks; benchmarks and generations of every final model; final evaluation (test set, once); benchmarks on training snapshots | L7, L15, L19, L28, L30–L32 (not timed: L19, L28) | — | ~2.79 | ~0.79 |
| Setup and data preparation on the GPU machines: installs, checkpoint download, data rebuilds, cleaned replay files; one instance rented and stopped unused | L0a, L6, L8, L9, L18, L24 (not timed: L18, L24) | — | ~0.60 | ~0.25 |
| **Total: rented instance time, idle time included** | ledger totals | 2,853.9M / 299.8M | **~22.2** | **~6.37** |

GPU-hours: wall-clock hours of each job, from `metrics.jsonl` for training runs and from the ledger for the other rows (~ approximate, < at most). Cost: hours × the machine's hourly price ($0.323 for the first GPU, $0.282 for the second); storage and bandwidth not included. The rows count only jobs with a logged time, about 15.8 GPU-hours and 4.56 USD. The total is the rented time from the ledger, so it also covers the rows not timed on their own (L18, L19, L24, L28, L29) and the idle time between stages; on the first GPU several jobs ran in parallel, so their hours overlap. Every completed training run has a single start event in its `metrics.jsonl`: none was interrupted or resumed. Not included: the 50B-token English pretraining of M0 (done by the course) and CPU work on our laptops (Italian data build, overlap checks).
<!-- /table:T5 -->

## Artifact index and references

Owners:

- Code: `VariABleS_TrackF/src/`; tests: `VariABleS_TrackF/tests/`; data provenance: `VariABleS_TrackF/results/italian_v1/`;
  tokenizer statistics: `VariABleS_TrackF/results/tokenizer_stats.json`; ledger: `VariABleS_TrackF/submission/EXPERIMENT_LEDGER.md`.
- Result metadata in the course format (`templates/result.json`), one object per final run: `VariABleS_TrackF/submission/result.json`, generated by `src/make_result_json.py`.
- Runs, evaluations, checkpoints with SHA256: [TODO #56, #57].

References

- Penedo et al. (2025). *FineWeb2: One Pipeline to Scale Them All: Adapting Pre-Training Data Processing to Every Language.* arXiv:2506.20920.
- Ibrahim et al. (2024). *Simple and Scalable Strategies to Continually Pre-train Large Language Models.* arXiv:2403.08763. [TODO: check title]
- Rust et al. (2021). *How Good is Your Tokenizer? On the Monolingual Performance of Multilingual Language Models.* ACL 2021.
- Magnini et al. (2025). *Evalita-LLM: Benchmarking Large Language Models on Italian.* arXiv:2502.02289.
- EleutherAI lm-evaluation-harness, commit `d6de81643928d653435c431bae19945d41d32520` (course-pinned).
- MiniPLE challenge course repository, commit `99aa2da`.
- MultiBLiMP (`jumelet/multiblimp`); ITA-Bench HellaSwag (`sapienzanlp/hellaswag_italian`) and PIQA (`sapienzanlp/piqa_italian`); Evalita FAQ (`evalitahf/faq`). Exact dataset revisions, task YAMLs and the official FAQ prompt selection are documented in `planning/benchmarks.md`.

## Acknowledgement of AI use

Owners: Vittorio

[TODO #61: summary of `AI_USE_LOG.md` in the wording the course's AI guideline requires (#5).]
