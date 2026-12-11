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

Owners:

- **Track and starting condition:** Track F (build an Italian model), continued pretraining of the supplied 50B-token English
  MiniPLE checkpoint (146,496,016 parameters).
- **Question:** how much Italian ability does a short continued-pretraining stage on Italian web text buy, and how much English
  ability does it cost? Does mixing English "replay" data into the stage reduce the English loss at a given total token budget?
- **Hypothesis:** [TODO #37: final wording from the proposal]. Expected direction: Italian held-out CE falls quickly; English CE rises;
  replay (M2) limits the English rise at a small Italian cost.
- **Strongest supported conclusion:** [TODO #53]
- **Primary target met?** [TODO #53: define in the proposal (#37), then answer yes/no here]

## Method

Owners:Bozhidar

### Models compared

| Model | What it is | Role |
|---|---|---|
| M0 | Supplied 50B English checkpoint, unchanged | control (evaluated only) |
| M1 | M0 + continued pretraining on Italian only | main treatment |
| M2 | M0 + same total token budget as M1, part Italian, part English replay ([TODO #28/#37: share]) | replay ablation |

M1 and M2 use the same total budget ([TODO #41: tokens]), so neither is "trained longer"; M2 sees fewer Italian tokens.

### Training stage

A new training stage, not a resume: only the model weights of M0 are loaded; the optimizer (Muon for hidden matrices, AdamW for
embeddings and norms), the learning-rate schedule and the data order start fresh. The 50B run ended with its learning rate decayed
to zero, so the stage re-warms it: warmup [TODO #40], stable phase, linear decay to zero (warmup-stable-decay schedule).
Peak learning rates [TODO #40: chosen in the pilots]. Batch 20 × 4 accumulation × 2,048 tokens = 163,840 tokens per update.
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

[TODO #28: files, offsets and share from the course's prepared 3B corpus; check of no overlap with the frozen English validation.]

### Evaluation

- **Italian held-out CE** (primary): full-vocabulary next-token cross-entropy on the Italian dev split during training (128 × 2,048
  tokens, the same protocol as the course's English validation); the test split is used once at the end [TODO #45].
- **English CE** on the frozen course validation set (unchanged).
- Italian and English are compared only in **bits per byte**, because the tokenizer splits Italian into more pieces (see T3).
- **English benchmarks:** HellaSwag (acc_norm), PIQA (acc), ARC-Easy (acc), ARC-Challenge (acc_norm), full sets, zero-shot,
  course-pinned harness.
- **Four-family Italian benchmark suite (Task 31 group confirmation pending):** MultiBLiMP-ita, ITA-Bench HellaSwag-ita,
  ITA-Bench PIQA-ita, and Evalita FAQ Italian prompts 1, 2, 5 and 6.
  Evalita FAQ uses the course-pinned official prompts 1, 2, 5 and 6; their task configs score full answer-text continuations
  with `acc`, not A/B/C/D label tokens. Each prompt uses the same 401 questions; report prompt-level scores and their unweighted
  mean, not a pooled n. See `planning/benchmarks.md` and `src/eval_italian_benchmarks.py`.
- **Generations** from fixed prompts ([TODO #35: `prompts.json`]) to label typical errors.

## Reproduction

Owners:Bozhidar

```bash
git clone --recurse-submodules https://github.com/sarah13logue/miniple-track-f.git && cd miniple-track-f
python VariABleS_TrackF/src/download_italian.py --out-dir VariABleS_TrackF/data/fineweb2_ita_slice_v1
python VariABleS_TrackF/src/build_italian.py --slice-dir VariABleS_TrackF/data/fineweb2_ita_slice_v1 --out-dir VariABleS_TrackF/data/italian_v1
python VariABleS_TrackF/src/tokenizer_stats.py --out VariABleS_TrackF/results/tokenizer_stats.json
# [TODO #42/#43: exact training commands for M1 and M2]
# Task 32: four-family Italian suite (MultiBLiMP-ita, ITA-Bench HellaSwag/PIQA-ita, Evalita FAQ)
python VariABleS_TrackF/src/eval_italian_benchmarks.py --checkpoint <checkpoint.pt> --data-dir <course-validation-dir> --out VariABleS_TrackF/results/italian_benchmarks/m0.json
# Task 33: course English retention benchmarks with per-question logs (scoring unchanged)
python VariABleS_TrackF/src/eval_english_benchmarks.py --checkpoint <checkpoint.pt> --data-dir <course-validation-dir> --out VariABleS_TrackF/results/english_benchmarks/m0.json
# Repeat both commands with M1 and M2 checkpoints and distinct output filenames.
```

- Environment: [TODO #13: GPU, driver, CUDA, Python, PyTorch, FlashAttention, Liger versions from the ledger].
- Checkpoint hashes: M0 [TODO #14]; M1, M2 [TODO #56].
- Correctness checks: CPU tests (`python -m unittest discover -s VariABleS_TrackF/tests`); step-0 evaluation equals M0's own CE
  [TODO #39]; M0 English CE reproduced as [TODO #15] vs the supplied 2.799718.

## Results

Owners: Vittorio

### T1: main results

| Model | Training tokens (IT / EN) | Italian test CE | Italian bits/byte | English CE | English bits/byte | ΔCE vs M0 (IT / EN) | GPU-hours |
|---|---:|---:|---:|---:|---:|---:|---:|
| M0 (supplied) | 0 / 0 (inherits 50B EN) | [TODO #45] | [TODO #45] | [TODO #15] (supplied: 2.799718) | [TODO #46] | — | 0 |
| M1 | [TODO #42] | [TODO #45] | [TODO #45] | [TODO #46] | [TODO #46] | [TODO #52] | [TODO #42] |
| M2 | [TODO #43] | [TODO #45] | [TODO #45] | [TODO #46] | [TODO #46] | [TODO #52] | [TODO #43] |

### English retention benchmarks (Task 33; course scoring unchanged)

| Model | HellaSwag acc_norm | PIQA acc | ARC-Easy acc | ARC-Challenge acc_norm |
|---|---:|---:|---:|---:|
| M0 | 39.07% (n=10,042) | 67.52% (n=1,838) | 58.38% (n=2,376) | 27.90% (n=1,172) |
| M1 | [TODO #47] | | | |
| M2 | [TODO #47] | | | |

Task 33's wrapper adds per-question JSONL logging to the course `scripts/evaluate.py`; the course task definitions, dataset
revisions, model scoring and aggregate metrics are unchanged.

### Italian benchmark suite (Task 32)

| Family / task | Primary metric | Secondary metric | n | Chance | M0 | M1 | M2 |
|---|---|---|---:|---:|---:|---:|---:|
| MultiBLiMP-ita | acc_norm | acc | 2,999 | 50% | [TODO #36] | [TODO #48] | [TODO #48] |
| ITA-Bench HellaSwag-ita | acc_norm | acc | 9,998 | 25% | [TODO #36] | [TODO #48] | [TODO #48] |
| ITA-Bench PIQA-ita | acc_norm | acc | 1,713 | 50% | [TODO #36] | [TODO #48] | [TODO #48] |
| Evalita FAQ prompt 1 | acc | — | 401 | 25% | [TODO #36] | [TODO #48] | [TODO #48] |
| Evalita FAQ prompt 2 | acc | — | 401 | 25% | [TODO #36] | [TODO #48] | [TODO #48] |
| Evalita FAQ prompt 5 | acc | — | 401 | 25% | [TODO #36] | [TODO #48] | [TODO #48] |
| Evalita FAQ prompt 6 | acc | — | 401 | 25% | [TODO #36] | [TODO #48] | [TODO #48] |

Evalita FAQ prompt breakdown (the same 401 questions for each prompt):

| Model | P1 acc | P2 acc | P5 acc | P6 acc | Unweighted mean acc |
|---|---:|---:|---:|---:|---:|
| M0 | [TODO #36] | [TODO #36] | [TODO #36] | [TODO #36] | [TODO #36] |
| M1 | [TODO #48] | [TODO #48] | [TODO #48] | [TODO #48] | [TODO #48] |
| M2 | [TODO #48] | [TODO #48] | [TODO #48] | [TODO #48] | [TODO #48] |

Evalita FAQ's four prompt formulations are repeated views of the same 401 questions, not 1,604 independent
samples; report each prompt's own standard error and the unweighted prompt mean without a pooled standard error. The official FAQ task uses full answer-text likelihoods with the selected prompt wording; it does not score A/B/C/D letter tokens. Task 33 separately measures English retention using the four course English benchmarks above.
See `planning/benchmarks.md` for dataset revisions, task versions, licences and the exact scoring definitions.

### Figures

- **F1** English CE vs Italian dev CE, with each run's path through its snapshots [TODO #50].
- **F2** learning curves: Italian dev CE and English CE vs adaptation tokens, warmup and cooldown marked [TODO #50].
- **F3** training objective split into Italian and English batches [TODO #50].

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

[TODO #49: generations from `prompts.json` for M0/M1/M2, each error labelled: English words, grammar, repetition, invented facts.]

## Interpretation

Owners: Vittorio

[TODO #53: what the evidence supports and what it does not. Size of the effects relative to evaluation noise. Could the learning
rate, the data slice, or the single seed explain the result? One representative failure case.]

## Cost and limitations

Owners: Vittorio

- Total GPU-hours and cost, including failed pilots: about 22.2 GPU-hours and about 6.37 USD (estimate from hourly rates, storage not included; ledger footer). Inherited pretraining: 50B English tokens (not ours).
- Three seeds per configuration (1337, 1338, 1339): enough for a rough spread, not a precise one. Only one replay share (20%) was tried.
- Italian benchmarks are mostly translations of English tasks; scores near chance are expected for a 146M model.
- 78–79% of dev/test documents share a website with train data (whole documents never shared).
- [TODO #53: further limitations; one next experiment that would resolve the largest uncertainty.]

## Artifact index and references

Owners:

- Code: `VariABleS_TrackF/src/`; tests: `VariABleS_TrackF/tests/`; data provenance: `VariABleS_TrackF/results/italian_v1/`;
  tokenizer statistics: `VariABleS_TrackF/results/tokenizer_stats.json`; ledger: `VariABleS_TrackF/submission/EXPERIMENT_LEDGER.md`.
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
