# Results plan: plots, tables and pitfalls for the final report

Agreed plan for tasks 50–53 (plots, tables, statistics, interpretation) and 59 (demo). Added 10 Dec (Sarah).
Data sources: in-run curves from each run's `metrics.jsonl`; final numbers from `eval_ce.py`, `evaluate_loss.py` and the
benchmark evaluators. Every plot is saved with its underlying data (CSV or JSON) next to it.

## Plots

| # | Plot | Why it matters | Must include |
|---|---|---|---|
| P1 | Italian dev CE vs consumed tokens | required by the course; the adaptation curve | all 6 runs as thin lines plus each arm's mean, M0 as the starting point, markers at update 153 (end of warmup) and 2,289 (start of cooldown) |
| P2 | English validation CE vs consumed tokens (course protocol) | how forgetting unfolds, central to Track F | as P1, plus the 3.008 line and M0's 2.800; expect a rise at peak LR and some recovery in cooldown, and point it out |
| P3 | Italian CE vs English CE (trade-off) | the best single picture of Italian quality vs forgetting | one point per final run plus M0; optionally the three pilots (labelled: 40M tokens, different schedule) and each run's path over training |
| P4 | M2 training loss split by data type | the course asks for training objectives split by type | separate curves for the loss on English and on Italian micro-batches (`loss_english`, `loss_italian`) |
| P5 | Pilot learning-rate sweep (L12–L14) | justifies 0.3× | Italian dev vs English at 40M tokens for 1×, 0.3×, 0.1×; a small table works too |
| P6 (optional) | M2's Italian dev CE against Italian tokens seen, over M1's | a descriptive look at the confound | caveat: at equal Italian tokens the two runs are at different points of the LR schedule |

## Tables

- **Main results:** M0, M1, M2: Italian test CE and bits per byte; English CE under both protocols (128 sequences and
  2,441). Mean and each seed's value; approximate 95% intervals for the differences from M0 and for M2 − M1.
- **Replay criteria scorecard:** one row per condition: value, threshold, pass/fail; the three per-seed-pair differences
  and the robustness check on the 2,313 sequences not used for the LR choice.
- **Benchmarks:** Italian (Evalita by prompt 1, 2, 5, 6) and English, each with n, standard error and chance level.
- **Tokenizer statistics (T3):** tokens per byte and share of words split into several tokens, both languages.
- **Compute accounting:** every run, including the failed L10, the pilots, the seed check and the evaluations, with
  GPU-hours, cost and the total.
- **Data manifest:** sources, revisions, document and token counts, splits, replay source.
- **Generation samples (appendix):** 9 prompts × 7 models, with error labels.

## Pitfalls

### Evaluation
- Label every English number with its protocol: 128 sequences (the only one comparable with 3.008) or 2,441 (the
  replay test).
- The last in-run point will not equal the final number (first 128 sequences vs the full sets): say so in the caption.
- Bits per byte use the UTF-8 bytes of each sequence, the same way for every model (`eval_ce.py` sums each token's
  bytes from the byte-level tokenizer, which equals the UTF-8 bytes of the decoded text; accented letters count 2).
- Score the final checkpoint (update 3,051), never the best one on dev: that would break the no-early-stopping rule.
- `test.bin` stays untouched until the end; a forced re-score after seeing results goes in the Change Log.
- Run the `eval_ce.py` check on M0 first (task 64).

### Making sure the runs are what we claim
- Evidence that each seed's Italian order differs (first document IDs per seed) and that M1 and M2 with the same seed
  share the Italian stream (hash of the first 399,933,440 tokens): task 70.
- Take consumed tokens (499,875,840) and M2's English micro-batches (2,440) from the run logs, not from the plan.
- Keep pilot numbers separate: 40M tokens on a compressed schedule; separate axes or clear labels.

### Statistics
- A paired standard error is the standard error of the per-sequence differences, not a combination of two separate SEs.
- Average over seeds per sequence first, then pair (as the proposal states).
- The bootstrap resamples the same sequence indices for every model.
- Report the spread across seeds next to every interval; ± 2 SE does not cover seed variation.
- Never move the 75% / 90% thresholds; a narrow miss is reported as a miss.
- Report every benchmark, including near-chance ones; "no difference" does not mean "nothing learned".

### Interpretation
- Do not claim replay works because of the English data: the design cannot separate it from M2 seeing less Italian.
  P6 may hint, as description only.
- Expect English above 3.008 (the 0.3× pilot was at 3.315 after 40M tokens); frame it up front.
- Use the update-2,289 snapshot and the final checkpoint to show how much English recovers during cooldown.
- Every conclusion holds only at 0.3× peak LR: repeat it in the discussion, not only under Risks.

### Failure analysis (the course asks for it)
- What failed: L10 out of memory without `--compile`; the full LR wiped out English; letter-choice Evalita variants sit
  at chance.
- Demo failure case: the paired Italian/English prompts; look for language confusion (M1 answering an English prompt in
  Italian, or mixing the two), which ties back to forgetting.
