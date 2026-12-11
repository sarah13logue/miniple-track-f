<!--
SLIDE OUTLINE (rough draft). One "##" heading = one slide. Turn it into real slides at the end (task 58), in whatever tool the
group picks; until the results exist, keeping the content here is faster to edit together and is versioned.

How to work on this file (everyone):
- Put your first name on the "Owners:" line of the slides you will build and present. Several names per slide are fine.
- Placeholders look like [TODO #NN: ...], NN = task in planning/TASKS.md. Every number must also appear in REPORT.md.
- The course asks the demo to: explain the hypothesis, show one reproducible evaluation, discuss one meaningful failure case,
  with fixed, disclosed prompts and settings.
- Presentation: 17 Dec 2026, 16:00. Talk length: about 8 minutes (course announcement, 8 Dec). The rough plan below was written for ~10 minutes; cut slides 6 and 9 first.
-->

## 1. Title

Owners:

- Teaching a small English model Italian: what does it gain, what does it forget?
- Team VariABleS: [TODO #61: names]. MiniPLE challenge, Track F.

Notes: one sentence on what MiniPLE is (146M-parameter model, trained on 50B English tokens, supplied by the course).

## 2. Question and hypothesis

Owners:

- Continue training the 50B English model on Italian web text.
- Hypothesis: [TODO #37]. Italian CE falls fast; English CE rises; mixing in English "replay" limits the rise.
- Three models: M0 (unchanged), M1 (Italian only), M2 (Italian + English replay, same total tokens).

## 3. Why Italian is expensive for this tokenizer (T3, measured)

Owners:Bozhidar

| | Italian | English |
|---|---:|---:|
| Tokens per byte | 0.363 | 0.214 |
| Tokens per word | 2.32 | 1.32 |
| Words split into 2+ tokens | 64% | 10% |

- `è`, `à` = two tokens each; no rule for *l'acqua*.
- So we compare languages in **bits per byte**, not raw CE.

## 4. Data and setup

Owners:

- FineWeb-2 Italian, pinned revision; 700 random row groups across all crawl years; whole-document train/dev/test split.
- 831M train / 5M dev / 5M test tokens; 0 duplicates; no shared documents between splits.
- Fresh optimizer and re-warmed learning rate (not a resume). Budget: [TODO #41] tokens per run, one RTX 3090.

## 5. Main result (T1)

Owners: Vittorio

[TODO #52: T1 with Italian test CE / bits per byte, English CE / bits per byte, Δ vs M0, GPU-hours.]

## 6. The trade-off (F1) and learning curves (F2)

Owners:Bozhidar

[TODO #50: F1 English CE vs Italian dev CE with paths through snapshots; F2 curves, warmup and cooldown marked.]

## 7. Benchmarks (F4)

Owners:Bozhidar

[TODO #51: English and Italian benchmark bars, chance line, error bars (state ±1 SE or 95% CI).]

## 8. Demo: one reproducible evaluation

Owners:

- Command: [TODO #59: one evaluation command and its expected output, run live or recorded].

## 9. One failure case (T4)

Owners: Vittorio

[TODO #49: one generation from `prompts.json` (fixed prompt, settings and seed) showing a typical error, M0 vs M1 vs M2.]

## 10. What we can and cannot claim

Owners: Vittorio

[TODO #53: supported conclusion; limitations (one seed, near-chance benchmarks, translated tasks); total cost [TODO #57]; next experiment.]
