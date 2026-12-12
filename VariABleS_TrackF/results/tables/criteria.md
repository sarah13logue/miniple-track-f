| Criterion | Threshold | Value | Value on the 2,313 English sequences not used to choose the learning rate | Result |
|---|---|---:|---:|---|
| M1 vs M0: lower Italian test CE (2,441 sequences) | more than 2 paired SE; every seed lower | -2.178 (SE 0.007) | — | pass |
| M1 vs M0: higher English CE (all 2,441 sequences) | more than 2 paired SE; every seed higher | +0.993 (SE 0.003) | +0.993 (SE 0.004) | pass |
| M2 vs M1: lower English CE, seed means | more than 2 paired SE | -0.788 (SE 0.002) | -0.788 (SE 0.002) | pass |
| M2 vs M1: lower English CE in each seed pair | more than 2 paired SE | 3 of 3 seed pairs | 3 of 3 seed pairs | pass |
| Share of M1's English rise that M2 keeps | ≤ 0.75 | 0.206 (95% CI 0.204–0.209) | 0.206 (95% CI 0.204–0.209) | pass |
| Share of M1's Italian gain that M2 keeps | ≥ 0.9 | 0.978 (95% CI 0.978–0.979) | — | pass |

Overall hypothesis (M1 vs M0) supported: yes. Replay hypothesis (M2 vs M1) supported: yes (also on the 2,313 sequences). Italian rows use the whole test set, which no decision used. SE: paired standard error over sequences, after averaging the seeds per sequence; ratio intervals: paired bootstrap (10,000 draws). Per-seed values: `results/statistics/ce_scorecard.md`.
