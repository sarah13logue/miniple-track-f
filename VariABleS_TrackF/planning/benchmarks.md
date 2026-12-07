# Italian benchmarks (task 31)

Researched 7 Dec 2026 (Sarah + AI) against the **course-pinned** lm-evaluation-harness, commit
`d6de81643928d653435c431bae19945d41d32520` (`miniple-challenge_original/requirements-eval.txt`). Task configs were read at that
commit; dataset sizes, licences and revisions come from the Hugging Face Hub on 7 Dec. No model was run yet.

## What can run at all

The course wrapper `MiniPLEHarness` (`miniple-challenge_original/scripts/evaluate.py`) only supports likelihood scoring
(`multiple_choice` and `loglikelihood` tasks); generation tasks raise `NotImplementedError`. So an Italian evaluator can reuse that
wrapper unchanged, pinning each dataset revision the same way the course does for its English tasks (`dataset_kwargs.revision`).

## Candidates

| Harness task | Source | Italian text | Split, n | Metric | Chance | Licence | Revision |
|---|---|---|---|---|---|---|---|
| `hellaswag_it` | Okapi `alexandrainst/m_hellaswag` | machine-translated HellaSwag | val, 9,193 | acc_norm | 25% | CC-BY-NC-4.0 | `9d31dc98` |
| `arc_it` | Okapi `alexandrainst/m_arc` | machine-translated ARC-Challenge | test, 1,169 | acc_norm | 25% | CC-BY-NC-4.0 | `69b0991e` |
| `xcopa_it` | `cambridgeltl/xcopa` | human-translated COPA | test, 500 | acc | 50% | CC-BY-4.0 | `042f7895` |
| `lambada_openai_mt_it` | `EleutherAI/lambada_openai` | machine-translated LAMBADA | test, 5,153 | acc, perplexity | ~0% | MIT | `900124bf` |
| `global_piqa_parallel_cloze_ita_latn` | `mrlbenchmarks/global-piqa-parallel` | written by native speakers | test, 103 | acc_norm | 25% | CC-BY-SA-4.0 | `30377478` |
| `belebele_ita_Latn` | `facebook/belebele` | human-translated | test, 900 | acc | 25% | CC-BY-SA-4.0 | `c8e56b6f` |
| `evalita-mp_faq_prompt-1..6` | `evalitahf/faq` (Evalita-LLM) | **native Italian** | test_1, 401 × 6 prompts | acc | 25% | CC-BY-NC-SA-4.0 | `c78458ff` |
| other `evalita-mp_*` (te, sa, wic, hs, at) | Evalita-LLM | native Italian | various | acc / F1 | 50% or label-based | various | — |

None of these datasets is gated. Full revision SHAs are recorded in the evaluator once written (task 32).

## Recommended fixed set (to confirm)

1. **`hellaswag_it`** (acc_norm): the Italian twin of our English HellaSwag, the English benchmark where M0 is furthest above
   chance (39.23%). Gives a like-for-like before/after in both languages. n = 9,193, so SE ≈ 0.5 points.
2. **`xcopa_it`** (acc): human translation, a different task type (cause/effect). n = 500, SE ≈ 2.2 points.
3. **`lambada_openai_mt_it`** (perplexity, acc): a graded likelihood signal that still moves when accuracies sit near chance.
4. **`evalita-mp_faq`**, prompts 1–6 averaged (acc): the one **native-Italian** task that suits a likelihood-scored base model
   (pick the right answer text out of 4). Covers our rule that translated benchmarks alone are not enough. n = 401 per prompt.

Dropped, with the reason:

- `arc_it`: M0 already scores 27.65% on English ARC-Challenge (chance 25%), so its Italian twin can only show noise.
- `belebele_ita_Latn`: answers are scored as letters A–D, a format that models of this size answer at chance.
- `global_piqa_..._ita_latn`: n = 103, SE ≈ 4–5 points, too noisy to see the changes we expect.
- Other Evalita tasks: yes/no or label classification (entailment, sentiment, hate speech, word sense) and medical admission
  tests; a 146M base model is expected at chance there. Report them only if time is left, as an honest "at chance" line.
- Global-MMLU / Okapi MMLU / INCLUDE: knowledge tests; the course does not even report English MMLU for these models.

Notes for the report: three of the four are translations, so they mostly test Italian *surface* ability on English-origin
content; Evalita FAQ is the cultural check. Near-chance results are expected for some; report them with n, SE and chance level.

## Consequence for task 32

No separate evaluator is needed: a short wrapper can import `MiniPLEHarness` from the course script and run these tasks with
pinned revisions, zero-shot, with the same seeds as `scripts/evaluate.py`. Task 33 (per-question English results) can be dropped:
SE from totals (√(p(1−p)/n)) is all the planned tables use.
