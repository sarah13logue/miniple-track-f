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

---

## Review and revised proposal (8 Dec, Bozhidar + AI)

Re-checked the 7 Dec proposal against the same pinned harness (`d6de816`) and the ITA-Bench repo (Sapienza NLP,
commit `c1d077f`). The approach above is sound: likelihood-only, answers scored as text, near-chance tasks dropped. Four
changes are proposed, plus one correction. **Group: accept or reject each line, then set `STATUS = "frozen"` in
`src/italian_suite.py`.**

**Correction: Evalita FAQ is not six equivalent prompts.** Prompts 1, 2, 5 and 6 score the answer *text*. Prompts 3
and 4 print the options and score the *letter* A–D (`doc_to_choice: ["A","B","C","D"]`), the format we dropped
Belebele for. Averaging all six would mix in two prompts we expect at chance. Proposal: headline = mean of prompts 1, 2,
5, 6 (`evalita_faq_answer_text`, with the min–max range across prompts). Run 3 and 4 anyway and report them on their own
line.

| # | Change | Why |
|---|---|---|
| 1 | **Add MultiBLiMP-ita** (`multiblimp_ita`, acc, chance 50%, n = 2,999, native) | Native Italian *grammar* (subject–verb agreement minimal pairs from Italian treebanks), scored by comparing the two sentences' likelihoods: exactly what a base model can do. Large n (SE ≈ 0.9 points), and the skill that should move most during Italian training. |
| 2 | **Add the ITA-Bench Italian twins of PIQA and ARC-Easy** (`itabench_piqa_it-it` acc, `itabench_arc_easy_it-it` acc) | M0 is well above chance on both in English (67.5%, 58.4%), so their Italian twins can show real gains; Okapi only has ARC-*Challenge*, which we rightly dropped. Gives a before/after pair for 3 of our 4 English tasks. |
| 3 | **HellaSwag-it: ITA-Bench version instead of Okapi** (`itabench_hellaswag_it-it`, acc_norm) | Same task. ITA-Bench (Sapienza NLP; used to evaluate their Minerva models) ships each item in English too (`*_en-en`), so we can measure the Italian–English gap on *identical* questions. Okapi stays runnable (`--suite first_draft_7dec`) if the group prefers it. |
| 4 | **Optional: the `en-en` twins** (`--suite proposed+paired`) | Turns "Italian vs English" into a paired comparison on the same items. About 3 extra minutes per model. Official English retention stays on the course's `scripts/evaluate.py`. |
| = | Keep `xcopa_it` and `lambada_openai_mt_it` (perplexity headline, acc secondary) | Unchanged from 7 Dec. |
| = | Keep dropped: ARC-Challenge, Belebele, MMLU-type, other Evalita tasks, Global-PIQA (n ≈ 100) | Agree with the reasons above. |

Revised set (`--suite proposed`, 12 lm-eval tasks, one run per model; estimated 10–15 min on the 3090, to be measured):

| Task | Metric | Chance | Source | English twin |
|---|---|---:|---|---|
| `itabench_hellaswag_it-it` | acc_norm | 25% | machine-translated | HellaSwag |
| `itabench_piqa_it-it` | acc | 50% | machine-translated | PIQA |
| `itabench_arc_easy_it-it` | acc | ≈25% | machine-translated | ARC-Easy |
| `xcopa_it` | acc | 50% | human-translated | — |
| `multiblimp_ita` | acc | 50% | native | — |
| `evalita_faq_answer_text` (mean of prompts 1, 2, 5, 6) | acc | 25% | native | — |
| `evalita-mp_faq_prompt-3`, `-4` (letter format) | acc | 25% | native | — (reported separately) |
| `lambada_openai_mt_it` | perplexity (↓) | — | machine-translated | — |

To check in the first GPU pilot (`--limit 20 --update-lock`; numbers not reportable):
- Every dataset loads with the pinned `datasets==5.0.1`. `cambridgeltl/xcopa` and `EleutherAI/lambada_openai` were
  script-based datasets in the past. The evaluator records a failure and continues, so we drop the task and say so.
- The licences that `--update-lock` writes into `src/italian_benchmarks.lock.json`. The ITA-Bench datasets' licences
  were not checked yet (the Hub was not reachable from the session that wrote this).
- `truncated_requests` is 0 for every task.

Implementation: `src/eval_italian.py` (task 32), task list in `src/italian_suite.py`, ITA-Bench files vendored unchanged
in `src/eval_tasks/itabench/` (see its `SOURCE.md`; a shim in `src/eval_tasks/registered/` works around the pinned
harness not importing `../utils`), CPU tests in `tests/test_eval_italian.py`.

Sources: ITA-Bench, Moroni et al., CLiC-it 2024, https://aclanthology.org/2024.clicit-1.67/ · MultiBLiMP 1.0, Jumelet
et al., https://arxiv.org/abs/2504.02768 · Minerva-350M Italian scores (MMLU-it 0.254, i.e. chance, after 35B Italian
tokens), https://huggingface.co/datasets/mii-llm/results.
