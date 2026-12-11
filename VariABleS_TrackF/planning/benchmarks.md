# Italian and English benchmark plan (Tasks 31–33)

**Status (9 Dec 2026): selected implementation; Task 31 still needs group confirmation.** Task 32 is the Italian suite only. Task 33 is the separate English-retention suite defined by the course. Do not add English counterparts of the Italian datasets to Task 32.

## Task 32 — selected Italian benchmark suite

| Family | Exact task | Dataset / split | Expected n | Primary metric | Also report | Chance |
|---|---|---|---:|---|---|---:|
| MultiBLiMP Italian | `multiblimp_ita` | `jumelet/multiblimp`, config `ita`, split `train` | 2,999 | `acc_norm` | `acc` | 50% |
| HellaSwag (ITA-Bench Italian) | `itabench_hellaswag_it-it` | `sapienzanlp/hellaswag_italian`, config `all`, split `validation` | 9,998 | `acc_norm` | `acc` | 25% |
| PIQA (ITA-Bench Italian) | `itabench_piqa_it-it` | `sapienzanlp/piqa_italian`, default config, split `validation` | 1,713 | `acc_norm` | `acc` | 50% |
| Evalita FAQ prompt 1 | `evalita-mp_faq_prompt-1` | `evalitahf/faq`, split `test_1` | 401 | `acc` | — | 25% |
| Evalita FAQ prompt 2 | `evalita-mp_faq_prompt-2` | same | 401 | `acc` | — | 25% |
| Evalita FAQ prompt 5 | `evalita-mp_faq_prompt-5` | same | 401 | `acc` | — | 25% |
| Evalita FAQ prompt 6 | `evalita-mp_faq_prompt-6` | same | 401 | `acc` | — | 25% |

### Metric interpretation

- **MultiBLiMP-ita:** choose the grammatical sentence over its minimally different ungrammatical pair. The course-pinned task reports `acc` and byte-normalized `acc_norm`; use `acc_norm` as primary. There are two candidates, so chance is 50%.
- **ITA-Bench HellaSwag:** four-way continuation selection. Report raw `acc` and byte-normalized `acc_norm`; use `acc_norm` as primary. Chance is 25%.
- **ITA-Bench PIQA:** two-way physical-commonsense selection. Report `acc` and `acc_norm`; use `acc_norm` as primary. Chance is 50%.
- **Evalita FAQ:** four answer-text choices; official metric `acc`; chance is 25%. Evaluate prompts 1, 2, 5 and 6 separately, then report their unweighted mean. All four variants use the same 401 questions. Do not pool them as 1,604 independent examples or calculate a pooled standard error. Report each prompt's standard error separately.

### Evalita FAQ prompt/scoring detail

Use the course-pinned official tasks `evalita-mp_faq_prompt-1`, `-2`, `-5` and `-6` unchanged. The prompt text asks the question (with a short instruction in variants 2 and 6) but does not print the options. Each selected task overrides the common FAQ template's default `doc_to_choice` and sets it to the four full answer texts in dataset fields A–D; `doc_to_target` returns the correct answer text. Therefore the model is scored on answer-text likelihoods, **not** on emitting A/B/C/D label tokens. Keep the official `acc` metric. No local FAQ YAML or scoring adaptation is needed.

## Task 33 — English retention evaluation

Task 33 wraps the course's original `miniple-challenge_original/scripts/evaluate.py` and saves per-question rows without changing its model, task YAMLs, dataset revisions, seeds, or scoring.

| Course task | Primary course metric | Chance | Existing M0 reference |
|---|---|---:|---:|
| HellaSwag | `acc_norm` | 25% | 39.07% |
| PIQA | `acc` | 50% | 67.52% |
| ARC-Easy | `acc` | depends on question (4/5 choices) | 58.38% |
| ARC-Challenge | `acc_norm` | depends on question (4/5 choices) | 27.90% |

These are the four English control tasks required by Task 33. They are separate from the Italian ITA-Bench tasks in Task 32; do not merge the two HellaSwag/PIQA score sets. The wrapper preserves the per-question metric fields returned by the course harness and does not recalculate them.

## Dataset, task-code and harness pins

Short Hugging Face revision prefixes are resolved to one unique full commit SHA before evaluation; the full SHA is written to the run JSON and passed to the dataset loader. If a prefix is not unique, evaluation stops rather than silently selecting a new version.

| Source | Dataset / code | Pin | Split and notes |
|---|---|---|---|
| MultiBLiMP | `jumelet/multiblimp` | dataset commit prefix `de923ef` | built-in course-pinned `multiblimp_ita`; `test_split` is named `train` in the YAML |
| ITA-Bench HellaSwag | `sapienzanlp/hellaswag_italian` | dataset commit `3677daa0f839db629f3f28fd59042970f6f6687c` | config `all`, validation; 9,998 Italian items (validation rows at this commit, counted 11 Dec); MIT dataset licence |
| ITA-Bench PIQA | `sapienzanlp/piqa_italian` | dataset commit prefix `6751d4e` | default config, validation; 1,713 Italian items (validation rows at this commit, counted 11 Dec); AFL-3.0 dataset licence |
| Evalita FAQ | `evalitahf/faq` | dataset commit `c78458ff3e660c06db8175550183cbe3febc39ae` | `test_1`, 401 questions; CC-BY-NC-SA-4.0 dataset licence |
| ITA-Bench task code | `SapienzaNLP/ita-bench` | commit `9e8bcd3cd8f77a81076a8c47f3ff7d67430bc2e9` | Italian HellaSwag/PIQA task YAMLs and `utils.py` copied under `src/eval_tasks/ita_bench/`; Apache-2.0 code licence and included `LICENSE`/`NOTICE.md` |
| Evaluation harness | `EleutherAI/lm-evaluation-harness` | course-pinned commit `d6de81643928d653435c431bae19945d41d32520` | MultiBLiMP, Evalita FAQ and course task definitions |
| Course evaluator | `miniple-challenge_original/scripts/evaluate.py` | course submodule commit `99aa2da1d91f8873be886a2662cdc4d8d21f2547` | Task 33 imports it; course submodule is not modified |

## Reproducibility and output

- Zero-shot (`num_fewshot=0`), same course `MiniPLEHarness`, tokenizer, checkpoint and model scoring implementation.
- Seed settings match the course evaluator: `random_seed=0`; NumPy, Torch and few-shot seeds `1234`.
- Full reported evaluations omit `--limit`. `--limit 8` is only a smoke test and must never be reported as a score.
- Task 32 command: `python VariABleS_TrackF/src/eval_italian_benchmarks.py --checkpoint <checkpoint.pt> --data-dir <course-data-dir> --out VariABleS_TrackF/results/italian_benchmarks/m0.json`.
- Task 33 command: `python VariABleS_TrackF/src/eval_english_benchmarks.py --checkpoint <checkpoint.pt> --data-dir <course-data-dir> --out VariABleS_TrackF/results/english_benchmarks/m0.json`.
- Each run writes a summary JSON and one UTF-8 JSONL file per task. Each row retains the harness document, target, request arguments, raw/filtered responses and per-question metric fields; the wrapper adds task, language, family and example ID.
- Keep results under `VariABleS_TrackF/results/`; do not commit checkpoints, datasets, model weights or large evaluation caches.

## References

- MultiBLiMP: Jumelet et al., *MultiBLiMP 1.0: A Massively Multilingual Benchmark of Linguistic Minimal Pairs*, TACL 2026, https://aclanthology.org/2026.tacl-1.10/; dataset https://huggingface.co/datasets/jumelet/multiblimp; task definitions at the course-pinned harness commit above.
- ITA-Bench: Moroni et al., *Towards a More Comprehensive Evaluation for Italian LLMs*, CLiC-it 2024, https://aclanthology.org/2024.clicit-1.67/; repository https://github.com/SapienzaNLP/ita-bench.
- HellaSwag Italian: https://huggingface.co/datasets/sapienzanlp/hellaswag_italian.
- PIQA Italian: https://huggingface.co/datasets/sapienzanlp/piqa_italian.
- Evalita FAQ: QA4FAQ @ EVALITA 2016, dataset card https://huggingface.co/datasets/evalitahf/faq; official prompt YAMLs at https://github.com/EleutherAI/lm-evaluation-harness/tree/d6de81643928d653435c431bae19945d41d32520/lm_eval/tasks/evalita_llm/.
