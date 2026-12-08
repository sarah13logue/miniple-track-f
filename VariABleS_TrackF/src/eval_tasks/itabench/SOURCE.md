# Vendored ITA-Bench task definitions

Copied unchanged from https://github.com/SapienzaNLP/ita-bench at commit `c1d077f5af6670985ec797555fa949dba6ecf121`
(2026-06-09), folder `tasks/translations/`. Licence of the code: Apache-2.0 (see `LICENSE`). The datasets
(`sapienzanlp/hellaswag_italian`, `sapienzanlp/piqa_italian`, `sapienzanlp/arc_italian`) carry their own licences on the
Hugging Face Hub; `eval_italian.py --update-lock` records them in the lock file.

Kept: HellaSwag, PIQA and ARC-Easy, each as `it-it` (Italian question, Italian answers) and `en-en` (the same items in
English, same prompt style). ARC-Challenge is left out (M0 is at chance on it in English). Do not edit these files: the
brief asks for the benchmarks' original prompts and metrics. `../registered/` holds thin wrappers that only change how
the prompt function is imported (see `itabench_shim.py`).

Citation: Moroni, Conia, Martelli, Navigli (2024), "Towards a More Comprehensive Evaluation for Italian LLMs", CLiC-it
2024. https://aclanthology.org/2024.clicit-1.67/
