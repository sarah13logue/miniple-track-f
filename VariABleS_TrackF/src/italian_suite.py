"""Italian benchmark suite for Track F (task 31), read by eval_italian.py.

STATUS works like prompts.json: "proposed" until the group agrees, then "frozen". Once frozen, change nothing here
without a dated line in planning/benchmarks.md saying what and why. `metric` is the pre-registered number for the
tables; eval_italian.py still saves every metric lm-eval returns, plus per-question results.

Selection rules (reasons in planning/benchmarks.md):
  * likelihood-scored only: the course MiniPLEHarness implements `loglikelihood`, not generation;
  * answers scored as text, not as letters A-D (models this size stay at chance on letter formats);
  * translated twins of the course's English tasks *and* native Italian tasks (TRACKS.md: translations alone are not
    enough).
"""
from __future__ import annotations

from dataclasses import dataclass

STATUS = "proposed"  # set to "frozen" once the group agrees (task 31)


@dataclass(frozen=True)
class TaskSpec:
    task: str                      # lm-eval task name
    metric: str                    # pre-registered metric for the tables
    chance: float | None           # random-guess accuracy (None for perplexity)
    source: str                    # "native", "human-translated", "machine-translated"
    role: str
    english_twin: str | None = None  # course English task measuring the same skill
    higher_is_better: bool = True


# Italian twins of the course's English benchmarks (ITA-Bench, Sapienza NLP). ARC-Challenge is left out: M0 is at chance
# on it in English (27.65%, chance 25%).
TWINS = (
    TaskSpec("itabench_hellaswag_it-it", "acc_norm", 0.25, "machine-translated",
             "commonsense sentence completion", "hellaswag"),
    TaskSpec("itabench_piqa_it-it", "acc", 0.50, "machine-translated", "physical commonsense", "piqa"),
    TaskSpec("itabench_arc_easy_it-it", "acc", 0.25, "machine-translated", "school science questions", "arc_easy"),
)

NATIVE_AND_HUMAN = (
    TaskSpec("multiblimp_ita", "acc", 0.50, "native",
             "grammar: subject-verb agreement minimal pairs built from Italian treebank sentences"),
    TaskSpec("xcopa_it", "acc", 0.50, "human-translated", "cause/effect commonsense, culturally adapted"),
)

# Evalita-LLM FAQ (native Italian), 6 prompts. Prompts 1, 2, 5, 6 score the answer *text*; prompts 3 and 4 list the
# options and score the *letter* A-D, which models this size answer at chance. Headline = mean of 1, 2, 5, 6; 3 and 4
# are still run and reported on their own line.
FAQ_TEXT = tuple(
    TaskSpec(f"evalita-mp_faq_prompt-{i}", "acc", 0.25, "native", f"FAQ answer selection, prompt {i} (answer text)")
    for i in (1, 2, 5, 6)
)
FAQ_LETTER = tuple(
    TaskSpec(f"evalita-mp_faq_prompt-{i}", "acc", 0.25, "native", f"FAQ answer selection, prompt {i} (letter A-D)")
    for i in (3, 4)
)

GRADED = (
    TaskSpec("lambada_openai_mt_it", "perplexity", None, "machine-translated",
             "last-word prediction; perplexity still moves when accuracies sit near chance", higher_is_better=False),
)

# The same ITA-Bench items in English, same prompt style: Italian-vs-English gap on identical questions. Optional.
# Official English retention numbers still come from the course's scripts/evaluate.py.
PAIRED_ENGLISH = (
    TaskSpec("itabench_hellaswag_en-en", "acc_norm", 0.25, "machine-translated", "English twin of the ITA-Bench item set",
             "hellaswag"),
    TaskSpec("itabench_piqa_en-en", "acc", 0.50, "machine-translated", "English twin of the ITA-Bench item set", "piqa"),
    TaskSpec("itabench_arc_easy_en-en", "acc", 0.25, "machine-translated", "English twin of the ITA-Bench item set",
             "arc_easy"),
)

# The first proposal in benchmarks.md (7 Dec), kept runnable in case the group prefers it.
OKAPI = (
    TaskSpec("hellaswag_it", "acc_norm", 0.25, "machine-translated", "Okapi HellaSwag-it", "hellaswag"),
)

AGGREGATES = {
    "evalita_faq_answer_text": tuple(spec.task for spec in FAQ_TEXT),
}

_PROPOSED = TWINS + NATIVE_AND_HUMAN + FAQ_TEXT + FAQ_LETTER + GRADED
SUITES = {
    "proposed": _PROPOSED,
    "proposed+paired": _PROPOSED + PAIRED_ENGLISH,
    "first_draft_7dec": OKAPI + (NATIVE_AND_HUMAN[1],) + GRADED + FAQ_TEXT + FAQ_LETTER,
}


def all_specs() -> tuple[TaskSpec, ...]:
    seen: dict[str, TaskSpec] = {}
    for suite in SUITES.values():
        for spec in suite:
            seen.setdefault(spec.task, spec)
    return tuple(seen.values())


def spec_for(task: str) -> TaskSpec:
    for spec in all_specs():
        if spec.task == task:
            return spec
    raise KeyError(f"{task} is not in italian_suite.py; add it there (and to benchmarks.md) before running it")
