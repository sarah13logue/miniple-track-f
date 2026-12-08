"""Expose the vendored ITA-Bench prompt builders to the course-pinned lm-eval loader.

The original ITA-Bench YAML files reference `../utils.<function>`. The pinned lm-eval revision (d6de816) turns the dots of
`..` into path separators, so those references fail to import. This shim loads the *unchanged* vendored `utils.py` files
by path and re-exports their functions; it does not alter any prompt, choice or label.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1] / "itabench"


def _load(task: str):
    spec = importlib.util.spec_from_file_location(f"itabench_{task}_utils", _ROOT / task / "utils.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_hellaswag, _piqa, _arc_easy = _load("hellaswag"), _load("piqa"), _load("arc_easy")

hellaswag_it_it = _hellaswag.process_docs_it_it
hellaswag_en_en = _hellaswag.process_docs_en_en
piqa_it_it = _piqa.process_docs_it_it
piqa_en_en = _piqa.process_docs_en_en
arc_easy_it_it = _arc_easy.process_docs_it_it
arc_easy_en_en = _arc_easy.process_docs_en_en
