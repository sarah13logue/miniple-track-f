"""CPU checks for eval_italian.py and the Italian task files (tiny random model, no dataset downloads)."""
from dataclasses import asdict
import json
from pathlib import Path
import sys
import tempfile
import unittest

import torch
import torch.nn.functional as F

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
import eval_italian  # noqa: E402  (puts the course code on sys.path)
import italian_suite  # noqa: E402
from lm_eval.api.instance import Instance  # noqa: E402
from lm_eval.tasks import TaskManager  # noqa: E402
from lm_eval.tasks._yaml_loader import load_yaml  # noqa: E402
from model import MiniPLE, MiniPLEConfig  # noqa: E402

TINY = dict(vocab_size=32_768, max_seq_len=2048, n_layers=2, d_model=16, d_ff=32, n_heads=2, n_kv_heads=1,
            head_dim=4, local_window=4, attention_pattern="GL", ple_dim=4, attn_backend="sdpa", loss_backend="chunked")
VENDORED = SRC / "eval_tasks" / "itabench"
REGISTERED = SRC / "eval_tasks" / "registered"


class TaskFileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manager = TaskManager(include_path=str(REGISTERED))

    def test_every_suite_task_exists_is_likelihood_scored_and_has_its_metric(self):
        for spec in italian_suite.all_specs():
            with self.subTest(task=spec.task):
                self.assertIn(spec.task, self.manager.task_index)
                cfg = load_yaml(self.manager.task_index[spec.task].yaml_path, resolve_func=False)
                self.assertIn(cfg["output_type"], {"multiple_choice", "loglikelihood"})
                self.assertIn(spec.metric, {m["metric"] for m in cfg["metric_list"]})

    def test_faq_text_prompts_score_answer_text_and_letter_prompts_score_letters(self):
        for spec in italian_suite.FAQ_TEXT + italian_suite.FAQ_LETTER:
            with self.subTest(task=spec.task):
                cfg = load_yaml(self.manager.task_index[spec.task].yaml_path, resolve_func=False)
                letters = cfg["doc_to_choice"] == ["A", "B", "C", "D"]
                self.assertEqual(letters, spec in italian_suite.FAQ_LETTER)

    def test_wrappers_change_only_the_import_path(self):
        for task in ("hellaswag", "piqa", "arc_easy"):
            for variant in ("it-it", "en-en"):
                with self.subTest(task=task, variant=variant):
                    wrapper = load_yaml(REGISTERED / f"itabench_{task}_{variant}.yaml", resolve_func=False)
                    original = load_yaml(VENDORED / task / f"{variant[:2]}-x" / f"{task}_{variant}.yaml",
                                         resolve_func=False)
                    self.assertEqual({k for k in set(wrapper) | set(original) if wrapper.get(k) != original.get(k)},
                                     {"process_docs"})
                    fn = variant.replace("-", "_")
                    self.assertTrue(wrapper["process_docs"].endswith(f"itabench_shim.{task}_{fn}"))
                    self.assertTrue(original["process_docs"].endswith(f"../utils.process_docs_{fn}"))
                    resolved = load_yaml(REGISTERED / f"itabench_{task}_{variant}.yaml")["process_docs"]
                    self.assertEqual(Path(resolved.__code__.co_filename).resolve(), (VENDORED / task / "utils.py"))

    def test_lock_is_required_and_pins_revisions(self):
        tasks = ["itabench_piqa_it-it", "multiblimp_ita"]
        with tempfile.TemporaryDirectory() as d:
            lock = Path(d) / "lock.json"
            with self.assertRaises(RuntimeError):
                eval_italian.task_configs(tasks, self.manager, lock, update_lock=False)
            fake = lambda name: {"revision": f"rev-of-{name}", "license": "test", "gated": False}  # noqa: E731
            eval_italian.task_configs(tasks, self.manager, lock, update_lock=True, lookup=fake)
            configs, revisions = eval_italian.task_configs(tasks, self.manager, lock, update_lock=False)
            self.assertEqual(configs["itabench_piqa_it-it"]["dataset_kwargs"]["revision"],
                             "rev-of-sapienzanlp/piqa_italian")
            self.assertEqual(revisions["multiblimp_ita"]["revision"], "rev-of-jumelet/multiblimp")

    def test_aggregate_is_the_mean_of_the_answer_text_prompts(self):
        results = {t: {"value": v, "n": 401} for t, v in zip(italian_suite.AGGREGATES["evalita_faq_answer_text"],
                                                                (0.3, 0.4, 0.5, 0.6))}
        agg = eval_italian.aggregate(results)["evalita_faq_answer_text"]
        self.assertAlmostEqual(agg["value"], 0.45)
        self.assertEqual((agg["min"], agg["max"]), (0.3, 0.6))
        self.assertEqual(eval_italian.aggregate({}), {})

    def test_tasks_outside_the_suite_are_refused(self):
        with self.assertRaises(KeyError):
            eval_italian.main(["--checkpoint", "x.pt", "--tasks", "m_mmlu_it", "--out", "unused.json"])


class HarnessScoringTests(unittest.TestCase):
    """The course harness scores exactly the log-probabilities a manual forward pass gives."""

    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.tmp = tempfile.TemporaryDirectory()
        ckpt = Path(cls.tmp.name) / "m.pt"
        cls.model = MiniPLE(MiniPLEConfig(**TINY)).eval()
        torch.save({"model": cls.model.state_dict(), "model_config": asdict(cls.model.cfg), "step": 0}, ckpt)
        cls.harness = eval_italian.load_course_harness()(ckpt, eval_italian.cp.COURSE / "baselines/validation", 4)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def manual_logprob(self, prefix, cont):
        with torch.no_grad():
            logits = self.model(torch.tensor([prefix + cont]), return_logits=True)["logits"][0].float()
        logp = F.log_softmax(logits, dim=-1)
        return sum(float(logp[len(prefix) - 1 + i, tok]) for i, tok in enumerate(cont))

    def score(self, context, continuation):
        req = Instance(request_type="loglikelihood", doc={}, arguments=(context, continuation), idx=0)
        return self.harness.loglikelihood([req], disable_tqdm=True)[0][0]

    def test_empty_context_minimal_pair_is_scored_after_bos(self):
        sentence = "I ragazzi mangiano la pizza."  # MultiBLiMP-style request: no context
        cont = self.harness.tokenizer.encode(sentence, add_special_tokens=False).ids
        self.assertAlmostEqual(self.score("", sentence), self.manual_logprob([self.harness.bos], cont), places=3)

    def test_cloze_answer_text_is_scored_after_the_question(self):
        context, answer = "Domanda: Di che colore è il cielo?\nRisposta:", " Blu"
        whole, ctx = self.harness.tok_encode(context + answer), self.harness.tok_encode(context)
        self.assertEqual(whole[:len(ctx)], ctx)
        self.assertAlmostEqual(self.score(context, answer), self.manual_logprob(ctx, whole[len(ctx):]), places=3)


if __name__ == "__main__":
    unittest.main()
