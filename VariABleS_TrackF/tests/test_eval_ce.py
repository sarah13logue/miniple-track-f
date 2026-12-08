"""CPU check for eval_ce.py on a tiny model: per-sequence CE averages to the course's evaluate()."""
from dataclasses import asdict
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
import eval_ce  # noqa: E402  (puts the course code on sys.path)
from model import MiniPLE, MiniPLEConfig  # noqa: E402
from train import MemmapTokenLoader, evaluate  # noqa: E402

TINY = dict(vocab_size=32_768, max_seq_len=2048, n_layers=2, d_model=16, d_ff=32, n_heads=2, n_kv_heads=1,
            head_dim=4, local_window=4, attention_pattern="GL", ple_dim=4, attn_backend="sdpa", loss_backend="chunked")


class EvalCeTests(unittest.TestCase):
    def test_mean_matches_course_evaluate_and_bytes_add_up(self):
        torch.manual_seed(0)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            model = MiniPLE(MiniPLEConfig(**TINY))
            torch.save({"model": model.state_dict(), "model_config": asdict(model.cfg)}, root / "m.pt")
            data = root / "test.bin"
            np.random.default_rng(1).integers(0, 32_759, 4 * 2048 + 5, dtype=np.uint16).tofile(data)

            eval_ce.main(["--checkpoint", str(root / "m.pt"), "--data", str(data), "--out", str(root / "o.json"),
                          "--device", "cpu", "--dtype", "fp32"])
            r = json.loads((root / "o.json").read_text())

            self.assertEqual(r["sequences"], 4)  # every whole sequence by default
            course = evaluate(model.eval(), MemmapTokenLoader(data, 2, 2048, torch.device("cpu"), seed=0), 4,
                              torch.device("cpu"), torch.float32)
            self.assertAlmostEqual(r["ce"], course, places=5)
            self.assertAlmostEqual(np.mean(r["per_sequence_ce"]), r["ce"], places=9)
            lengths = eval_ce.cp.token_byte_lengths(eval_ce.cp.COURSE / "baselines/validation/tokenizer.json")
            self.assertEqual(sum(r["per_sequence_bytes"]), eval_ce.cp.eval_target_bytes(data, 4, 2048, lengths))
            self.assertGreater(r["ce_se"], 0)


if __name__ == "__main__":
    unittest.main()
