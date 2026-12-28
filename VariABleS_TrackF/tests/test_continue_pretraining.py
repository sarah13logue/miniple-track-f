"""CPU checks for continue_pretraining.py on a tiny model; no GPU, checkpoint or download needed."""
from argparse import Namespace
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2] / "miniple-challenge_original"  # course submodule
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parents[1] / "src")]
import continue_pretraining as cp
from model import MiniPLE, MiniPLEConfig
from train import MemmapTokenLoader, evaluate, make_optimizer
from validation_reference import TOKENIZER_SHA256

SEQ = 8
TINY = dict(vocab_size=32_768, max_seq_len=SEQ, n_layers=2, d_model=16, d_ff=32, n_heads=2,
            n_kv_heads=1, head_dim=4, local_window=4, attention_pattern="GL", ple_dim=4,
            attn_backend="sdpa", loss_backend="chunked")


def write_tokens(path: Path, n: int, seed: int) -> None:
    np.random.default_rng(seed).integers(0, 32_759, n, dtype=np.uint16).tofile(path)


class ContinuePretrainingTests(unittest.TestCase):
    def test_english_interleave_is_exact_and_spread_out(self):
        mask = cp.english_microbatches(20, 0.2)
        self.assertEqual(sum(mask), 4)
        self.assertEqual([i for i, e in enumerate(mask) if e], [4, 9, 14, 19])
        self.assertEqual(sum(cp.english_microbatches(20, 0.0)), 0)
        with self.assertRaises(ValueError):
            cp.english_microbatches(20, 1.0)

    def test_byte_lengths_match_the_frozen_tokenizer(self):
        tok_path = ROOT / "baselines/validation/tokenizer.json"
        lengths = cp.token_byte_lengths(tok_path)
        vocab = json.loads(tok_path.read_text())["model"]["vocab"]
        self.assertEqual(lengths[vocab["Ġt"]], 2)   # space + "t"
        self.assertEqual(lengths[32_759], 0)        # <|bos|> is a special token
        try:
            from tokenizers import Tokenizer
        except ImportError:
            self.skipTest("tokenizers not installed")
        text = "L'università è più bella d'estate: perché? 1234 ‒ così."
        ids = Tokenizer.from_file(str(tok_path)).encode(text).ids
        self.assertEqual(int(lengths[ids].sum()), len(text.encode("utf-8")))

    def tiny_run(self, root: Path, replay: list[str], share: str) -> tuple[list[str], Path, Path, MiniPLE]:
        """Tiny model and data in root; returns (argv, italian dir, english dir, init model)."""
        init = MiniPLE(MiniPLEConfig(**TINY))
        torch.save({"model": init.state_dict(), "model_config": asdict(init.cfg)}, root / "init.pt")
        it = root / "italian"
        it.mkdir()
        write_tokens(it / "train.bin", 2_000, 1)
        write_tokens(it / "dev.bin", 200, 2)
        (it / "metadata.json").write_text(json.dumps({
            "format": cp.ITALIAN_FORMAT, "vocab_size": 32_768, "tokenizer_sha256": TOKENIZER_SHA256,
            "files": {"train.bin": 2_000, "dev.bin": 200}}))
        en = root / "english"
        en.mkdir()
        write_tokens(en / "val_l2.bin", 200, 3)
        write_tokens(en / "replay.bin", 2_000, 4)
        shutil.copy(ROOT / "baselines/validation/tokenizer.json", en / "tokenizer.json")
        argv = ["--init-checkpoint", str(root / "init.pt"), "--italian-dir", str(it),
                "--english-val-dir", str(en), "--out-dir", str(root / "run"), "--english-share", share,
                *[a for spec in replay for a in ("--english-replay", str(en / spec))],
                "--micro-batch", "2", "--grad-accum", "2", "--seq-len", str(SEQ),
                "--total-tokens", str(8 * 32), "--warmup-tokens", "32", "--decay-tokens", "64",
                "--eval-every-tokens", "64", "--eval-sequences", "4", "--snapshot-every-tokens", "128",
                "--attn", "sdpa", "--loss-backend", "chunked", "--device", "cpu", "--dtype", "fp32",
                "--price-per-hour", "0.25"]
        return argv, it, en, init

    def test_tiny_run_starts_from_weights_with_exact_accounting(self):
        torch.manual_seed(0)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            argv, it, en, init = self.tiny_run(root, ["replay.bin:16"], "0.25")
            out = root / "run"
            with patch.object(cp, "validation_files", return_value=(en / "val_l2.bin", "test")), \
                    patch.object(cp, "EARLY_EVAL_TOKENS", (32, 96)):
                cp.main(argv)

            events = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
            evals = [e for e in events if e["event"] == "eval"]
            # Step 0 is evaluated before any update and equals the init weights' own CE.
            self.assertEqual(evals[0]["step"], 0)
            loader = MemmapTokenLoader(it / "dev.bin", 2, SEQ, torch.device("cpu"), seed=0)
            self.assertAlmostEqual(evals[0]["italian_dev"]["ce"],
                                   evaluate(init, loader, 4, torch.device("cpu"), torch.float32), places=5)
            self.assertEqual([e["step"] for e in evals], [0, 1, 2, 3, 4, 6, 8])  # early: 32 and 96 tokens
            # Training loss split by language; the 12 Italian + 4 English microbatches average to the total.
            train = [e for e in events if e["event"] == "train"][-1]
            self.assertAlmostEqual((12 * train["loss_italian"] + 4 * train["loss_english"]) / 16,
                                   train["loss"], places=5)
            self.assertIn("flash_attn", events[0]["versions"])
            # 8 updates x 2 microbatches = 16 microbatches; 25% English = 4 of them.
            done = events[-1]
            self.assertEqual(done["event"], "complete")
            self.assertEqual((done["italian_tokens"], done["english_tokens"]), (12 * 16, 4 * 16))
            self.assertIsNotNone(done["cost_usd"])
            # Every 128 tokens (step 4), plus the end of warmup (step 1) and the start of cooldown (step 6).
            self.assertEqual(sorted(p.name for p in (out / "snapshots").iterdir()),
                             ["tokens_00000000032.pt", "tokens_00000000128.pt", "tokens_00000000192.pt"])
            final = torch.load(out / "final.pt", weights_only=False)
            self.assertFalse(torch.equal(final["model"]["token_embedding.weight"],
                                         init.state_dict()["token_embedding.weight"]))
            # Refuses to write into an existing run folder.
            with patch.object(cp, "validation_files", return_value=(en / "val_l2.bin", "test")), \
                    self.assertRaises(FileExistsError):
                cp.main(argv)

    def test_branch_from_snapshot_continues_the_uninterrupted_run(self):
        torch.manual_seed(0)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            argv, _, en, _ = self.tiny_run(root, ["replay.bin:16", "replay.bin:16"], "0.25")
            with patch.object(cp, "validation_files", return_value=(en / "val_l2.bin", "test")):
                cp.main(argv)  # run A: 8 updates, snapshot after update 4 (128 tokens)

            def branch(start, out):
                b = list(argv)
                b[b.index("--init-checkpoint") + 1] = str(root / "run/snapshots/tokens_00000000128.pt")
                b[b.index("--out-dir") + 1] = str(root / out)
                return b + ["--start-step", str(start), "--rewarm-tokens", "64", "--log-interval", "1"]

            with patch.object(cp, "validation_files", return_value=(en / "val_l2.bin", "test")):
                cp.main(branch(4, "branch"))  # run B: updates 5-8 from A's snapshot
                with self.assertRaisesRegex(SystemExit, "saved after update 4, not after --start-step 3"):
                    cp.main(branch(3, "wrong"))

            def events(run):
                return [json.loads(line) for line in (root / run / "metrics.jsonl").read_text().splitlines()]
            a, b = events("run"), events("branch")
            # B starts with A's weights at update 4: identical evaluation.
            a4 = next(e for e in a if e["event"] == "eval" and e["step"] == 4)
            b4 = next(e for e in b if e["event"] == "eval")
            self.assertEqual(b4["step"], 4)
            self.assertAlmostEqual(b4["italian_dev"]["ce"], a4["italian_dev"]["ce"], places=5)
            self.assertAlmostEqual(b4["english_val"]["ce"], a4["english_val"]["ce"], places=5)
            self.assertEqual((b4["italian_tokens"], b4["english_tokens"]), (a4["italian_tokens"], a4["english_tokens"]))
            # Same data stream: the readers end where A's ended, with the same token counts.
            sa = torch.load(root / "run/final.pt", weights_only=False)["loader_states"]
            sb = torch.load(root / "branch/final.pt", weights_only=False)["loader_states"]
            self.assertEqual({k: v["pos"] for k, v in sb.items()}, {k: v["pos"] for k, v in sa.items()})
            self.assertEqual((b[-1]["italian_tokens"], b[-1]["english_tokens"]), (a[-1]["italian_tokens"], a[-1]["english_tokens"]))
            # Re-warm over 2 updates (stable phase): x0.5 at update 5, x1 at update 6; cooldown afterwards.
            factors = {e["step"]: e["lr_factor"] for e in b if e["event"] == "train"}
            self.assertEqual((factors[5], factors[6]), (0.5, 1.0))
            self.assertLess(factors[8], 1.0)
            self.assertEqual(b[0]["schedule"]["start_step"], 4)

    def test_file_listed_twice_is_read_on_not_repeated(self):
        torch.manual_seed(0)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            # 50% English over 16 microbatches = 8, cycling replay.bin, replay.bin: one reader must serve all 8.
            argv, _, en, _ = self.tiny_run(root, ["replay.bin:16", "replay.bin:16"], "0.5")
            with patch.object(cp, "validation_files", return_value=(en / "val_l2.bin", "test")):
                cp.main(argv)
            states = torch.load(root / "run/final.pt", weights_only=False)["loader_states"]
            self.assertEqual(states["english_0"]["pos"], 16 + 8 * 2 * SEQ)  # read on through 8 distinct microbatches
            self.assertNotIn("english_1", states)
            start = json.loads((root / "run/metrics.jsonl").read_text().splitlines()[0])
            self.assertEqual([r["microbatches"] for r in start["english_replay"]], [8])
            # Two different offsets for one file are refused.
            bad = [a.replace("replay.bin:16", "replay.bin:0", 1) if i == argv.index("--english-replay") + 1 else a
                   for i, a in enumerate(argv)]
            bad[bad.index("--out-dir") + 1] = str(root / "run2")
            with patch.object(cp, "validation_files", return_value=(en / "val_l2.bin", "test")), \
                    self.assertRaisesRegex(SystemExit, "two different offsets"):
                cp.main(bad)

    def test_training_loop_pieces_can_overfit_one_batch(self):
        torch.manual_seed(0)
        model = MiniPLE(MiniPLEConfig(**TINY))
        args = Namespace(lr=3e-3, muon_lr=2e-2, weight_decay=0.0, beta1=0.9, beta2=0.95,
                         muon_momentum=0.95, muon_ns_steps=5, compile=False)
        opt = make_optimizer(model, args, torch.device("cpu"))
        x = torch.randint(0, 100, (2, SEQ))
        y = torch.randint(0, 100, (2, SEQ))
        first = model(x, y).item()
        for _ in range(60):
            loss = model(x, y)
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
        self.assertLess(model(x, y).item(), 0.5 * first)


if __name__ == "__main__":
    unittest.main()
