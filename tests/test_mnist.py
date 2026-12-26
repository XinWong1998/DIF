"""Check experiment settings and weight loading without downloading or training."""

import sys
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_mnist as runner

sys.path.insert(0, str(runner.SRC))
import torch
import train
import load_checkpoint
import rank_dif
import train_tracin
import trak_influence


def option(cmd, name):
    return cmd[cmd.index(name) + 1]


class PipelineTests(unittest.TestCase):
    def test_schedule(self):
        (cmd,) = runner.commands("train", None)
        self.assertEqual(option(cmd, "--epochs"), train.NUM_EPOCHS)
        self.assertEqual(option(cmd, "--fixed-dual-epochs"), train.FIXED_DUAL_EPOCHS)
        self.assertEqual(
            [train.get_learning_rate_multiplier(i) for i in (9999, 10000, 20000)],
            [1, 0.1, 0.01],
        )
        self.assertEqual(train.MINI_BATCH_TO_FULL_DATASET_EPOCH, 20000)
        self.assertEqual(train.ADAM_TO_SGD_EPOCH, 40000)
        self.assertEqual(train.FIXED_DUAL_LR, 1e-6)

    def test_comparisons(self):
        (sanity,) = runner.commands("sanity", "base")
        loo, ref = runner.commands("loo", "base")
        for cmd in (sanity, loo, ref):
            self.assertEqual(option(cmd, "--checkpoint"), "base")
        self.assertEqual(option(sanity, "--epochs"), 10000)
        self.assertEqual(option(loo, "--comparison-top-k"), 100)
        self.assertEqual(option(loo, "--comparison-epochs"), 30000)
        self.assertEqual(option(loo, "--damping"), 0.02)

    def test_removals(self):
        commands = list(runner.commands("remove", "base"))
        self.assertEqual(len(commands), 8)
        for cmd in commands:
            args = train_tracin.parse_args(list(map(str, cmd[1:])))
            self.assertTrue(args.stage2_only)
            self.assertEqual(args.init_checkpoint, "base")
            self.assertEqual(args.baseline_checkpoint, "base")
            self.assertEqual(args.fixed_dual_epochs, 50000)
            self.assertEqual(args.test_id, 2488)
            self.assertIn(args.remove_top_k, (100, 500))
            self.assertTrue(args.random_remove or args.remove_order == "harmful")
        self.assertEqual(len({option(cmd, "--result-json") for cmd in commands}), 8)

    def test_rank(self):
        dif, tracin, *trak, average = runner.commands("rank", "base")
        self.assertEqual(option(dif, "--top-k"), 5000)
        self.assertEqual(option(tracin, "--fixed-dual-epochs"), 50000)
        self.assertEqual([option(cmd, "--seed") for cmd in trak], [1, 2, 3])
        for cmd in trak:
            self.assertIn("--feature-center", cmd)
            self.assertIn("--normalize-proj", cmd)
            self.assertEqual(option(cmd, "--objective"), "margin_true")
            self.assertEqual(option(cmd, "--trak-k"), 512)
            self.assertEqual(option(cmd, "--trak-lambda"), 0.0005)
        self.assertEqual(average[1:4], [option(cmd, "--output") for cmd in trak])

    def test_pretrained(self):
        path = runner.SRC / "weights/faircnn.pth"
        stored = torch.load(path, map_location="cpu", weights_only=True)
        self.assertEqual(stored["dual_variables"]["mu_minority"], 0.04040718823671341)
        for module in (rank_dif, load_checkpoint, train_tracin, trak_influence):
            args = (
                () if module in (rank_dif, load_checkpoint) else (torch.device("cpu"),)
            )
            model = module.load_model_from_checkpoint(path, *args)[0]
            for key, value in model.state_dict().items():
                self.assertTrue(
                    torch.equal(value.cpu(), stored["model_state_dict"][key])
                )
