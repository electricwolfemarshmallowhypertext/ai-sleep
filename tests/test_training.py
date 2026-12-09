"""Regression checks for approved replay and optimizer scheduling."""

from importlib.util import find_spec
import unittest

from src.ai_sleep.training import Observation, make_optimizer, validate_observations


class TestConsolidationData(unittest.TestCase):
    def test_requires_approved_source_backed_training_examples(self):
        validation = [("Different question?", "green")]
        rows = (
            Observation("Which color?", "red", "local register"),
            Observation("Which color?", "red", "", approved=True),
        )
        for row in rows:
            with self.subTest(row=row), self.assertRaisesRegex(ValueError, "approved"):
                validate_observations([row], [], validation)

    def test_detects_validation_leakage_into_replay(self):
        old = Observation("What color is Elmford?", "red", "register/elmford", True)
        new = Observation("What color is Hanford?", "blue", "register/hanford", True)
        with self.assertRaisesRegex(ValueError, "kept out of training and replay"):
            validate_observations([new], [old], [(" what COLOR is elmford ", "red")])


@unittest.skipUnless(find_spec("torch"), "PyTorch is required for training")
class TestAdaptiveOptimizer(unittest.TestCase):
    def test_measured_validation_plateau_reduces_actual_adamw_rate(self):
        import torch

        weight = torch.nn.Parameter(torch.tensor(1.0))
        optimizer, scheduler = make_optimizer([weight])
        fixed_validation = torch.tensor(2.0)
        rates = []
        for _ in range(4):
            optimizer.zero_grad()
            weight.square().backward()
            optimizer.step()
            scheduler.step(fixed_validation.square().item())
            rates.append(optimizer.param_groups[0]["lr"])
        self.assertEqual(rates, [0.0002, 0.0002, 0.0002, 0.0001])
        self.assertLess(weight.item(), 1.0)
