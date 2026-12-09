"""Offline integration tests for the pinned GPT-2 small checkpoint.

Set AI_SLEEP_GPT2_PATH to the pinned snapshot directory or the cached Hub ID
to run these alongside the existing unittest suite.
"""

import os
import unittest
from unittest.mock import Mock

from src.ai_sleep.huggingface_integration import (
    GPT2_MODEL_REVISION,
    create_sleep_enabled_model,
)
from src.ai_sleep.model_state import SleepMode


GPT2_PATH = os.environ.get("AI_SLEEP_GPT2_PATH")


@unittest.skipUnless(GPT2_PATH, "Set AI_SLEEP_GPT2_PATH to a local GPT-2 snapshot")
class TestRealSleep(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.adapter = create_sleep_enabled_model(
            GPT2_PATH,
            execution_mode="real",
            revision=GPT2_MODEL_REVISION,
            local_files_only=True,
        )

    def test_inference_records_measured_telemetry(self):
        import torch

        adapter = self.adapter
        controller = adapter.controller
        state = controller.model_state
        prompt = "The capital of France is"
        outputs = adapter.infer(prompt)
        token_count = len(adapter.tokenizer.encode(prompt))

        self.assertIs(controller.model, adapter.model)
        self.assertIs(controller.tokenizer, adapter.tokenizer)
        self.assertEqual(state.model_revision, GPT2_MODEL_REVISION)
        self.assertEqual(controller.model.num_parameters(), 124_439_808)
        self.assertEqual(next(controller.model.parameters()).dtype, torch.float32)
        self.assertFalse(controller.model.training)
        self.assertEqual(tuple(outputs.logits.shape), (1, token_count, 50_257))
        self.assertTrue(torch.isfinite(outputs.logits).all().item())
        self.assertFalse(outputs.logits.requires_grad)
        self.assertIsNotNone(outputs.past_key_values)

        measurements = state.performance_metrics
        self.assertEqual(measurements["input_tokens"][-1], token_count)
        self.assertEqual(measurements["loss"][-1], outputs.loss.item())
        self.assertEqual(measurements["perplexity"][-1], outputs.loss.exp().item())
        self.assertGreater(measurements["inference_time"][-1], 0)
        self.assertEqual(
            measurements["memory_usage"][-1],
            adapter.model.get_memory_footprint() / 1_000_000,
        )
        for name in (
            "loss", "perplexity", "inference_time", "memory_usage", "input_tokens"
        ):
            self.assertEqual(
                controller.performance_monitor.metrics[name][-1][1],
                measurements[name][-1],
            )

    def test_real_sleep_blocks_inference_until_wake(self):
        adapter = self.adapter
        controller = adapter.controller
        self.addCleanup(adapter.disable_sleep_cycles)
        self.addCleanup(adapter.wake_model)
        optimization_complete = Mock()
        controller.register_callback("on_optimization_complete", optimization_complete)
        self.addCleanup(
            controller.sleep_callbacks["on_optimization_complete"].remove,
            optimization_complete,
        )

        adapter.enable_sleep_cycles()
        self.assertTrue(adapter.initiate_light_sleep())
        self.assertEqual(controller.model_state.current_mode, SleepMode.LIGHT_SLEEP)
        with self.assertRaisesRegex(RuntimeError, "awake"):
            adapter.infer("Wake me up.")

        self.assertTrue(adapter.wake_model())
        self.assertEqual(controller.model_state.current_mode, SleepMode.AWAKE)
        self.assertIsNotNone(adapter.infer("Paris").logits)
        optimization_complete.assert_not_called()
