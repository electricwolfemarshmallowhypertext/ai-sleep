"""Offline integration tests for the pinned GPT-2 small checkpoint.

Set AI_SLEEP_GPT2_PATH to the pinned snapshot directory or the cached Hub ID
to run these alongside the existing unittest suite.
"""

import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import perf_counter
from unittest.mock import patch

from src.ai_sleep.evaluation import write_checkpoint
from src.ai_sleep.huggingface_integration import (
    GPT2_MODEL_REVISION,
    create_sleep_enabled_model,
)
from src.ai_sleep.model_state import SleepMode


GPT2_PATH = os.environ.get("AI_SLEEP_GPT2_PATH")


@unittest.skipUnless(GPT2_PATH, "Set AI_SLEEP_GPT2_PATH to a local GPT-2 snapshot")
class TestRealSleep(unittest.TestCase):
    def setUp(self):
        self.adapter = create_sleep_enabled_model(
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

    def test_sleep_drains_inference_and_rejects_overlapping_work(self):
        adapter = self.adapter
        controller = adapter.controller
        started = Event()
        allow_completion = Event()
        modes = []
        original_forward = adapter.model.forward

        def held_forward(*args, **kwargs):
            started.set()
            if not allow_completion.wait(15):
                raise TimeoutError("Test did not release the inference request")
            return original_forward(*args, **kwargs)

        def sleep_started(mode, trigger):
            modes.append(controller.model_state.current_mode)
            with self.assertRaisesRegex(RuntimeError, "awake"):
                adapter.infer("Requests stay blocked during sleep.")

        controller.register_callback("on_sleep_start", sleep_started)
        adapter.enable_sleep_cycles()
        with ThreadPoolExecutor(max_workers=2) as workers, patch.object(
            adapter.model, "forward", side_effect=held_forward
        ):
            inference = workers.submit(adapter.infer, "The capital of France is")
            try:
                self.assertTrue(started.wait(10))
                maintenance = workers.submit(adapter.initiate_light_sleep)
                deadline = perf_counter() + 10
                while not controller._maintenance_lock.locked() and perf_counter() < deadline:
                    allow_completion.wait(0.01)
                self.assertTrue(controller._maintenance_lock.locked())
                self.assertFalse(maintenance.done())
                self.assertFalse(adapter.initiate_light_sleep())
                with self.assertRaisesRegex(RuntimeError, "awake"):
                    adapter.infer("This request cannot overtake maintenance.")
            finally:
                allow_completion.set()
            self.assertIsNotNone(inference.result(timeout=15).logits)
            self.assertTrue(maintenance.result(timeout=15))

        self.assertEqual(modes, [SleepMode.LIGHT_SLEEP])
        self.assertEqual(controller.model_state.current_mode, SleepMode.AWAKE)
        self.assertIsNotNone(adapter.infer("Paris").logits)

    def test_lru_cache_eviction_rebuilds_matching_logits(self):
        import torch

        adapter = self.adapter
        controller = adapter.controller
        state = controller.model_state
        adapter.enable_sleep_cycles()
        prompt = "The capital of France is"
        suffix = " Paris"
        for sid in ("active", "older", "recent"):
            output = adapter.infer(prompt, session_id=sid, active=sid == "active")
            self.assertIsNone(output.past_key_values)
            self.assertIsNone(output.get("past_key_values"))

        caches = state.session_caches
        prefix = tuple(adapter.tokenizer.encode(prompt))
        active_cache = caches["active"].past_key_values
        recent_cache = caches["recent"].past_key_values
        expected_bytes = len(prefix) * 12 * 2 * 768 * 4
        self.assertEqual(state.session_cache_bytes, expected_bytes * 3)
        self.assertTrue(adapter.initiate_light_sleep())
        operation = state.maintenance_history[-1]["operations"][-1]
        self.assertEqual(operation["evicted_sessions"], ["older"])
        self.assertEqual(operation["bytes_before"], expected_bytes * 3)
        self.assertEqual(operation["bytes_after"], expected_bytes * 2)
        self.assertTrue(operation["target_met"])
        self.assertLessEqual(operation["bytes_after"], operation["bytes_before"] * 0.8)
        self.assertIs(caches["active"].past_key_values, active_cache)
        self.assertIs(caches["recent"].past_key_values, recent_cache)
        self.assertIsNone(caches["older"].past_key_values)
        self.assertEqual(caches["older"].token_ids, prefix)
        self.assertEqual(caches["older"].model_revision, GPT2_MODEL_REVISION)

        original_forward = adapter.model.forward
        with patch.object(adapter.model, "forward", wraps=original_forward) as forward:
            warm = adapter.infer(suffix, session_id="recent", continuation=True)
            self.assertEqual(forward.call_count, 1)
            forward.reset_mock()
            cold = adapter.infer(suffix, session_id="older", continuation=True)
            self.assertEqual(forward.call_count, 2)
        full = adapter.infer(prompt + suffix)
        torch.testing.assert_close(cold.logits, warm.logits, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(
            cold.logits, full.logits[:, -cold.logits.shape[1]:], rtol=1e-4, atol=1e-4
        )
        self.assertEqual(
            caches["older"].token_ids, prefix + tuple(adapter.tokenizer.encode(suffix))
        )

    def test_failed_continuation_discards_the_mutated_cache(self):
        import torch

        adapter = self.adapter
        prompt = "The capital of France is"
        suffix = " Paris"
        adapter.infer(prompt, session_id="session")
        state = adapter.controller.model_state
        session = state.session_caches["session"]
        original_tokens = session.token_ids
        original_forward = adapter.model.forward

        def failed_forward(*args, **kwargs):
            original_forward(*args, **kwargs)
            raise RuntimeError("interrupted forward")

        with patch.object(adapter.model, "forward", side_effect=failed_forward):
            with self.assertRaisesRegex(RuntimeError, "interrupted forward"):
                adapter.infer(suffix, session_id="session", continuation=True)

        self.assertEqual(session.token_ids, original_tokens)
        self.assertEqual(state.session_cache_bytes, 0)
        retry = adapter.infer(suffix, session_id="session", continuation=True)
        full = adapter.infer(prompt + suffix)
        torch.testing.assert_close(
            retry.logits, full.logits[:, -retry.logits.shape[1]:], rtol=1e-4, atol=1e-4
        )


    def test_pinned_cache_and_maintenance_budget(self):
        adapter = self.adapter
        state = adapter.controller.model_state
        adapter.enable_sleep_cycles()
        adapter.infer("The capital of France is", session_id="active", active=True)
        before = state.session_cache_bytes
        self.assertTrue(adapter.initiate_light_sleep())
        operation = state.maintenance_history[-1]["operations"][-1]
        self.assertEqual(operation["status"], "skipped")
        self.assertFalse(operation["target_met"])
        self.assertEqual(operation["bytes_after"], before)

        adapter.infer(" Paris", session_id="active", continuation=True, active=False)
        self.assertTrue(adapter.initiate_light_sleep(duration=0))
        operation = state.maintenance_history[-1]["operations"][-1]
        self.assertEqual(operation["reason"], "Maintenance budget exhausted")
        self.assertGreater(state.session_cache_bytes, before)

    def test_rejects_corruption_and_regression_then_restores_actual_weights(self):
        import torch

        adapter = self.adapter
        controller = adapter.controller
        state = controller.model_state
        baseline = adapter.infer("The capital of France is", session_id="session").logits
        layer = adapter.model.transformer.ln_f
        with TemporaryDirectory() as checkpoint_dir:
            directory = Path(checkpoint_dir)
            checkpoint = controller.save_checkpoint(directory / "baseline.pt")
            corrupt = directory / "corrupt.pt"
            corrupt.write_bytes(b"broken checkpoint")
            with torch.no_grad():
                expected_weight = layer.weight.clone()
                expected_bias = layer.bias.clone()
                layer.weight.zero_()
                layer.bias.zero_()

            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                controller.apply_checkpoint(corrupt, sha256=checkpoint.sha256)
            self.assertEqual(
                state.maintenance_history[-1]["operations"][-1]["rollback"], "restored"
            )
            torch.testing.assert_close(layer.weight, expected_weight)
            torch.testing.assert_close(layer.bias, expected_bias)
            self.assertEqual(state.session_cache_bytes, 0)
            self.assertEqual(state.model_revision, GPT2_MODEL_REVISION)
            self.assertEqual(state.current_mode, SleepMode.AWAKE)

            with torch.no_grad():
                layer.weight.zero_()
                layer.bias.zero_()
                regressed = write_checkpoint(
                    adapter.model, directory / "regressed.pt", GPT2_MODEL_REVISION
                )
                layer.weight.copy_(expected_weight)
                layer.bias.copy_(expected_bias)
            with self.assertRaisesRegex(ValueError, "perplexity regressed"):
                controller.apply_checkpoint(regressed.path, sha256=regressed.sha256)
            report = state.maintenance_history[-1]
            self.assertEqual(report["status"], "failed")
            operation = report["operations"][-1]
            self.assertEqual(operation["rollback"], "restored")
            self.assertGreater(operation["candidate_loss"], operation["baseline_loss"])
            self.assertEqual(state.validated_checkpoint, checkpoint)
            restored = adapter.infer("The capital of France is").logits
            torch.testing.assert_close(restored, baseline, rtol=1e-4, atol=1e-4)

    def test_promotes_valid_checkpoint_and_blocks_after_failed_recovery(self):
        import torch

        adapter = self.adapter
        controller = adapter.controller
        state = controller.model_state
        position_weight = adapter.model.transformer.wpe.weight
        with TemporaryDirectory() as checkpoint_dir:
            directory = Path(checkpoint_dir)
            controller.save_checkpoint(directory / "baseline.pt")
            with torch.no_grad():
                original = position_weight[-1, 0].item()
                position_weight[-1, 0] = original + 0.125
                candidate = write_checkpoint(
                    adapter.model, directory / "candidate.pt", GPT2_MODEL_REVISION
                )
                position_weight[-1, 0] = original

            adapter.infer("The capital of France is", session_id="session")
            self.assertTrue(controller.apply_checkpoint(candidate.path, sha256=candidate.sha256))
            promoted = state.validated_checkpoint
            self.assertEqual(promoted.sha256, candidate.sha256)
            self.assertEqual(state.model_revision, f"sha256:{candidate.sha256}")
            self.assertEqual(state.maintenance_history[-1]["operations"][-1]["status"], "success")
            self.assertAlmostEqual(position_weight[-1, 0].item(), original + 0.125)
            self.assertEqual(state.session_cache_bytes, 0)

            candidate.path.write_bytes(b"checkpoint data corrupted after approval")
            with self.assertRaisesRegex(RuntimeError, "recovery failed"):
                controller.apply_checkpoint(candidate.path, sha256=candidate.sha256)
            self.assertEqual(
                state.maintenance_history[-1]["operations"][-1]["rollback"], "failed"
            )
            self.assertTrue(state.recovery_required)
            self.assertFalse(adapter.wake_model())
            with self.assertRaisesRegex(RuntimeError, "recovery failed"):
                adapter.infer("Paris")
