"""Exercise measured triggers on a disposable, offline GPT-2 workload."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
from threading import Event
from time import sleep
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ai_sleep.huggingface_integration import GPT2_MODEL_REVISION, create_sleep_enabled_model
from ai_sleep.model_state import SleepMode
from ai_sleep.sleep_controller import SleepTrigger
from ai_sleep.training import Observation


PROMPT = "The capital of France is"
VALIDATION = [("Which color does Elmford use for its town badge?", "blue")]


def local_adapter(path):
    adapter = create_sleep_enabled_model(
        path, execution_mode="real", revision=GPT2_MODEL_REVISION, local_files_only=True
    )
    adapter.controller.measured_sleep.configure(probe_interval=3600)
    adapter.enable_sleep_cycles()
    return adapter


def event(adapter, expected, *, completed=True):
    report = adapter.controller.model_state.maintenance_history[-1]
    if report["trigger"] != expected.value:
        raise AssertionError(f"Expected {expected.value}, got {report}")
    if completed and report["status"] != "completed":
        raise AssertionError(report)
    if adapter.controller.model_state.current_mode != SleepMode.AWAKE:
        raise AssertionError("Healthy model did not wake after maintenance")
    print(f"{report['trigger']} -> {report['mode']} -> awake ({report['status']})", flush=True)
    return report


def stage(adapter, root, name, count):
    rows = [
        Observation(
            f"According to entry {i} of the fictional Elmford register, what color is its badge?",
            "blue", f"synthetic-elmford-register/{i}", approved=True,
        )
        for i in range(count)
    ]
    adapter.controller.measured_sleep.stage_consolidation(
        rows, VALIDATION, checkpoint_dir=root / name, steps=20, seed=42
    )


def timers_and_memory(path):
    adapter = local_adapter(path)
    controller = adapter.controller
    policy = controller.measured_sleep
    adapter.infer(PROMPT, session_id="first")
    adapter.infer(PROMPT, session_id="second")
    controller.set_trigger_threshold(SleepTrigger.IDLE_TIMEOUT, 0.1)
    sleep(0.15)
    assert adapter.poll_sleep_triggers() == SleepTrigger.IDLE_TIMEOUT
    idle = event(adapter, SleepTrigger.IDLE_TIMEOUT)
    assert adapter.poll_sleep_triggers() is None
    controller.set_trigger_threshold(SleepTrigger.IDLE_TIMEOUT, 3600)

    forward_started, release_forward = Event(), Event()
    forward = adapter.model.forward

    def hold_forward(*args, **kwargs):
        forward_started.set()
        if not release_forward.wait(10):
            raise TimeoutError("The workload did not release the forward pass")
        return forward(*args, **kwargs)

    with ThreadPoolExecutor(max_workers=1) as workers, patch.object(
        adapter.model, "forward", side_effect=hold_forward
    ):
        request = workers.submit(adapter.infer, PROMPT, session_id="scheduled-request")
        try:
            assert forward_started.wait(10)
            policy.configure(
                probe_interval=3600, scheduled_interval=0.1,
                scheduled_mode=SleepMode.LIGHT_SLEEP,
            )
            sleep(0.15)
            assert adapter.poll_sleep_triggers(force_probe=True) is None
            assert SleepTrigger.SCHEDULED in policy.pending
            assert not request.done()
            try:
                adapter.infer("This request must wait for maintenance.")
            except RuntimeError as error:
                assert "pending maintenance" in str(error)
            else:
                raise AssertionError("An inference request overtook queued maintenance")
        finally:
            release_forward.set()
        assert request.result(timeout=10).logits is not None
    scheduled = event(adapter, SleepTrigger.SCHEDULED)
    assert scheduled["trigger_measurements"]["scheduled"]["queued_during_inference"]
    assert len(controller.performance_monitor.metrics["fixed_probe_loss"]) == 1
    scheduled["deferred_probe_sampled_after_inference"] = True
    policy.configure(probe_interval=3600)

    def request_manual_sleep(*args, **kwargs):
        prior_cycles = len(controller.model_state.maintenance_history)
        assert adapter.initiate_light_sleep()
        assert SleepTrigger.MANUAL in policy.pending
        assert len(controller.model_state.maintenance_history) == prior_cycles
        return forward(*args, **kwargs)

    with patch.object(adapter.model, "forward", side_effect=request_manual_sleep):
        adapter.infer(PROMPT)
    manual = event(adapter, SleepTrigger.MANUAL)
    assert manual["trigger_measurements"]["manual"]["queued_during_inference"]
    adapter.infer(PROMPT, session_id="inactive")
    adapter.infer(PROMPT, session_id="active", active=True)
    assert adapter.poll_sleep_triggers() is None  # No CUDA telemetry from the CPU model.
    with patch.object(policy, "_cuda_memory_info", return_value=(101, 1000)):
        assert adapter.poll_sleep_triggers() is None
    with patch.object(policy, "_cuda_memory_info", return_value=(100, 1000)):
        assert adapter.poll_sleep_triggers() == SleepTrigger.MEMORY_PRESSURE
    memory = event(adapter, SleepTrigger.MEMORY_PRESSURE)
    assert memory["operations"][-1]["evicted_sessions"] == ["inactive"]
    memory["verification_source"] = "injected CUDA reading, real CPU cache eviction"
    return {"idle": idle, "scheduled": scheduled, "manual": manual, "memory_pressure": memory}


def drift_workload(path, root, scale, expected):
    import torch

    adapter = local_adapter(path)
    assert adapter.poll_sleep_triggers(force_probe=True) is None
    adapter.infer(PROMPT)
    # Perturb a disposable local model so the fixed probe measures a real loss change.
    with torch.no_grad():
        adapter.model.transformer.ln_f.weight.mul_(scale)
        adapter.model.transformer.ln_f.bias.mul_(scale)
    stage(adapter, root, expected.value, 12)
    for _ in range(2):
        adapter.infer(PROMPT)
        assert adapter.poll_sleep_triggers(force_probe=True) is None
    adapter.infer(PROMPT)
    assert adapter.poll_sleep_triggers(force_probe=True) == expected
    report = event(adapter, expected)
    reasons = report["trigger_measurements"]
    assert reasons["drift_detected"]["drift_streak"] == 3
    assert reasons["drift_detected"]["p_value"] < 0.05
    if expected == SleepTrigger.PERFORMANCE_DEGRADATION:
        assert reasons["performance_degradation"]["degradation_streak"] == 3
    else:
        assert reasons["drift_detected"]["loss"] < 1.15 * reasons["drift_detected"]["baseline_loss"]
    report["controlled_final_norm_scale"] = scale
    return report


def knowledge_workload(path, root):
    adapter = local_adapter(path)
    adapter.infer(PROMPT)
    stage(adapter, root, "knowledge", 99)
    assert adapter.poll_sleep_triggers() is None
    stage(adapter, root, "knowledge", 100)
    assert adapter.poll_sleep_triggers() == SleepTrigger.KNOWLEDGE_ACCUMULATION
    report = event(adapter, SleepTrigger.KNOWLEDGE_ACCUMULATION)
    assert report["trigger_measurements"]["knowledge_accumulation"]["approved_examples"] == 100
    assert len(adapter.controller.replay_observations) == 100
    return report


def anomaly_workload(path, root):
    import torch

    adapter = local_adapter(path)
    controller = adapter.controller
    expected = adapter.infer(PROMPT).logits
    controller.save_checkpoint(root / "before-anomaly.pt")
    with torch.no_grad():
        adapter.model.transformer.ln_f.weight[0] = float("nan")
    assert adapter.poll_sleep_triggers(force_probe=True) == SleepTrigger.ANOMALY_DETECTED
    report = event(adapter, SleepTrigger.ANOMALY_DETECTED)
    assert report["operations"][-1]["rollback"] == "restored"
    restored = adapter.infer(PROMPT).logits
    torch.testing.assert_close(expected, restored, rtol=1e-4, atol=1e-4)
    report["restored_logits_max_absolute_error"] = (expected - restored).abs().max().item()

    controller.model_state.validated_checkpoint = None
    with torch.no_grad():
        adapter.model.transformer.ln_f.weight[0] = float("nan")
    assert adapter.poll_sleep_triggers(force_probe=True) == SleepTrigger.ANOMALY_DETECTED
    try:
        adapter.infer(PROMPT)
    except RuntimeError as error:
        assert "recovery failed" in str(error)
    else:
        raise AssertionError("Inference ran after a failed anomaly recovery")
    report = dict(report)
    report["without_checkpoint"] = controller.model_state.maintenance_history[-1]
    assert report["without_checkpoint"]["operations"][-1]["rollback"] == "failed"
    return report


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results = {"runtime": "local CPU GPT-2", "events": {}}

    def capture(name, workload, *params):
        results["events"][name] = workload(args.model_path, *params)
        args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    capture("timers_and_memory", timers_and_memory)
    capture("drift", drift_workload, args.checkpoint_dir, 0.8, SleepTrigger.DRIFT_DETECTED)
    capture("degradation", drift_workload, args.checkpoint_dir, 0.7, SleepTrigger.PERFORMANCE_DEGRADATION)
    capture("knowledge", knowledge_workload, args.checkpoint_dir)
    capture("anomaly", anomaly_workload, args.checkpoint_dir)


if __name__ == "__main__":
    main()
