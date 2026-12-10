"""Host-driven trigger polling for the local sleep controller."""

from dataclasses import dataclass
from enum import Enum
from math import isfinite
from pathlib import Path
from threading import RLock
from time import perf_counter
from typing import TYPE_CHECKING, Any, Dict, Optional, Sequence, Tuple, Union

from .evaluation import fixed_probe_losses, require_finite_tensors
from .model_state import SleepMode
from .performance_monitor import FixedProbeMonitor
from .training import BatchSampler, Observation, validate_observations

if TYPE_CHECKING:
    from .sleep_controller import AISleepController


class SleepTrigger(Enum):
    SCHEDULED = "scheduled"
    PERFORMANCE_DEGRADATION = "performance_degradation"
    ANOMALY_DETECTED = "anomaly_detected"
    DRIFT_DETECTED = "drift_detected"
    MANUAL = "manual"
    MEMORY_PRESSURE = "memory_pressure"
    IDLE_TIMEOUT = "idle_timeout"
    KNOWLEDGE_ACCUMULATION = "knowledge_accumulation"


TRAINING_TRIGGERS = (
    SleepTrigger.PERFORMANCE_DEGRADATION,
    SleepTrigger.DRIFT_DETECTED,
    SleepTrigger.KNOWLEDGE_ACCUMULATION,
)
PRIORITY = (
    SleepTrigger.ANOMALY_DETECTED,
    *TRAINING_TRIGGERS,
    SleepTrigger.MANUAL,
    SleepTrigger.MEMORY_PRESSURE,
    SleepTrigger.IDLE_TIMEOUT,
    SleepTrigger.SCHEDULED,
)


@dataclass(frozen=True)
class QueuedConsolidation:
    observations: Tuple[Observation, ...]
    validation: Tuple[Tuple[str, str], ...]
    checkpoint_dir: Path
    steps: int
    seed: int
    batch_sampler: Optional[BatchSampler] = None
    layer_norm_batches: Optional[Sequence[dict]] = None


class MeasuredSleep:
    """Sample due conditions and defer their actions until inference has drained."""

    def __init__(self, controller: "AISleepController") -> None:
        self.controller = controller
        self.enabled = False
        self._gate = RLock()
        self._pending: Dict[SleepTrigger, Dict[str, Any]] = {}
        self._training: Optional[QueuedConsolidation] = None
        self._training_failed = False
        self._probes = FixedProbeMonitor()
        self._probe_interval = 60.0
        self._probe_requested = False
        self._scheduled_interval: Optional[float] = None
        self._scheduled_mode = SleepMode.LIGHT_SLEEP
        self._next_probe = self._last_scheduled = self._last_request = perf_counter()
        self._idle_served = False

    @property
    def pending(self) -> Tuple[SleepTrigger, ...]:
        with self._gate:
            return tuple(self._pending)

    @property
    def reservation_pending(self) -> bool:
        # This check also runs under the model lock, so it must not take the policy gate.
        return bool(self._pending)

    def configure(
        self,
        *,
        probe_interval: float = 60.0,
        scheduled_interval: Optional[float] = None,
        scheduled_mode: SleepMode = SleepMode.LIGHT_SLEEP,
    ) -> None:
        for interval in (probe_interval, scheduled_interval):
            if interval is not None and (not isfinite(interval) or interval <= 0):
                raise ValueError("Sleep polling intervals must be finite and positive")
        if scheduled_mode not in (SleepMode.LIGHT_SLEEP, SleepMode.DEEP_SLEEP):
            raise ValueError("Scheduled maintenance requires light or deep sleep")
        with self._gate:
            self._probe_interval = probe_interval
            self._scheduled_interval = scheduled_interval
            self._scheduled_mode = scheduled_mode
            now = perf_counter()
            self._next_probe = now + probe_interval
            self._last_scheduled = now
            self._pending.pop(SleepTrigger.SCHEDULED, None)

    def set_enabled(self, enabled: bool) -> None:
        with self._gate:
            if enabled and not self.enabled:
                now = perf_counter()
                self.note_activity()
                self._last_scheduled = now
                self._next_probe = now + self._probe_interval
            if not enabled:
                self._pending.clear()
                self._probe_requested = False
                self._probes.reset_streaks()
            self.enabled = enabled

    def note_activity(self) -> None:
        self._last_request = perf_counter()
        self._idle_served = False

    def stage_consolidation(
        self,
        observations: Sequence[Observation],
        validation: Sequence[Tuple[str, str]],
        *,
        checkpoint_dir: Union[str, Path],
        steps: int = 100,
        seed: int = 42,
        batch_sampler: Optional[BatchSampler] = None,
        layer_norm_batches: Optional[Sequence[dict]] = None,
    ) -> None:
        """Stage the complete set of approved new examples for one deep cycle."""
        if not isinstance(steps, int) or not 1 <= steps <= 100:
            raise ValueError("A deep sleep must use 1 to 100 training steps")
        checkpoint = Path(checkpoint_dir).resolve()
        if checkpoint.exists():
            raise FileExistsError(f"Adapter checkpoint already exists: {checkpoint}")
        rows, probes = tuple(observations), tuple(validation)
        with self._gate:
            validate_observations(rows, self.controller.replay_observations, probes)
            self._training = QueuedConsolidation(rows, probes, checkpoint, steps, seed, batch_sampler, layer_norm_batches)
            self._training_failed = False

    def poll(self, *, force_probe: bool = False) -> Optional[SleepTrigger]:
        """Take due measurements, run at most one cycle, and report the primary cause."""
        if not self.enabled or not self._gate.acquire(blocking=False):
            return None
        controller = self.controller
        try:
            if not self.enabled or controller.model_state.recovery_required:
                return None
            self._probe_requested = self._probe_requested or force_probe
            now = perf_counter()
            thresholds = controller.trigger_thresholds
            training = None if self._training_failed else self._training
            if self._scheduled_interval is not None:
                elapsed = now - self._last_scheduled
                if elapsed >= self._scheduled_interval:
                    self._queue(SleepTrigger.SCHEDULED, elapsed_seconds=elapsed,
                                interval_seconds=self._scheduled_interval)
            if training is not None:
                minimum = thresholds[SleepTrigger.KNOWLEDGE_ACCUMULATION]
                if len(training.observations) >= minimum:
                    self._queue(SleepTrigger.KNOWLEDGE_ACCUMULATION,
                                approved_examples=len(training.observations), threshold=minimum)
            if controller._maintenance_lock.locked() or not controller._model_lock.acquire(blocking=False):
                return None
            try:
                if controller._active_inference or controller._maintenance_lock.locked():
                    return None
                controller._invalidate_stale_caches()
                if self._probe_requested or now >= self._next_probe:
                    self._probe_requested = False
                    self._next_probe = now + self._probe_interval
                    self._measure_probes(training is not None)

                idle = now - self._last_request
                timeout = thresholds[SleepTrigger.IDLE_TIMEOUT]
                if not self._idle_served and idle >= timeout:
                    self._queue(SleepTrigger.IDLE_TIMEOUT, idle_seconds=idle, threshold=timeout)
                else:
                    self._pending.pop(SleepTrigger.IDLE_TIMEOUT, None)

                if any(
                    cache.tensor_bytes and not cache.active
                    for cache in controller.model_state.session_caches.values()
                ):
                    self._measure_memory()
                else:
                    self._pending.pop(SleepTrigger.MEMORY_PRESSURE, None)

                trigger = next((item for item in PRIORITY if item in self._pending), None)
                if trigger is None:
                    return None
                return self._dispatch(trigger, training)
            finally:
                controller._model_lock.release()
        finally:
            self._gate.release()

    def queue_manual(self, mode: SleepMode, duration: Optional[float]) -> None:
        if mode not in (SleepMode.LIGHT_SLEEP, SleepMode.DEEP_SLEEP):
            raise ValueError("Maintenance requires a light or deep sleep mode")
        with self._gate:
            self._queue(SleepTrigger.MANUAL, requested_mode=mode.value, duration=duration)

    def _queue(self, trigger: SleepTrigger, **measurements: Any) -> None:
        self._pending.setdefault(trigger, {
            "queued_at": perf_counter(),
            "queued_during_inference": self.controller._active_inference,
            **measurements,
        })

    def _measure_probes(self, can_train: bool) -> None:
        controller = self.controller
        try:
            require_finite_tensors(dict(controller.model.named_parameters()))
        except ValueError as error:
            self._queue(SleepTrigger.ANOMALY_DETECTED, reason=str(error))
            return

        losses = fixed_probe_losses(controller.model, controller.tokenizer)
        thresholds = controller.trigger_thresholds
        reading = self._probes.observe(
            losses, thresholds[SleepTrigger.PERFORMANCE_DEGRADATION],
            thresholds[SleepTrigger.DRIFT_DETECTED],
        )
        if controller.performance_monitor is not None:
            controller.performance_monitor.track_metric("fixed_probe_loss", reading["loss"])
        for trigger, streak in (
            (SleepTrigger.PERFORMANCE_DEGRADATION, "degradation_streak"),
            (SleepTrigger.DRIFT_DETECTED, "drift_streak"),
        ):
            if can_train and reading[streak] >= 3:
                self._queue(trigger, **reading, threshold=thresholds[trigger])

    def _cuda_memory_info(self) -> Optional[Tuple[int, int]]:
        if self.controller.model.device.type != "cuda":
            return None
        import torch

        return torch.cuda.mem_get_info(self.controller.model.device)

    def _measure_memory(self) -> None:
        memory = self._cuda_memory_info()
        if memory is None:
            self._pending.pop(SleepTrigger.MEMORY_PRESSURE, None)
            return
        free, total = memory
        ratio = (total - free) / total
        threshold = self.controller.trigger_thresholds[SleepTrigger.MEMORY_PRESSURE]
        if ratio >= threshold:
            self._queue(SleepTrigger.MEMORY_PRESSURE, used_fraction=ratio,
                        total_bytes=total, free_bytes=free, threshold=threshold)
        else:
            self._pending.pop(SleepTrigger.MEMORY_PRESSURE, None)

    def _dispatch(self, trigger: SleepTrigger, training: Optional[QueuedConsolidation]) -> Optional[SleepTrigger]:
        controller = self.controller
        causes = [trigger]
        if trigger in TRAINING_TRIGGERS:
            if training is None:
                for cause in TRAINING_TRIGGERS:
                    self._pending.pop(cause, None)
                return None
            causes = [cause for cause in TRAINING_TRIGGERS if cause in self._pending]
        mode = (
            self._scheduled_mode
            if trigger == SleepTrigger.SCHEDULED
            else controller._determine_sleep_mode(trigger)
        )
        duration = None
        if trigger == SleepTrigger.MANUAL:
            request = self._pending[trigger]
            mode = SleepMode(request["requested_mode"])
            duration = request["duration"]
        measurements = {cause.value: self._pending[cause] for cause in causes}
        use_training = (
            mode == SleepMode.DEEP_SLEEP
            and training is not None
            and trigger not in (SleepTrigger.ANOMALY_DETECTED, SleepTrigger.MANUAL)
        )
        cycles_before = len(controller.model_state.maintenance_history)
        try:
            if use_training:
                started = controller.consolidate(
                    training.observations, training.validation, checkpoint_dir=training.checkpoint_dir,
                    steps=training.steps, seed=training.seed, trigger=trigger,
                    measurements=measurements, batch_sampler=training.batch_sampler,
                    layer_norm_batches=training.layer_norm_batches,
                )
            else:
                started = controller._run_real_sleep(
                    trigger, mode, duration=duration, measurements=measurements
                )
        except Exception:
            if len(controller.model_state.maintenance_history) == cycles_before:
                raise
            # The transaction has already recorded the failure and guarded the model.
            self._training_failed = self._training_failed or use_training
            started = True
        else:
            if started and use_training and self._training is training:
                self._training = None

        if not started:
            return None
        for cause in causes:
            self._pending.pop(cause, None)
        if trigger == SleepTrigger.IDLE_TIMEOUT:
            self._idle_served = True
        if trigger == SleepTrigger.SCHEDULED:
            self._last_scheduled = perf_counter()
        if mode == SleepMode.DEEP_SLEEP:
            self._probes.reset_streaks()
            for cause in TRAINING_TRIGGERS:
                self._pending.pop(cause, None)
        return trigger
