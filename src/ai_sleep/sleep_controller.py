"""
AISleepController: Orchestrator for language model sleep cycles.

This module provides the main controller for managing sleep cycles, coordinating
light and deep sleep modes, and applying optimization strategies to language models.
"""

from contextlib import contextmanager
from datetime import datetime, timedelta
from enum import Enum
from math import log1p
from pathlib import Path
from threading import Lock, RLock, get_ident
from time import perf_counter
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np

from .evaluation import (
    evaluate_probe,
    load_checkpoint,
    require_finite_tensors,
    verify_probe_restored,
    write_checkpoint,
)
from .model_state import LMModelState, ModelCheckpoint, SleepMode
from .performance_monitor import LMPerformanceMonitor, PerformanceAlert
from .sleep_triggers import MeasuredSleep, SleepTrigger
from .training import BatchSampler, Observation, consolidate_model


class OptimizationStrategy(Enum):
    """Optimization strategies available during sleep modes."""

    GRADIENT_CLIPPING = "gradient_clipping"
    ATTENTION_HEAD_PRUNING = "attention_head_pruning"
    KV_CACHE_MANAGEMENT = "kv_cache_management"
    SEMANTIC_CONSOLIDATION = "semantic_consolidation"
    LAYER_NORM_RECALIBRATION = "layer_norm_recalibration"
    SECURITY_PATCHING = "security_patching"
    ADAPTIVE_LEARNING_RATE = "adaptive_learning_rate"


class AISleepController:
    """
    Main controller for orchestrating AI sleep cycles.

    This class coordinates light and deep sleep modes, applies various optimization
    strategies, manages contextual triggers, and integrates with HuggingFace models.

    The controller implements a state machine for sleep cycles with the following modes:
    - AWAKE: Normal operation mode
    - LIGHT_SLEEP: Quick optimizations (gradient clipping, KV cache management)
    - DEEP_SLEEP: Intensive optimizations (pruning, consolidation, recalibration)

    Attributes:
        model_id (str): Identifier for the controlled model
        model_state (LMModelState): State manager for the model
        performance_monitor (LMPerformanceMonitor): Performance tracking

    Example:
        >>> controller = AISleepController("gpt-neo-125M", execution_mode="mock")
        >>> controller.configure_light_sleep(duration=300, strategies=[...])
        >>> controller.initiate_sleep(SleepTrigger.SCHEDULED)
    """

    def __init__(
        self,
        model_id: str,
        enable_monitoring: bool = True,
        auto_adapt: bool = True,
        *,
        model: Any = None,
        tokenizer: Any = None,
        execution_mode: str = "mock",
        model_revision: Optional[str] = None,
    ):
        """
        Initialize AI Sleep Controller.

        Args:
            model_id: Unique identifier for the model
            enable_monitoring: Whether to enable performance monitoring
            auto_adapt: Whether to enable adaptive learning
            model: Loaded causal language model for real execution
            tokenizer: Tokenizer for the loaded model
            execution_mode: "real" for local inference or "mock" for simulation
            model_revision: Revision of the loaded model
        """
        if execution_mode not in ("real", "mock"):
            raise ValueError("execution_mode must be 'real' or 'mock'")
        if execution_mode == "real" and (model is None or tokenizer is None):
            raise ValueError("Real execution requires a loaded model and tokenizer")

        self.model_id = model_id
        self.model = model
        self.tokenizer = tokenizer
        self.execution_mode = execution_mode
        self.model_state = LMModelState(model_id=model_id, model_revision=model_revision)
        self.enable_monitoring = enable_monitoring
        self.auto_adapt = auto_adapt
        self._model_lock = RLock()
        self._maintenance_lock = Lock()
        self._active_inference = False
        self._inference_thread: Optional[int] = None
        self._parameter_versions = None
        self._validated_probe: Optional[Tuple[float, Any]] = None
        self.base_model_revision = model_revision
        self.adapter_checkpoint: Optional[Path] = None
        self.replay_observations: Tuple[Observation, ...] = ()

        # Performance monitoring
        if enable_monitoring:
            self.performance_monitor = LMPerformanceMonitor(model_id=model_id)
            if self.execution_mode == "mock":
                self.performance_monitor.register_alert_callback(
                    self._handle_performance_alert
                )
        else:
            self.performance_monitor = None

        # Sleep configuration
        self.light_sleep_config: Dict[str, Any] = {
            "duration": 300,  # seconds
            "strategies": [
                OptimizationStrategy.GRADIENT_CLIPPING,
                OptimizationStrategy.KV_CACHE_MANAGEMENT,
            ],
            "gradient_clip_norm": 1.0,
            "kv_cache_retention": 0.8,  # Retain 80% of cache
        }

        self.deep_sleep_config: Dict[str, Any] = {
            "duration": 1800,  # seconds
            "strategies": [
                OptimizationStrategy.ATTENTION_HEAD_PRUNING,
                OptimizationStrategy.SEMANTIC_CONSOLIDATION,
                OptimizationStrategy.LAYER_NORM_RECALIBRATION,
            ],
            "pruning_threshold": 0.1,  # Prune heads with importance < 10%
            "consolidation_batch_size": 1000,
            "recalibration_epsilon": 1e-5,
        }

        # Trigger thresholds
        self.trigger_thresholds: Dict[SleepTrigger, Any] = {
            SleepTrigger.PERFORMANCE_DEGRADATION: 0.15,  # 15% degradation
            SleepTrigger.ANOMALY_DETECTED: 1,  # Any anomaly
            SleepTrigger.DRIFT_DETECTED: 0.05,  # p-value < 0.05
            SleepTrigger.MEMORY_PRESSURE: 0.9,  # 90% memory usage
            SleepTrigger.IDLE_TIMEOUT: 3600,  # 1 hour
            SleepTrigger.KNOWLEDGE_ACCUMULATION: 100,
        }
        self.measured_sleep = MeasuredSleep(self)

        # Adaptive learning
        self.learning_rate = 0.001
        self.learning_rate_schedule: List[Tuple[int, float]] = []
        self.adaptive_history: List[Dict[str, Any]] = []

        # Security
        self.security_patches_applied: List[Dict[str, Any]] = []
        self.vulnerability_checks: List[str] = [
            "gradient_explosion",
            "attention_collapse",
            "cache_overflow",
        ]

        # Callbacks
        self.sleep_callbacks: Dict[str, List[Callable]] = {
            "on_sleep_start": [],
            "on_sleep_end": [],
            "on_optimization_complete": [],
        }

        # Statistics
        self.total_sleep_cycles = 0
        self.total_light_sleep_time = 0.0
        self.total_deep_sleep_time = 0.0
        self.last_sleep_time: Optional[datetime] = None

    def configure_light_sleep(
        self,
        duration: Optional[int] = None,
        strategies: Optional[List[OptimizationStrategy]] = None,
        **kwargs,
    ) -> None:
        """
        Configure light sleep mode parameters.

        Args:
            duration: Sleep duration in seconds
            strategies: List of optimization strategies to apply
            **kwargs: Additional strategy-specific parameters
        """
        if duration is not None:
            self.light_sleep_config["duration"] = duration
        if strategies is not None:
            self.light_sleep_config["strategies"] = strategies
        self.light_sleep_config.update(kwargs)

    def configure_deep_sleep(
        self,
        duration: Optional[int] = None,
        strategies: Optional[List[OptimizationStrategy]] = None,
        **kwargs,
    ) -> None:
        """
        Configure deep sleep mode parameters.

        Args:
            duration: Sleep duration in seconds
            strategies: List of optimization strategies to apply
            **kwargs: Additional strategy-specific parameters
        """
        if duration is not None:
            self.deep_sleep_config["duration"] = duration
        if strategies is not None:
            self.deep_sleep_config["strategies"] = strategies
        self.deep_sleep_config.update(kwargs)

    def set_trigger_threshold(self, trigger: SleepTrigger, threshold: Any) -> None:
        """
        Set threshold for a specific sleep trigger.

        Args:
            trigger: Sleep trigger type
            threshold: Threshold value
        """
        self.trigger_thresholds[trigger] = threshold

    def register_callback(self, event: str, callback: Callable) -> None:
        """
        Register a callback for sleep cycle events.

        Args:
            event: Event name (on_sleep_start, on_sleep_end, on_optimization_complete)
            callback: Callback function
        """
        if event in self.sleep_callbacks:
            self.sleep_callbacks[event].append(callback)

    def initiate_sleep(
        self,
        trigger: SleepTrigger,
        mode: Optional[SleepMode] = None,
        *,
        duration: Optional[float] = None,
    ) -> bool:
        """
        Initiate a sleep cycle.

        Args:
            trigger: Reason for initiating sleep
            mode: Specific sleep mode (auto-determined if None)
            duration: Real maintenance budget in seconds

        Returns:
            True if sleep was initiated successfully
        """
        # Determine sleep mode if not specified
        if mode is None:
            mode = self._determine_sleep_mode(trigger)
        if self.execution_mode == "real":
            if (
                trigger == SleepTrigger.MANUAL
                and self.measured_sleep.enabled
                and self._inference_thread == get_ident()
            ):
                self.measured_sleep.queue_manual(mode, duration)
                return True
            return self._run_real_sleep(
                trigger, mode, duration=duration,
                measurements={trigger.value: {"requested_mode": mode.value}},
            )

        # Transition to transitioning state
        try:
            self.model_state.transition_to(SleepMode.TRANSITIONING)
        except ValueError as e:
            return False

        # Execute callbacks
        for callback in self.sleep_callbacks["on_sleep_start"]:
            callback(mode, trigger)

        # Transition to target sleep mode
        self.model_state.transition_to(mode)
        self.last_sleep_time = datetime.now()

        if mode == SleepMode.LIGHT_SLEEP:
            self._execute_light_sleep()
        elif mode == SleepMode.DEEP_SLEEP:
            self._execute_deep_sleep()

        self.total_sleep_cycles += 1

        return True

    @contextmanager
    def inference_access(self, *, record_activity: bool = True):
        """Reserve access to the model for one inference request."""
        busy_message = "Inference requires an awake model without pending maintenance"
        if self.model_state.recovery_required:
            raise RuntimeError("Inference blocked because checkpoint recovery failed")
        if self._maintenance_lock.locked() or self.measured_sleep.reservation_pending:
            raise RuntimeError(busy_message)
        with self._model_lock:
            if self.model_state.recovery_required:
                raise RuntimeError("Inference blocked because checkpoint recovery failed")
            if (
                self._maintenance_lock.locked()
                or self.measured_sleep.reservation_pending
                or self._active_inference
                or self.model_state.current_mode != SleepMode.AWAKE
            ):
                raise RuntimeError(busy_message)
            self._active_inference = True
            self._inference_thread = get_ident()
            try:
                self._invalidate_stale_caches()
                yield
            finally:
                if record_activity:
                    self.measured_sleep.note_activity()
                self._inference_thread = None
                self._active_inference = False

    def _invalidate_stale_caches(self) -> None:
        versions = tuple(
            (id(param), param._version, param.data_ptr(), param.device, param.dtype)
            for param in self.model.parameters()
        )
        if versions != self._parameter_versions:
            self.model_state.invalidate_session_caches()
            self._parameter_versions = versions

    def save_checkpoint(self, path: Union[str, Path]) -> ModelCheckpoint:
        """Save the current validated model as the rollback point."""
        if self.execution_mode != "real":
            raise RuntimeError("Checkpoints require real execution mode")
        with self.inference_access(record_activity=False):
            self.model.eval()
            require_finite_tensors(self.model.state_dict())
            probe = evaluate_probe(self.model, self.tokenizer)
            checkpoint = write_checkpoint(
                self.model, Path(path), self.model_state.model_revision
            )
            self.model_state.validated_checkpoint = checkpoint
            self._validated_probe = probe
            return checkpoint

    def apply_checkpoint(self, path: Union[str, Path], *, sha256: str) -> bool:
        """Try a candidate during deep sleep and restore the saved model on rejection."""
        if self.execution_mode != "real":
            raise RuntimeError("Checkpoints require real execution mode")
        digest = sha256.lower()
        candidate = ModelCheckpoint(Path(path).resolve(), digest, f"sha256:{digest}")
        return self._run_real_sleep(SleepTrigger.MANUAL, SleepMode.DEEP_SLEEP, candidate)

    def consolidate(
        self,
        observations: Sequence[Observation],
        validation: Sequence[Tuple[str, str]],
        *,
        checkpoint_dir: Union[str, Path],
        steps: int = 100,
        seed: int = 42,
        duration: Optional[float] = None,
        trigger: SleepTrigger = SleepTrigger.MANUAL,
        measurements: Optional[Dict[str, Any]] = None,
        batch_sampler: Optional[BatchSampler] = None,
        layer_norm_batches: Optional[Sequence[dict]] = None,
    ) -> bool:
        """Train and validate a local LoRA candidate during exclusive deep sleep."""
        if self.execution_mode != "real":
            raise RuntimeError("Consolidation requires real execution mode")
        approved = tuple(observations)
        held_out = tuple(validation)
        path = Path(checkpoint_dir).resolve()

        def train_candidate(deadline: float, report: Dict[str, Any]) -> None:
            replay = self.replay_observations
            candidate, revision = consolidate_model(
                self.model, self.tokenizer, approved, replay, held_out, path,
                self.base_model_revision, steps=steps, seed=seed, deadline=deadline,
                report=report, batch_sampler=batch_sampler, layer_norm_batches=layer_norm_batches,
            )
            self.model = candidate
            self.adapter_checkpoint = path
            self.replay_observations = replay + approved
            self.model_state.model_revision = revision
            self.model_state.invalidate_session_caches()
            # Phase 2 state-dict checkpoints are tied to the previous model instance.
            self.model_state.validated_checkpoint = None
            self._validated_probe = None

        return self._run_real_sleep(
            trigger, SleepMode.DEEP_SLEEP, duration=duration,
            consolidation=train_candidate, measurements=measurements,
        )

    def _run_real_sleep(
        self,
        trigger: SleepTrigger,
        mode: SleepMode,
        candidate: Optional[ModelCheckpoint] = None,
        *,
        duration: Optional[float] = None,
        consolidation: Optional[Callable[[float, Dict[str, Any]], None]] = None,
        measurements: Optional[Dict[str, Any]] = None,
    ) -> bool:
        if mode not in (SleepMode.LIGHT_SLEEP, SleepMode.DEEP_SLEEP):
            raise ValueError("Maintenance requires a light or deep sleep mode")
        if not self._maintenance_lock.acquire(blocking=False):
            return False
        try:
            with self._model_lock:
                state = self.model_state
                if state.recovery_required:
                    raise RuntimeError("Maintenance blocked because checkpoint recovery failed")
                if self._active_inference or state.current_mode != SleepMode.AWAKE:
                    return False
                self._invalidate_stale_caches()
                config = (
                    self.light_sleep_config
                    if mode == SleepMode.LIGHT_SLEEP
                    else self.deep_sleep_config
                )
                started = perf_counter()
                deadline = started + (config["duration"] if duration is None else duration)
                operations: List[Dict[str, Any]] = []
                report: Dict[str, Any] = {
                    "mode": mode.value,
                    "trigger": trigger.value,
                    "trigger_measurements": measurements or {},
                    "model_revision_before": state.model_revision,
                    "status": "failed",
                    "operations": operations,
                }
                state.transition_to(SleepMode.TRANSITIONING)
                state.transition_to(mode)
                self.last_sleep_time = datetime.now()
                self.total_sleep_cycles += 1
                try:
                    for callback in self.sleep_callbacks["on_sleep_start"]:
                        callback(mode, trigger)
                    recovery = trigger == SleepTrigger.ANOMALY_DETECTED
                    for strategy in (() if recovery else config["strategies"]):
                        if consolidation is not None and strategy == OptimizationStrategy.SEMANTIC_CONSOLIDATION:
                            continue
                        operation = {"name": strategy.value, "status": "skipped"}
                        operations.append(operation)
                        if (
                            mode != SleepMode.LIGHT_SLEEP
                            or strategy != OptimizationStrategy.KV_CACHE_MANAGEMENT
                        ):
                            operation["reason"] = "Strategy unavailable in this real sleep mode"
                        elif perf_counter() >= deadline:
                            operation["reason"] = "Maintenance budget exhausted"
                        else:
                            self._evict_real_cache(config["kv_cache_retention"], operation)
                            if (
                                trigger == SleepTrigger.MEMORY_PRESSURE
                                and operation["status"] == "success"
                                and self.model.device.type == "cuda"
                            ):
                                import torch

                                with torch.cuda.device(self.model.device):
                                    torch.cuda.empty_cache()
                    if recovery:
                        operation = {"name": "integrity_recovery", "status": "failed"}
                        operations.append(operation)
                        self._restore_validated_checkpoint(operation)
                        operation["status"] = "success"
                    if candidate is not None:
                        operation = {"name": "checkpoint", "status": "failed"}
                        operations.append(operation)
                        self._apply_real_checkpoint(candidate, deadline, operation)
                    if consolidation is not None:
                        operation = {"name": OptimizationStrategy.SEMANTIC_CONSOLIDATION.value, "status": "failed"}
                        operations.append(operation)
                        try:
                            consolidation(deadline, operation)
                        except BaseException as error:
                            operation["reason"] = str(error)
                            raise
                        operation["status"] = "success"
                    self.model.eval()
                    report["status"] = "completed"
                except BaseException as error:
                    report["reason"] = str(error)
                    raise
                finally:
                    report["model_revision_after"] = state.model_revision
                    report["elapsed_seconds"] = perf_counter() - started
                    state.maintenance_history.append(report)
                    if not state.recovery_required:
                        self._finish_sleep()
                return True
        finally:
            self._maintenance_lock.release()

    def _evict_real_cache(self, retention: float, report: Dict[str, Any]) -> None:
        try:
            result = self.model_state.evict_session_caches(retention)
        except BaseException as error:
            report.update(status="failed", reason=str(error))
            raise
        report.update(result)
        if result["evicted_sessions"]:
            report["status"] = "success"
            for callback in self.sleep_callbacks["on_optimization_complete"]:
                callback(OptimizationStrategy.KV_CACHE_MANAGEMENT)
        elif result["target_met"]:
            report["reason"] = "Cache target already met"
        else:
            report["reason"] = "All remaining caches are active"

    def _apply_real_checkpoint(
        self, candidate: ModelCheckpoint, deadline: float, report: Dict[str, Any]
    ) -> None:
        state = self.model_state
        checkpoint = state.validated_checkpoint
        probe = self._validated_probe
        if checkpoint is None or probe is None:
            report["reason"] = "Save a validated checkpoint before applying a candidate"
            raise RuntimeError(report["reason"])

        report["baseline_loss"] = probe[0]
        try:
            if perf_counter() >= deadline:
                raise TimeoutError("Maintenance budget exhausted")
            load_checkpoint(self.model, candidate)
            self.model.eval()
            candidate_probe = evaluate_probe(self.model, self.tokenizer)
            report["candidate_loss"] = candidate_probe[0]
            if candidate_probe[0] > probe[0] + log1p(0.05):
                raise ValueError("Candidate perplexity regressed by more than 5% on the fixed probe")
            if perf_counter() >= deadline:
                raise TimeoutError("Candidate validation exceeded the maintenance budget")
        except BaseException as error:
            report["reason"] = str(error)
            self._restore_validated_checkpoint(report)
            raise

        state.model_revision = candidate.model_revision
        state.validated_checkpoint = candidate
        self._validated_probe = candidate_probe
        state.invalidate_session_caches()
        report["status"] = "success"

    def _restore_validated_checkpoint(self, report: Dict[str, Any]) -> None:
        state = self.model_state
        checkpoint = state.validated_checkpoint
        probe = self._validated_probe
        try:
            if checkpoint is None or probe is None:
                raise RuntimeError("No validated checkpoint is available")
            load_checkpoint(self.model, checkpoint)
            self.model.eval()
            verify_probe_restored(probe, evaluate_probe(self.model, self.tokenizer))
            state.model_revision = checkpoint.model_revision
            report["rollback"] = "restored"
        except BaseException as recovery_error:
            state.recovery_required = True
            report["rollback"] = "failed"
            report["recovery_error"] = str(recovery_error)
            raise RuntimeError(
                "Checkpoint recovery failed. Inference is blocked."
            ) from recovery_error
        finally:
            state.invalidate_session_caches()

    def wake_up(self) -> bool:
        """
        Wake the model from sleep mode.

        Returns:
            True if wake was successful
        """
        if self.execution_mode == "real":
            return (
                self.model_state.current_mode == SleepMode.AWAKE
                and not self.model_state.recovery_required
            )
        return self._finish_sleep()

    def _finish_sleep(self) -> bool:
        if self.model_state.current_mode == SleepMode.AWAKE:
            return True

        # Calculate sleep duration
        if self.last_sleep_time is not None:
            sleep_duration = (datetime.now() - self.last_sleep_time).total_seconds()
            if self.model_state.current_mode == SleepMode.LIGHT_SLEEP:
                self.total_light_sleep_time += sleep_duration
            elif self.model_state.current_mode == SleepMode.DEEP_SLEEP:
                self.total_deep_sleep_time += sleep_duration

        # Transition through transitioning state
        self.model_state.transition_to(SleepMode.TRANSITIONING)
        self.model_state.transition_to(SleepMode.AWAKE)

        # Execute callbacks
        for callback in self.sleep_callbacks["on_sleep_end"]:
            callback()

        return True

    def _determine_sleep_mode(self, trigger: SleepTrigger) -> SleepMode:
        """
        Determine appropriate sleep mode based on trigger.

        Args:
            trigger: Sleep trigger

        Returns:
            Recommended sleep mode
        """
        # Deep sleep for serious issues or scheduled maintenance
        deep_sleep_triggers = {SleepTrigger.DRIFT_DETECTED, SleepTrigger.SCHEDULED}
        if self.execution_mode == "real":
            deep_sleep_triggers.update((
                SleepTrigger.PERFORMANCE_DEGRADATION,
                SleepTrigger.ANOMALY_DETECTED,
                SleepTrigger.KNOWLEDGE_ACCUMULATION,
            ))

        if trigger in deep_sleep_triggers:
            return SleepMode.DEEP_SLEEP

        # Light sleep for minor issues
        return SleepMode.LIGHT_SLEEP

    def _execute_light_sleep(self) -> None:
        """Execute light sleep optimizations."""
        config = self.light_sleep_config

        for strategy in config["strategies"]:
            if strategy == OptimizationStrategy.GRADIENT_CLIPPING:
                self._apply_gradient_clipping(config.get("gradient_clip_norm", 1.0))
            elif strategy == OptimizationStrategy.KV_CACHE_MANAGEMENT:
                self._manage_kv_cache(config.get("kv_cache_retention", 0.8))
            elif strategy == OptimizationStrategy.ADAPTIVE_LEARNING_RATE:
                self._adjust_learning_rate()

            # Notify optimization complete
            for callback in self.sleep_callbacks["on_optimization_complete"]:
                callback(strategy)

    def _execute_deep_sleep(self) -> None:
        """Execute deep sleep optimizations."""
        config = self.deep_sleep_config

        for strategy in config["strategies"]:
            if strategy == OptimizationStrategy.ATTENTION_HEAD_PRUNING:
                self._prune_attention_heads(config.get("pruning_threshold", 0.1))
            elif strategy == OptimizationStrategy.SEMANTIC_CONSOLIDATION:
                self._consolidate_semantic_memory(
                    config.get("consolidation_batch_size", 1000)
                )
            elif strategy == OptimizationStrategy.LAYER_NORM_RECALIBRATION:
                self._recalibrate_layer_norms(config.get("recalibration_epsilon", 1e-5))
            elif strategy == OptimizationStrategy.SECURITY_PATCHING:
                self._apply_security_patches()

            # Notify optimization complete
            for callback in self.sleep_callbacks["on_optimization_complete"]:
                callback(strategy)

    def _apply_gradient_clipping(self, max_norm: float) -> None:
        """
        Apply gradient clipping optimization.

        Args:
            max_norm: Maximum gradient norm
        """
        norms = self.model_state.clip_gradients(max_norm=max_norm)

        # Record metrics
        if self.performance_monitor:
            avg_norm = np.mean(list(norms.values())) if norms else 0.0
            self.performance_monitor.track_metric("gradient_norm", avg_norm)

    def _manage_kv_cache(self, retention_ratio: float) -> None:
        """Exercise eviction against the legacy mock cache."""
        cache_size = len(self.model_state.kv_cache)

        if cache_size == 0:
            return

        # Clear oldest entries
        entries_to_clear = int(cache_size * (1 - retention_ratio))
        if entries_to_clear > 0:
            layer_ids = sorted(
                self.model_state.kv_cache.keys(),
                key=lambda k: self.model_state.kv_cache[k].get(
                    "timestamp", datetime.min
                ),
            )[:entries_to_clear]

            self.model_state.clear_kv_cache(layer_ids)

        # Record metrics
        if self.performance_monitor:
            new_size = len(self.model_state.kv_cache)
            self.performance_monitor.track_metric("kv_cache_size", new_size)

    def _prune_attention_heads(self, threshold: float) -> None:
        """
        Prune low-importance attention heads.

        Args:
            threshold: Importance threshold for pruning
        """
        # Simulate attention head importance calculation
        # In production, this would analyze actual attention patterns
        num_layers = 12  # Example: 12 layers
        num_heads = 12  # Example: 12 heads per layer

        pruned_count = 0

        for layer_id in range(num_layers):
            layer_name = f"layer_{layer_id}"

            # Simulate importance scores (would be calculated from actual model)
            importance_scores = np.random.random(num_heads)

            # Prune heads below threshold
            heads_to_prune = [
                i for i, score in enumerate(importance_scores) if score < threshold
            ]

            if heads_to_prune:
                self.model_state.prune_attention_heads(layer_name, heads_to_prune)
                pruned_count += len(heads_to_prune)

        # Record metrics
        if self.performance_monitor:
            self.performance_monitor.track_metric("pruned_heads", pruned_count)

    def _consolidate_semantic_memory(self, batch_size: int) -> None:
        """
        Consolidate semantic information during deep sleep.

        Args:
            batch_size: Number of items to process in consolidation
        """
        # Simulate semantic consolidation
        # In production, this would process and compress semantic representations
        consolidation_data = {
            "processed_items": batch_size,
            "compression_ratio": 0.7,
            "timestamp": datetime.now(),
        }

        self.model_state.consolidate_semantic_memory(
            f"consolidation_{self.total_sleep_cycles}", consolidation_data
        )

        # Record metrics
        if self.performance_monitor:
            self.performance_monitor.track_metric(
                "semantic_memory_size", len(self.model_state.semantic_memory)
            )

    def _recalibrate_layer_norms(self, epsilon: float) -> None:
        """
        Recalibrate layer normalization parameters.

        Args:
            epsilon: Small constant for numerical stability
        """
        # Simulate layer norm recalibration
        # In production, this would analyze and adjust actual layer norm parameters
        num_layers = 12

        for layer_id in range(num_layers):
            layer_name = f"layer_{layer_id}"

            # Simulate recalibrated parameters
            gamma = 1.0 + np.random.normal(0, 0.01)  # Small adjustment to scale
            beta = np.random.normal(0, 0.01)  # Small adjustment to shift

            self.model_state.update_layer_norm(layer_name, gamma, beta)

        # Record metrics
        if self.performance_monitor:
            self.performance_monitor.track_metric(
                "layer_norms_recalibrated", num_layers
            )

    def _apply_security_patches(self) -> None:
        """Apply security patches and vulnerability fixes."""
        patches_applied = []

        for vulnerability in self.vulnerability_checks:
            # Simulate vulnerability checks and patching
            # In production, this would perform actual security checks
            if np.random.random() > 0.8:  # 20% chance of vulnerability
                patch = {
                    "vulnerability": vulnerability,
                    "severity": np.random.choice(["low", "medium", "high"]),
                    "timestamp": datetime.now(),
                    "status": "patched",
                }
                patches_applied.append(patch)

        self.security_patches_applied.extend(patches_applied)

        # Record metrics
        if self.performance_monitor:
            self.performance_monitor.track_metric(
                "security_patches", len(patches_applied)
            )

    def _adjust_learning_rate(self) -> None:
        """Adjust learning rate adaptively based on performance."""
        if not self.auto_adapt or not self.performance_monitor:
            return

        # Get recent loss trend
        loss_trend = self.performance_monitor.get_metric_trend("loss", window=10)

        if len(loss_trend) < 5:
            return

        # Simple adaptive strategy: reduce if loss plateaued, increase if improving
        recent_improvement = loss_trend[-1] < np.mean(loss_trend[-5:])

        if recent_improvement:
            self.learning_rate *= 1.05  # Increase by 5%
        else:
            self.learning_rate *= 0.95  # Decrease by 5%

        # Clamp learning rate
        self.learning_rate = np.clip(self.learning_rate, 1e-6, 1e-1)

        self.learning_rate_schedule.append(
            (self.total_sleep_cycles, self.learning_rate)
        )

        # Record metrics
        self.performance_monitor.track_metric("learning_rate", self.learning_rate)

    def _handle_performance_alert(self, alert: PerformanceAlert) -> None:
        """
        Handle performance alerts from monitoring system.

        Args:
            alert: Performance alert object
        """
        # Auto-initiate sleep based on alert type
        if alert.alert_type == "anomaly":
            trigger = SleepTrigger.ANOMALY_DETECTED
        elif alert.alert_type == "drift":
            trigger = SleepTrigger.DRIFT_DETECTED
        elif alert.severity == "high":
            trigger = SleepTrigger.PERFORMANCE_DEGRADATION
        else:
            return

        # Only initiate if currently awake
        if self.model_state.current_mode == SleepMode.AWAKE:
            self.initiate_sleep(trigger)

    def get_sleep_statistics(self) -> Dict[str, Any]:
        """
        Get comprehensive sleep cycle statistics.

        Returns:
            Dictionary containing sleep statistics
        """
        total_time = (datetime.now() - self.model_state.creation_time).total_seconds()
        awake_time = (
            total_time - self.total_light_sleep_time - self.total_deep_sleep_time
        )

        return {
            "model_id": self.model_id,
            "total_sleep_cycles": self.total_sleep_cycles,
            "current_mode": self.model_state.current_mode.value,
            "total_light_sleep_time": self.total_light_sleep_time,
            "total_deep_sleep_time": self.total_deep_sleep_time,
            "total_awake_time": awake_time,
            "sleep_ratio": (
                (self.total_light_sleep_time + self.total_deep_sleep_time) / total_time
                if total_time > 0
                else 0
            ),
            "last_sleep": (
                self.last_sleep_time.isoformat() if self.last_sleep_time else None
            ),
            "learning_rate": self.learning_rate,
            "security_patches_applied": len(self.security_patches_applied),
            "session_cache_bytes": self.model_state.session_cache_bytes,
            "recovery_required": self.model_state.recovery_required,
            "last_maintenance": (
                self.model_state.maintenance_history[-1]
                if self.model_state.maintenance_history
                else None
            ),
        }

    def export_state(self, filepath: str) -> None:
        """
        Export complete controller state.

        Args:
            filepath: Path to save state
        """
        self.model_state.save_state(filepath)

    @classmethod
    def from_state(cls, filepath: str) -> "AISleepController":
        """
        Create controller from saved state.

        Args:
            filepath: Path to saved state

        Returns:
            Restored AISleepController instance
        """
        model_state = LMModelState.load_state(filepath)
        controller = cls(model_id=model_state.model_id)
        controller.model_state = model_state
        return controller
