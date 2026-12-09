"""
Hugging Face model loading and instrumented inference for the sleep controller.
"""

import warnings
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, Optional, Union

from .sleep_controller import AISleepController, OptimizationStrategy, SleepTrigger
from .model_state import SessionCache, SleepMode
from .training import load_adapter


GPT2_MODEL_ID = "openai-community/gpt2"
GPT2_MODEL_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"


def _cache_tensor_bytes(cache: Any) -> int:
    """Count the key and value tensors from current and legacy Transformers caches."""
    layers = getattr(cache, "layers", None)
    pairs = (
        ((layer.keys, layer.values) for layer in layers) if layers is not None else cache
    )
    return sum(
        tensor.numel() * tensor.element_size()
        for pair in pairs
        for tensor in pair
        if tensor is not None
    )



class HuggingFaceModelAdapter:
    """Wrap a local causal language model and its sleep controller."""

    def __init__(
        self,
        model: Any,
        model_id: str,
        enable_monitoring: bool = True,
        auto_adapt: bool = True,
        *,
        tokenizer: Any = None,
        execution_mode: str = "mock",
        model_revision: Optional[str] = None,
    ):
        self.tokenizer = tokenizer
        self.model_id = model_id
        self.execution_mode = execution_mode
        self.controller = AISleepController(
            model_id=model_id,
            enable_monitoring=enable_monitoring,
            auto_adapt=auto_adapt,
            model=model,
            tokenizer=tokenizer,
            execution_mode=execution_mode,
            model_revision=model_revision,
        )
        self.sleep_enabled = False
        if execution_mode == "real":
            self.model.eval()

        if model is not None and hasattr(model, "config"):
            self._extract_model_config()

    @property
    def model(self) -> Any:
        return self.controller.model

    def _extract_model_config(self) -> None:
        """Extract relevant configuration from HuggingFace model."""
        config = self.model.config
        self.num_layers = getattr(config, "num_hidden_layers", 12)
        self.num_heads = getattr(config, "num_attention_heads", 12)
        self.hidden_size = getattr(config, "hidden_size", 768)

    def enable_sleep_cycles(self) -> None:
        """Enable AI Sleep cycles for the model."""
        self.sleep_enabled = True
        if self.execution_mode == "real":
            self.controller.measured_sleep.set_enabled(True)

    def disable_sleep_cycles(self) -> None:
        """Disable AI Sleep cycles for the model."""
        self.sleep_enabled = False
        if self.execution_mode == "real":
            self.controller.measured_sleep.set_enabled(False)

    def poll_sleep_triggers(self, *, force_probe: bool = False) -> Optional[SleepTrigger]:
        """Advance the local scheduler. A host can call this while idle."""
        return self.controller.measured_sleep.poll(force_probe=force_probe)

    def initiate_light_sleep(self, duration: int = 300) -> bool:
        """
        Initiate light sleep optimization cycle.

        Args:
            duration: Sleep duration in seconds

        Returns:
            True if sleep was initiated
        """
        if not self.sleep_enabled:
            warnings.warn("Sleep cycles not enabled. Call enable_sleep_cycles() first.")
            return False

        if self.execution_mode == "mock":
            self.controller.configure_light_sleep(duration=duration)
        return self.controller.initiate_sleep(
            trigger=SleepTrigger.MANUAL, mode=SleepMode.LIGHT_SLEEP, duration=duration
        )

    def initiate_deep_sleep(self, duration: int = 1800) -> bool:
        """
        Initiate deep sleep optimization cycle.

        Args:
            duration: Sleep duration in seconds

        Returns:
            True if sleep was initiated
        """
        if not self.sleep_enabled:
            warnings.warn("Sleep cycles not enabled. Call enable_sleep_cycles() first.")
            return False

        if self.execution_mode == "mock":
            self.controller.configure_deep_sleep(duration=duration)
        return self.controller.initiate_sleep(
            trigger=SleepTrigger.MANUAL, mode=SleepMode.DEEP_SLEEP, duration=duration
        )

    def wake_model(self) -> bool:
        """
        Wake the model from sleep.

        Returns:
            True if wake was successful
        """
        return self.controller.wake_up()

    def infer(
        self,
        text: str,
        *,
        session_id: Optional[str] = None,
        continuation: bool = False,
        active: Optional[bool] = None,
    ) -> Any:
        """Run a prompt or append text to a named session.

        Named session caches stay owned by the controller. Continuations append
        independently tokenized text, including any leading whitespace the caller
        supplies. Set active=True to protect a session between requests and
        active=False on a later request to allow eviction again.
        """
        if self.execution_mode != "real":
            raise RuntimeError("Inference requires real execution mode")
        if session_id is None and (continuation or active is not None):
            raise ValueError("Continuation and activity require a session ID")
        if self.sleep_enabled:
            self.poll_sleep_triggers()
        with self.controller.inference_access():
            result = self._infer(text, session_id, continuation, active)
        if self.sleep_enabled:
            self.poll_sleep_triggers()
            if self.controller.model_state.recovery_required:
                raise RuntimeError("Inference blocked because checkpoint recovery failed")
        return result

    def _infer(
        self,
        text: str,
        session_id: Optional[str],
        continuation: bool,
        active: Optional[bool],
    ) -> Any:
        import torch

        state = self.controller.model_state
        previous = state.session_caches.get(session_id)
        if continuation and previous is None:
            raise ValueError(f"Unknown session {session_id!r}")

        device = self.model.device
        inputs = self.tokenizer(text, return_tensors="pt").to(device)
        input_tokens = inputs["input_ids"].shape[-1]
        if input_tokens == 0:
            raise ValueError("Inference requires at least one input token")
        labels = inputs["input_ids"] if not continuation and input_tokens > 1 else None
        prefix = previous.token_ids if continuation else ()
        token_ids = (
            prefix + tuple(inputs["input_ids"][0].tolist())
            if session_id is not None
            else ()
        )

        with torch.inference_mode():
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            started = perf_counter()
            if continuation:
                past = previous.past_key_values
                # Transformers may mutate a borrowed cache before the forward fails.
                previous.release_tensors()
                if past is None:
                    prefix_ids = torch.tensor([prefix], dtype=torch.long, device=device)
                    past = self.model(
                        input_ids=prefix_ids, use_cache=True, return_dict=True
                    ).past_key_values
                inputs["past_key_values"] = past
                inputs["attention_mask"] = inputs["attention_mask"].new_ones(
                    (1, len(token_ids))
                )
            outputs = self.model(
                **inputs, labels=labels, use_cache=True, return_dict=True
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            inference_time = perf_counter() - started

        if session_id is not None:
            past = outputs.past_key_values
            if past is None:
                raise RuntimeError("The model did not return a session KV cache")
            if active is None:
                active = previous.active if previous is not None else False
            state.session_caches[session_id] = SessionCache(
                token_ids=token_ids,
                last_access=perf_counter(),
                model_revision=state.model_revision,
                active=active,
                past_key_values=past,
                tensor_bytes=_cache_tensor_bytes(past),
            )
            outputs["past_key_values"] = None
        if self.controller.performance_monitor is not None:
            self.track_inference_metrics(
                perplexity=(
                    outputs.loss.exp().item() if outputs.loss is not None else None
                ),
                loss=outputs.loss.item() if outputs.loss is not None else None,
                inference_time=inference_time,
                memory_usage=self.model.get_memory_footprint() / 1_000_000,
                input_tokens=input_tokens,
            )
        return outputs

    def track_inference_metrics(
        self,
        perplexity: Optional[float] = None,
        loss: Optional[float] = None,
        inference_time: Optional[float] = None,
        memory_usage: Optional[float] = None,
        *,
        input_tokens: Optional[int] = None,
    ) -> None:
        """Record inference telemetry. Real memory samples use model footprint in MB."""
        monitor = self.controller.performance_monitor
        if monitor is None:
            return

        for name, value in (
            ("perplexity", perplexity),
            ("loss", loss),
            ("inference_time", inference_time),
            ("memory_usage", memory_usage),
            ("input_tokens", input_tokens),
        ):
            if value is not None:
                self.controller.model_state.record_metric(name, value)
                monitor.track_metric(name, value)

    def get_model_status(self) -> Dict[str, Any]:
        """
        Get comprehensive model status.

        Returns:
            Dictionary with model status information
        """
        status = {
            "model_id": self.model_id,
            "model_revision": self.controller.model_state.model_revision,
            "execution_mode": self.execution_mode,
            "sleep_enabled": self.sleep_enabled,
            "current_mode": self.controller.model_state.current_mode.value,
            "sleep_statistics": self.controller.get_sleep_statistics(),
        }

        if self.controller.performance_monitor:
            status["monitoring"] = (
                self.controller.performance_monitor.get_monitoring_summary()
            )

        return status


def create_sleep_enabled_model(
    model_name_or_path: str,
    enable_monitoring: bool = True,
    auto_adapt: bool = True,
    load_model: Optional[bool] = None,
    *,
    execution_mode: Optional[str] = None,
    revision: Optional[str] = None,
    local_files_only: bool = False,
    adapter_path: Optional[Union[str, Path]] = None,
) -> HuggingFaceModelAdapter:
    """Wrap a local Transformers model or select mock execution.

    The legacy `load_model` argument selects the execution mode when supplied.
    Real mode propagates load errors. Use `revision` to pin a Hub snapshot and
    `local_files_only` to load offline.
    """
    if execution_mode is None:
        execution_mode = "real" if load_model else "mock"
    elif load_model is not None and load_model != (execution_mode == "real"):
        raise ValueError("load_model conflicts with execution_mode")

    if adapter_path is not None and execution_mode != "real":
        raise ValueError("An adapter checkpoint requires real execution mode")

    model = tokenizer = model_revision = None
    if execution_mode == "real":
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path, revision=revision, local_files_only=local_files_only
        )
        model_revision = getattr(model.config, "_commit_hash", None) or revision
        tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path,
            revision=model_revision,
            local_files_only=local_files_only,
        )

    base_revision = model_revision
    if adapter_path is not None:
        model, model_revision, replay = load_adapter(model, Path(adapter_path), base_revision)

    adapter = HuggingFaceModelAdapter(
        model=model,
        model_id=model_name_or_path,
        enable_monitoring=enable_monitoring,
        auto_adapt=auto_adapt,
        tokenizer=tokenizer,
        execution_mode=execution_mode,
        model_revision=model_revision,
    )
    if adapter_path is not None:
        adapter.controller.base_model_revision = base_revision
        adapter.controller.adapter_checkpoint = Path(adapter_path).resolve()
        adapter.controller.replay_observations = replay
    return adapter


def configure_optimal_sleep_schedule(
    adapter: HuggingFaceModelAdapter, workload_type: str = "continuous"
) -> None:
    """
    Configure optimal sleep schedule based on workload type.

    Args:
        adapter: HuggingFaceModelAdapter instance
        workload_type: Type of workload ('continuous', 'batch', 'interactive')
    """
    if workload_type == "continuous":
        # Frequent light sleep for continuous operation
        adapter.controller.configure_light_sleep(
            duration=300,
            strategies=[
                OptimizationStrategy.GRADIENT_CLIPPING,
                OptimizationStrategy.KV_CACHE_MANAGEMENT,
            ],
        )
        adapter.controller.configure_deep_sleep(
            duration=1800,
            strategies=[
                OptimizationStrategy.ATTENTION_HEAD_PRUNING,
                OptimizationStrategy.SEMANTIC_CONSOLIDATION,
            ],
        )

    elif workload_type == "batch":
        # Less frequent but longer sleep cycles
        adapter.controller.configure_light_sleep(
            duration=600,
            strategies=[
                OptimizationStrategy.GRADIENT_CLIPPING,
                OptimizationStrategy.KV_CACHE_MANAGEMENT,
                OptimizationStrategy.ADAPTIVE_LEARNING_RATE,
            ],
        )
        adapter.controller.configure_deep_sleep(
            duration=3600,
            strategies=[
                OptimizationStrategy.ATTENTION_HEAD_PRUNING,
                OptimizationStrategy.SEMANTIC_CONSOLIDATION,
                OptimizationStrategy.LAYER_NORM_RECALIBRATION,
                OptimizationStrategy.SECURITY_PATCHING,
            ],
        )

    elif workload_type == "interactive":
        # Quick, minimal impact sleep cycles
        adapter.controller.configure_light_sleep(
            duration=60, strategies=[OptimizationStrategy.KV_CACHE_MANAGEMENT]
        )
        adapter.controller.configure_deep_sleep(
            duration=600,
            strategies=[
                OptimizationStrategy.SEMANTIC_CONSOLIDATION,
                OptimizationStrategy.LAYER_NORM_RECALIBRATION,
            ],
        )
