"""Checkpoint integrity and a fixed GPT-2 behavior probe."""

import hashlib
import io
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Mapping, Optional, Tuple

from .model_state import ModelCheckpoint


PROBE_TEXT = "The capital of France is"
PROBE_RTOL = 1e-4
PROBE_ATOL = 1e-4


def require_finite_tensors(tensors: Mapping[str, Any]) -> None:
    import torch

    for name, tensor in tensors.items():
        if not torch.isfinite(tensor).all().item():
            raise ValueError(f"Non-finite values in model tensor {name}")


def write_checkpoint(
    model: Any, path: Path, model_revision: Optional[str]
) -> ModelCheckpoint:
    import torch

    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temporary_path = Path(handle.name)
            torch.save(model.state_dict(), handle)
        checksum = hashlib.sha256()
        with temporary_path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                checksum.update(chunk)
        temporary_path.replace(path)
        return ModelCheckpoint(path, checksum.hexdigest(), model_revision)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def load_checkpoint(model: Any, checkpoint: ModelCheckpoint) -> None:
    """Verify immutable bytes and the full state before loading any tensors."""
    import torch

    payload = checkpoint.path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != checkpoint.sha256:
        raise ValueError("Checkpoint SHA-256 mismatch")
    weights = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    expected = model.state_dict()
    if not isinstance(weights, dict) or weights.keys() != expected.keys():
        raise ValueError("Checkpoint tensor names do not match the model")
    for name, tensor in weights.items():
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.shape != expected[name].shape
            or tensor.dtype != expected[name].dtype
        ):
            raise ValueError(f"Checkpoint shape or dtype mismatch for {name}")
    require_finite_tensors(weights)
    model.load_state_dict(weights, strict=True)


def evaluate_probe(model: Any, tokenizer: Any) -> Tuple[float, Any]:
    import torch

    inputs = tokenizer(PROBE_TEXT, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        output = model(
            **inputs, labels=inputs["input_ids"], use_cache=False, return_dict=True
        )
        loss = output.loss.item()
        logits = output.logits[0, -1].cpu().clone()
    if not torch.isfinite(output.loss).item() or not torch.isfinite(logits).all().item():
        raise ValueError("Non-finite output on the fixed regression probe")
    return loss, logits


def verify_probe_restored(expected: Tuple[float, Any], result: Tuple[float, Any]) -> None:
    import torch

    torch.testing.assert_close(result[0], expected[0], rtol=PROBE_RTOL, atol=PROBE_ATOL)
    torch.testing.assert_close(result[1], expected[1], rtol=PROBE_RTOL, atol=PROBE_ATOL)
