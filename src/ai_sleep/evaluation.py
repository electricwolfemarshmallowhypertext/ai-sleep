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

GENERAL_LANGUAGE_PROBES = (
    "The capital of France is Paris, and it lies along the Seine.",
    "Water freezes at zero degrees Celsius under standard atmospheric pressure.",
    "The sun rose over the valley before the rain began.",
    "She left the book on the table and went to answer the door.",
    "To make tea, pour hot water over the leaves and let them steep.",
    "A triangle has three sides, and a square has four.",
    "After the meeting, the team wrote down the decisions and sent them to everyone.",
    "The train slowed as it approached the station, where passengers were waiting.",
)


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

def answer_loss(model: Any, batches: Any) -> float:
    """Compute a token-weighted loss over the unmasked answer labels."""
    import math
    import torch

    total = 0.0
    tokens = 0
    with torch.inference_mode():
        for batch in batches:
            count = batch["labels"].ne(-100).sum().item()
            loss = model(**batch, use_cache=False, return_dict=True).loss.item()
            if not math.isfinite(loss):
                raise ValueError("Non-finite answer loss")
            total += loss * count
            tokens += count
    return total / tokens


def _general_language_batch(model: Any, tokenizer: Any) -> dict:
    import torch
    from torch.nn.utils.rnn import pad_sequence

    rows = [
        torch.tensor(tokenizer.encode(text, add_special_tokens=False), device=model.device)
        for text in GENERAL_LANGUAGE_PROBES
    ]
    input_ids = pad_sequence(rows, batch_first=True, padding_value=tokenizer.eos_token_id)
    lengths = torch.tensor([row.numel() for row in rows], device=model.device)
    attention_mask = torch.arange(input_ids.shape[1], device=model.device) < lengths[:, None]
    labels = input_ids.masked_fill(~attention_mask, -100)
    labels[:, 0] = -100
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def general_language_loss(model: Any, tokenizer: Any) -> float:
    """Measure token-weighted loss on the fixed regression passages."""
    return answer_loss(model, (_general_language_batch(model, tokenizer),))


def fixed_probe_losses(model: Any, tokenizer: Any) -> Tuple[float, ...]:
    """Measure one next-token loss per fixed passage for paired monitoring."""
    import torch

    batch = _general_language_batch(model, tokenizer)
    labels = batch.pop("labels")[:, 1:]
    with torch.inference_mode():
        logits = model(**batch, use_cache=False, return_dict=True).logits[:, :-1]
        token_loss = torch.nn.functional.cross_entropy(
            logits.transpose(1, 2).float(), labels, reduction="none", ignore_index=-100
        )
        losses = token_loss.sum(dim=1) / labels.ne(-100).sum(dim=1)
    if not torch.isfinite(losses).all().item():
        raise ValueError("Non-finite loss on the fixed monitoring probes")
    return tuple(losses.cpu().tolist())


def question_prompt(question: str) -> str:
    return f"Question: {question.strip()}\nAnswer:"


def recall_answers(model: Any, tokenizer: Any, examples: Any) -> Any:
    """Greedily answer held-out questions with no examples or retrieval."""
    import re
    import torch

    rows = []
    with torch.inference_mode():
        for question, expected in examples:
            inputs = tokenizer(question_prompt(question), return_tensors="pt").to(model.device)
            output = model.generate(
                **inputs,
                max_new_tokens=8,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
            answer = tokenizer.decode(
                output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True
            ).strip()
            def normalize(text):
                return re.findall(r"\w+", text.casefold().split("\n", 1)[0])
            rows.append({
                "question": question,
                "expected": expected,
                "answer": answer,
                "correct": normalize(answer) == normalize(expected),
            })
    return {
        "correct": sum(row["correct"] for row in rows),
        "total": len(rows),
        "answers": rows,
    }
