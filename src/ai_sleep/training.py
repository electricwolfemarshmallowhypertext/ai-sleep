"""Train and persist a local GPT-2 LoRA adapter during deep sleep."""

from copy import deepcopy
from dataclasses import asdict, dataclass
import hashlib
import json
from math import isfinite, log1p
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from time import perf_counter, sleep
from typing import Any, Callable, Iterable, Optional, Sequence, Tuple

from .evaluation import answer_loss, general_language_loss, question_prompt


# The sampler returns indexes into the concatenated new and replay pools.
BatchSampler = Callable[[int, int], Sequence[int]]


@dataclass(frozen=True)
class Observation:
    question: str
    answer: str
    source: str
    approved: bool = False


def validate_observations(
    new: Sequence[Observation],
    replay: Sequence[Observation],
    validation: Sequence[Tuple[str, str]],
) -> None:
    if not new or not validation:
        raise ValueError("Consolidation requires new observations and separate validation")
    questions = set()
    for example in (*replay, *new):
        if example.approved is not True or not all(
            field.strip() for field in (example.question, example.answer, example.source)
        ):
            raise ValueError("Each training observation must be approved and source-backed")
        key = _question_key(example.question)
        if key in questions:
            raise ValueError("Duplicate training or replay question")
        questions.add(key)
    for question, answer in validation:
        if not question.strip() or not answer.strip():
            raise ValueError("Validation questions and answers must be nonempty")
        if _question_key(question) in questions:
            raise ValueError("Validation questions must be kept out of training and replay")


def _question_key(question: str) -> str:
    return " ".join(question.casefold().split()).rstrip("?.!")


def _encode(tokenizer: Any, question: str, answer: str) -> Tuple[list, list]:
    prefix = tokenizer.encode(question_prompt(question), add_special_tokens=False)
    completion = tokenizer.encode(" " + answer.strip(), add_special_tokens=False)
    completion.append(tokenizer.eos_token_id)
    if len(prefix) + len(completion) > 256:
        raise ValueError("A consolidation example exceeds the 256-token limit")
    return prefix + completion, [-100] * len(prefix) + completion


def _batch(rows: Sequence[Tuple[list, list]], model: Any, pad_id: int) -> dict:
    import torch

    length = max(len(ids) for ids, _ in rows)
    return {
        "input_ids": torch.tensor(
            [ids + [pad_id] * (length - len(ids)) for ids, _ in rows],
            device=model.device,
        ),
        "labels": torch.tensor(
            [labels + [-100] * (length - len(labels)) for _, labels in rows],
            device=model.device,
        ),
        "attention_mask": torch.tensor(
            [[1] * len(ids) + [0] * (length - len(ids)) for ids, _ in rows],
            device=model.device,
        ),
    }


def _base_hash(model: Any) -> str:
    import torch

    digest = hashlib.sha256()
    base = model.get_base_model() if hasattr(model, "peft_config") else model
    for name, param in base.named_parameters():
        if ".lora_" not in name:
            canonical = name.replace(".base_layer.", ".")
            digest.update(f"{canonical}:{param.dtype}:{tuple(param.shape)}\n".encode())
            octets = param.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
            digest.update(memoryview(octets.numpy()))
    return digest.hexdigest()


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _save_adapter(
    candidate: Any,
    path: Path,
    base_revision: Optional[str],
    base_hash: str,
    examples: Iterable[Observation],
    deadline: float,
) -> str:
    if path.exists():
        raise FileExistsError(f"Adapter checkpoint already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temporary:
        staged = Path(temporary) / "adapter"
        candidate.save_pretrained(str(staged), safe_serialization=True)
        weights = _file_hash(staged / "adapter_model.safetensors")
        manifest = {
            "base_revision": base_revision,
            "base_sha256": base_hash,
            "adapter_sha256": weights,
            "config_sha256": _file_hash(staged / "adapter_config.json"),
            "observations": [asdict(example) for example in examples],
        }
        (staged / "consolidation.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        if perf_counter() >= deadline:
            raise TimeoutError("Adapter checkpoint exceeded the maintenance budget")
        for attempt in range(8):
            try:
                staged.rename(path)
            except PermissionError as error:
                if (
                    getattr(error, "winerror", None) not in (5, 32, 33)
                    or attempt == 7
                    or path.exists()
                ):
                    raise
                # A Windows scanner can briefly hold a newly written checkpoint file.
                delay = min(0.05 * 2 ** attempt, 0.5)
                if perf_counter() + delay >= deadline:
                    raise TimeoutError("Adapter checkpoint exceeded the maintenance budget") from error
                sleep(delay)
            else:
                break
    return f"sha256:{weights}"


def load_adapter(
    model: Any, path: Path, base_revision: Optional[str]
) -> Tuple[Any, str, Tuple[Observation, ...]]:
    """Load only a verified local adapter onto the exact frozen base."""
    from peft import PeftModel

    manifest_path = path / "consolidation.json"
    if not manifest_path.is_file():
        raise ValueError(f"Local consolidation checkpoint is missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["base_revision"] != base_revision or manifest["base_sha256"] != _base_hash(model):
        raise ValueError("Adapter checkpoint does not match the loaded base model")
    weights = _file_hash(path / "adapter_model.safetensors")
    if (
        weights != manifest["adapter_sha256"]
        or _file_hash(path / "adapter_config.json") != manifest["config_sha256"]
    ):
        raise ValueError("Adapter checkpoint checksum mismatch")
    observations = tuple(Observation(**item) for item in manifest["observations"])
    adapter = PeftModel.from_pretrained(
        model, str(path.resolve()), is_trainable=False, local_files_only=True
    )
    if (
        _file_hash(path / "adapter_model.safetensors") != weights
        or _file_hash(path / "adapter_config.json") != manifest["config_sha256"]
    ):
        raise ValueError("Adapter checkpoint changed while loading")
    return adapter.eval(), f"sha256:{weights}", observations


def make_optimizer(parameters: Iterable[Any]) -> Tuple[Any, Any]:
    import torch

    optimizer = torch.optim.AdamW(parameters, lr=0.0002)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=0.5, patience=2, min_lr=0.000001
    )
    return optimizer, scheduler


def _new_lora(model: Any, seed: int) -> Any:
    """Attach the GPT-2 adapter used by consolidation."""
    import torch
    from peft import LoraConfig, TaskType, get_peft_model

    devices = [model.device.index] if model.device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        return get_peft_model(model, LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=8,
            lora_alpha=16,
            target_modules=["c_attn"],
            fan_in_fan_out=True,
            lora_dropout=0.0,
            bias="none",
        ))


def consolidate_model(
    model: Any,
    tokenizer: Any,
    new: Sequence[Observation],
    replay: Sequence[Observation],
    validation: Sequence[Tuple[str, str]],
    path: Path,
    base_revision: Optional[str],
    *,
    steps: int,
    seed: int,
    deadline: float,
    report: dict,
    batch_sampler: Optional[BatchSampler] = None,
) -> Tuple[Any, str]:
    """Train a disposable model and save it only after validation."""
    import torch

    if not isinstance(steps, int) or not 1 <= steps <= 100:
        raise ValueError("A deep sleep must use 1 to 100 training steps")
    validate_observations(new, replay, validation)
    if path.exists():
        raise FileExistsError(f"Adapter checkpoint already exists: {path}")
    if perf_counter() >= deadline:
        raise TimeoutError("Consolidation budget exhausted")

    original_base = _base_hash(model)
    before_probe = general_language_loss(model, tokenizer)
    candidate = deepcopy(model)
    base_probe = before_probe
    if hasattr(candidate, "peft_config"):
        with candidate.disable_adapter():
            base_probe = general_language_loss(candidate, tokenizer)
    else:
        candidate = _new_lora(candidate, seed)
    probe_limit = min(base_probe, before_probe) + log1p(0.05)
    trainable = []
    for name, param in candidate.named_parameters():
        param.requires_grad_(".lora_A." in name or ".lora_B." in name)
        if param.requires_grad:
            trainable.append(param)
    if not trainable:
        raise ValueError("No trainable LoRA parameters")

    rng = Random(seed)
    fresh = [_encode(tokenizer, row.question, row.answer) for row in new]
    previous = [_encode(tokenizer, row.question, row.answer) for row in replay]
    encoded = fresh + previous
    dev = [_encode(tokenizer, question, answer) for question, answer in validation]
    pad_id = tokenizer.eos_token_id

    def evaluate_dev(model):
        return answer_loss(model, (
            _batch(dev[i:i + 4], model, pad_id) for i in range(0, len(dev), 4)
        ))

    model.eval()
    before_loss = evaluate_dev(model)
    optimizer, scheduler = make_optimizer(trainable)
    gradients = []
    learning_rates = []
    best_loss = before_loss
    best_probe = None
    best_step = None
    best_weights = None
    new_draws = replay_draws = answer_tokens = training_tokens = 0
    report.update(
        validation_loss_before=before_loss,
        base_probe_loss=base_probe,
        probe_loss_limit=probe_limit,
        gradient_norms=gradients,
        learning_rates=learning_rates,
        trainable_parameters=sum(param.numel() for param in trainable),
        completed_steps=0,
    )
    # The frozen GPT-2 dropout stays off while LoRA still receives gradients.
    candidate.eval()
    for step in range(1, steps + 1):
        if perf_counter() >= deadline:
            raise TimeoutError("Consolidation training exceeded its budget")
        old_count = 2 if previous else 0
        new_count = 4 - old_count
        if batch_sampler is None:
            rows = rng.choices(fresh, k=new_count) + rng.choices(previous, k=old_count)
            rng.shuffle(rows)
        else:
            indexes = batch_sampler(new_count, old_count)
            if (
                len(indexes) != new_count + old_count
                or any(not 0 <= index < len(encoded) for index in indexes)
                or sum(index < len(fresh) for index in indexes) != new_count
            ):
                raise ValueError("Batch sampler did not preserve the new/replay split")
            rows = [encoded[index] for index in indexes]
        batch = _batch(rows, candidate, pad_id)
        optimizer.zero_grad(set_to_none=True)
        loss = candidate(**batch, use_cache=False, return_dict=True).loss
        if not isfinite(loss.item()):
            raise ValueError("Non-finite LoRA training loss")
        loss.backward()
        gradients_present = [param for param in trainable if param.grad is not None]
        if not gradients_present:
            raise RuntimeError("The LoRA loss did not produce any adapter gradients")
        norm = torch.nn.utils.clip_grad_norm_(
            gradients_present, max_norm=1.0, error_if_nonfinite=True
        )
        clipped = torch.linalg.vector_norm(torch.stack([
            param.grad.detach().norm() for param in gradients_present
        ]))
        gradients.append({"step": step, "before": norm.item(), "after": clipped.item()})
        optimizer.step()
        new_draws += new_count
        replay_draws += old_count
        answer_tokens += batch["labels"].ne(-100).sum().item()
        training_tokens += batch["attention_mask"].sum().item()
        report.update(completed_steps=step, new_examples=new_draws,
                      replay_examples=replay_draws, answer_tokens=answer_tokens,
                      training_tokens=training_tokens, last_training_loss=loss.item())
        if step % 10 == 0 or step == steps:
            candidate.eval()
            loss_value = evaluate_dev(candidate)
            probe_loss = general_language_loss(candidate, tokenizer)
            if step % 10 == 0:
                scheduler.step(loss_value)
            eligible = probe_loss <= probe_limit
            learning_rates.append({
                "step": step, "validation_loss": loss_value, "probe_loss": probe_loss,
                "within_probe_limit": eligible, "learning_rate": optimizer.param_groups[0]["lr"],
            })
            if eligible and loss_value < best_loss:
                best_weights = [param.detach().clone() for param in trainable]
                best_loss = loss_value
                best_probe = probe_loss
                best_step = step

    if best_weights is None:
        raise ValueError("No candidate improved validation loss within the fixed probe limit")
    with torch.no_grad():
        for param, saved in zip(trainable, best_weights):
            param.copy_(saved)
    optimizer.zero_grad(set_to_none=True)
    candidate.requires_grad_(False)
    candidate.eval()
    report.update(
        selected_step=best_step, validation_loss_after=best_loss,
        probe_loss_before=before_probe, probe_loss_after=best_probe,
    )
    if _base_hash(candidate) != original_base:
        raise ValueError("Frozen base weights changed during consolidation")
    report["base_sha256"] = original_base
    if perf_counter() >= deadline:
        raise TimeoutError("Consolidation validation exceeded its budget")
    revision = _save_adapter(
        candidate, path, base_revision, original_base, (*replay, *new), deadline
    )
    report["adapter_checkpoint"] = str(path)
    return candidate, revision
