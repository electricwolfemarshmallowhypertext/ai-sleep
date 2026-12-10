"""Disposable GPT-2 maintenance candidates for independent validation."""

from contextlib import contextmanager
from copy import deepcopy
from math import isfinite
from time import perf_counter

from .evaluation import answer_loss


@contextmanager
def mask_attention_head(attention, head):
    """Zero one head's contribution immediately before output projection."""
    start = head * attention.head_dim
    stop = start + attention.head_dim

    def mask(_module, inputs):
        hidden, = inputs
        masked = hidden.clone()
        masked[..., start:stop] = 0
        return (masked,)

    hook = attention.c_proj.register_forward_pre_hook(mask)
    try:
        yield
    finally:
        hook.remove()


def rank_attention_heads(model, batches):
    """Rank self-attention heads by how masking changes calibration loss."""
    baseline_loss = answer_loss(model, batches)
    scores = []
    for layer, block in enumerate(model.transformer.h):
        for head in range(block.attn.num_heads):
            with mask_attention_head(block.attn, head):
                masked_loss = answer_loss(model, batches)
            scores.append({
                "layer": layer, "head": head, "masked_loss": masked_loss,
                "loss_delta": masked_loss - baseline_loss,
            })
    return baseline_loss, sorted(scores, key=lambda score: score["loss_delta"])


def prune_attention_head(model, layer, head):
    """Return an isolated copy with one GPT-2 self-attention head physically removed."""
    import torch
    from transformers.pytorch_utils import Conv1D

    if hasattr(model, "peft_config") or model.config.model_type != "gpt2":
        raise ValueError("Pruning requires an unwrapped GPT-2 model")
    if not 0 <= layer < len(model.transformer.h):
        raise ValueError("Attention layer is outside the model")
    old = model.transformer.h[layer].attn
    width = old.split_size
    if (
        old.is_cross_attention or not isinstance(old.c_attn, Conv1D)
        or not isinstance(old.c_proj, Conv1D)
        or old.c_attn.weight.shape != (old.embed_dim, width * 3)
        or old.c_proj.weight.shape != (width, old.embed_dim)
        or width != old.head_dim * old.num_heads
    ):
        raise ValueError("Unsupported GPT-2 attention projection layout")
    if not 0 <= head < old.num_heads or old.num_heads < 2:
        raise ValueError("Cannot remove the requested head")

    new = deepcopy(model).requires_grad_(False).eval()
    attention = new.transformer.h[layer].attn
    indexes = torch.arange(width, device=old.c_attn.weight.device)
    kept = indexes[indexes.div(old.head_dim, rounding_mode="floor") != head]
    qkv = torch.cat((kept, kept + width, kept + 2 * width))
    with torch.no_grad():
        query_key_value = Conv1D(3 * len(kept), old.embed_dim).to(old.c_attn.weight)
        output = Conv1D(old.embed_dim, len(kept)).to(old.c_proj.weight)
        query_key_value.weight.copy_(old.c_attn.weight.index_select(1, qkv))
        query_key_value.bias.copy_(old.c_attn.bias.index_select(0, qkv))
        output.weight.copy_(old.c_proj.weight.index_select(0, kept))
        output.bias.copy_(old.c_proj.bias)
    attention.c_attn = query_key_value.requires_grad_(False)
    attention.c_proj = output.requires_grad_(False)
    attention.split_size = len(kept)
    attention.num_heads -= 1
    return new.eval()


def layer_norm_parameters(model):
    """Get canonical affine parameter names from base GPT-2 or a PEFT wrapper."""
    from torch.nn import LayerNorm

    base = model.get_base_model() if hasattr(model, "peft_config") else model
    parameters = {}
    for name, module in base.named_modules():
        if isinstance(module, LayerNorm):
            parameters.update({f"{name}.{key}": value
                               for key, value in module.named_parameters(recurse=False)})
    return parameters


def recalibrate_layer_norms(model, batches, *, steps=20, deadline=float("inf")):
    """Train only LayerNorm affine parameters on an isolated candidate."""
    import torch

    if not batches or not 1 <= steps <= 20:
        raise ValueError("LayerNorm recalibration requires batches and 1 to 20 steps")
    candidate = deepcopy(model).requires_grad_(False).eval()
    for param in layer_norm_parameters(candidate).values():
        param.requires_grad_(True)
    trainable = {
        name: param for name, param in candidate.named_parameters() if param.requires_grad
    }
    if not trainable:
        raise ValueError("No affine LayerNorm parameters to recalibrate")
    optimizer = torch.optim.AdamW(trainable.values(), lr=0.00001, weight_decay=0)
    log = []
    for step in range(steps):
        if perf_counter() >= deadline:
            raise TimeoutError("LayerNorm recalibration exceeded its budget")
        batch = batches[step % len(batches)]
        optimizer.zero_grad(set_to_none=True)
        loss = candidate(**batch, use_cache=False).loss
        if not isfinite(loss.item()):
            raise ValueError("Non-finite LayerNorm calibration loss")
        loss.backward()
        norms = torch.stack([param.grad.detach().norm() for param in trainable.values()])
        gradient_norm = norms.norm().item()
        if not isfinite(gradient_norm):
            raise ValueError("Non-finite LayerNorm calibration gradient")
        optimizer.step()
        log.append({
            "step": step + 1, "loss": loss.item(), "gradient_norm": gradient_norm,
            "scored_tokens": batch["labels"].ne(-100).sum().item(),
            "forward_positions": batch["input_ids"].numel(),
        })

    optimizer.zero_grad(set_to_none=True)
    baseline = dict(model.named_parameters())
    changes = {}
    with torch.no_grad():
        for name, param in candidate.named_parameters():
            if name in trainable:
                change = param.sub(baseline[name]).abs().amax().item()
                if not isfinite(change):
                    raise ValueError(f"Non-finite recalibrated parameter {name}")
                if change:
                    changes[name] = change
            elif not torch.equal(param, baseline[name]):
                raise ValueError(f"Frozen parameter changed during recalibration: {name}")
    if not changes:
        raise ValueError("Recalibration did not change any LayerNorm parameter")
    return candidate.requires_grad_(False), {
        "learning_rate": 0.00001,
        "weight_decay": 0,
        "trainable_parameters": sum(param.numel() for param in trainable.values()),
        "tensor_max_abs_changes": changes,
        "updates": log,
    }
