"""Validate one GPT-2 maintenance candidate at a time on a local snapshot."""

import argparse
from copy import deepcopy
from math import exp
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from torch.nn import functional as F

from sleep_benchmark import REGRESSION, save_json
from ai_sleep.evaluation import GENERAL_LANGUAGE_PROBES, PROBE_ATOL, PROBE_RTOL, answer_loss
from ai_sleep.huggingface_integration import GPT2_MODEL_REVISION, create_sleep_enabled_model
from ai_sleep.maintenance import (
    mask_attention_head, prune_attention_head, rank_attention_heads, recalibrate_layer_norms,
)
from ai_sleep.training import _base_hash, _batch, _file_hash, load_adapter


CALIBRATION = (
    "The grocer rolled up the awning and arranged the oranges in wooden crates.",
    "When the fog lifted, the fishing boats could see the entrance to the harbor.",
    "The nurse checked the name on the chart before bringing the patient a glass of water.",
    "Sam put the clean sheets in the cupboard and carried the towel back to the bathroom.",
    "A plumber shut off the water before taking the old valve apart.",
    "The conductor raised her hands and waited for the audience to fall silent.",
    "We followed the gravel path around the pond to reach the picnic tables.",
    "The coach counted the helmets, then asked the players to gather at the gate.",
    "The mechanic set the screws in a small dish so they would be easy to find later.",
    "On the way home, Mira stopped to buy bread and a dozen eggs.",
    "A thin layer of ice had formed on the steps overnight.",
    "The cashier called the next customer while her colleague opened a second register.",
    "They set up folding chairs and tested the microphone before the ceremony.",
    "The cyclist waited for the bus to pass before turning left.",
    "The clerk read the address twice and slid the package onto the shelf.",
    "At sunset, the keeper climbed the stairs to switch on the lamp.",
)
HELDOUT = REGRESSION + (
    "The elevator paused on the fifth floor before continuing to the lobby.",
    "After the storm, branches lay across the road and blocked the bus lane.",
    "Two friends split the lunch bill and left a tip for the server.",
    "The photographer moved closer to the window to take advantage of the light.",
    "The teacher unfolded the map and pinned it to the board.",
    "We washed the tomatoes before slicing them for the salad.",
    "The farmer repaired the fence after finding one of the gates open.",
    "Inside the train, an empty seat stood across from the door.",
    "The tailor marked the hem with chalk and checked the length a second time.",
    "After dinner, a child carried the dishes from the table to the sink.",
    "The cleaner set a warning sign beside the wet floor.",
    "A stack of envelopes slid off the desk when someone opened the drawer.",
    "As the tide went out, the sandbar grew wider and easier to cross.",
    "The carpenter measured the shelf before making the first cut.",
    "A dog trotted alongside its owner until they reached the park.",
    "Once the crowd had left, the groundskeeper picked up the cups on the lawn.",
)
MAX_PERPLEXITY_REGRESSION = 5.0


def batches(texts, model, tokenizer, size):
    ids = [tokenizer.encode(text, add_special_tokens=False) for text in texts]
    rows = [(tokens, [-100] + tokens[1:]) for tokens in ids]
    return tuple(_batch(rows[start:start + size], model, tokenizer.eos_token_id)
                 for start in range(0, len(rows), size))


def language_scores(model, data):
    loss_sum = correct = tokens = 0
    with torch.inference_mode():
        for batch in data:
            labels = batch["labels"][:, 1:]
            logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                           use_cache=False).logits[:, :-1].float()
            loss = F.cross_entropy(logits.transpose(1, 2), labels, reduction="sum")
            if not torch.isfinite(loss).item():
                raise ValueError("Non-finite held-out language loss")
            loss_sum += loss.item()
            correct += logits.argmax(dim=-1).eq(labels).sum().item()
            tokens += labels.ne(-100).sum().item()
    loss = loss_sum / tokens
    return {"loss": loss, "perplexity": exp(loss), "correct": correct, "tokens": tokens}


def deltas(before, after):
    if before["tokens"] != after["tokens"]:
        raise ValueError("Models did not score the same number of tokens")
    return {
        "loss_delta": after["loss"] - before["loss"],
        "perplexity_change_percent": 100 * (after["perplexity"] / before["perplexity"] - 1),
        "accuracy_change_pp": 100 * (after["correct"] - before["correct"]) / before["tokens"],
    }


def projection_shapes(attention):
    return {
        "heads": attention.num_heads,
        "qkv_weight": list(attention.c_attn.weight.shape),
        "output_weight": list(attention.c_proj.weight.shape),
    }


def attention_macs(model, length):
    """Estimate dense projection and causal attention multiply-accumulates."""
    pairs = length * (length + 1) // 2
    return sum(
        length * (block.attn.c_attn.weight.numel() + block.attn.c_proj.weight.numel())
        + 2 * pairs * block.attn.split_size
        for block in model.transformer.h
    )


def cache_metrics(model, ids, layer):
    with torch.inference_mode():
        prefill = model(input_ids=ids[:, :-1], use_cache=True, logits_to_keep=1)
        continued = model(input_ids=ids[:, -1:], past_key_values=prefill.past_key_values,
                          use_cache=True, logits_to_keep=1)
        fresh = model(input_ids=ids, use_cache=False, logits_to_keep=1)
        torch.testing.assert_close(continued.logits, fresh.logits, rtol=PROBE_RTOL, atol=PROBE_ATOL)
    cache = continued.past_key_values
    return {
        "key_shape": list(cache.layers[layer].keys.shape),
        "bytes": sum(t.numel() * t.element_size()
                     for entry in cache.layers for t in (entry.keys, entry.values)),
        "continuation_max_abs_logit_error": (continued.logits - fresh.logits).abs().max().item(),
    }


def paired_latency(before, after, ids):
    times = {"baseline": [], "candidate": []}
    pairs = [("baseline", before), ("candidate", after)]
    with torch.inference_mode():
        for trial in range(28):
            order = pairs if trial % 2 == 0 else reversed(pairs)
            for name, model in order:
                start = perf_counter()
                model(input_ids=ids, use_cache=False, logits_to_keep=1)
                elapsed = perf_counter() - start
                if trial >= 4:
                    times[name].append(elapsed)
    return {
        "trials_per_model": len(times["baseline"]),
        "baseline_median_ms": 1000 * median(times["baseline"]),
        "candidate_median_ms": 1000 * median(times["candidate"]),
        "median_paired_candidate_minus_baseline_ms": 1000 * median(
            candidate - baseline
            for baseline, candidate in zip(times["baseline"], times["candidate"])
        ),
    }


def peft_compatibility(model, pruned, path, layer):
    from peft import PeftModel

    adapter, _, _ = load_adapter(deepcopy(model), path, GPT2_MODEL_REVISION)
    before = adapter.get_base_model().transformer.h[layer].attn.c_attn
    lora_shape = list(before.lora_B["default"].weight.shape)
    del adapter, before
    try:
        PeftModel.from_pretrained(deepcopy(pruned), str(path.resolve()),
                                  is_trainable=False, local_files_only=True)
    except (RuntimeError, ValueError) as error:
        if "size mismatch" not in str(error) or "lora_B" not in str(error):
            raise
        return {
            "unchanged_model_loaded": True, "pruned_model_loaded": False,
            "lora_b_shape": lora_shape,
            "pruned_qkv_output_width": pruned.transformer.h[layer].attn.c_attn.nf,
            "error": str(error),
        }
    return {"unchanged_model_loaded": True, "pruned_model_loaded": True}


def pruning_trial(model, tokenizer, calibration, heldout, adapter_path):
    started = perf_counter()
    baseline_loss, ordered = rank_attention_heads(model, calibration)
    timing = {"rank_seconds": perf_counter() - started}
    best = ordered[0]
    layer, head = best["layer"], best["head"]
    started = perf_counter()
    candidate = prune_attention_head(model, layer, head)
    timing["copy_and_prune_seconds"] = perf_counter() - started
    max_error = 0
    for batch in heldout:
        inputs = {name: batch[name] for name in ("input_ids", "attention_mask")}
        with torch.inference_mode():
            with mask_attention_head(model.transformer.h[layer].attn, head):
                masked = model(**inputs, use_cache=False).logits
            pruned = candidate(**inputs, use_cache=False).logits
            torch.testing.assert_close(pruned, masked, rtol=PROBE_RTOL, atol=PROBE_ATOL)
            max_error = max(max_error, (pruned - masked).abs().max().item())
    ids = tokenizer(" ".join(CALIBRATION), return_tensors="pt",
                    add_special_tokens=False).input_ids[:, :128].to(model.device)
    return candidate, {
        "selected": best, "head_ranking": ordered,
        "baseline_calibration_loss": baseline_loss,
        "ranking_forward_positions": (len(ordered) + 1)
                                     * sum(batch["input_ids"].numel() for batch in calibration),
        "masked_vs_pruned_max_abs_logit_error": max_error,
        "before_projection": projection_shapes(model.transformer.h[layer].attn),
        "after_projection": projection_shapes(candidate.transformer.h[layer].attn),
        "before_parameters": model.num_parameters(),
        "after_parameters": candidate.num_parameters(),
        "prefill_tokens": ids.shape[1],
        "before_attention_mac_estimate": attention_macs(model, ids.shape[1]),
        "after_attention_mac_estimate": attention_macs(candidate, ids.shape[1]),
        "before_cache": cache_metrics(model, ids, layer),
        "after_cache": cache_metrics(candidate, ids, layer),
        "latency": paired_latency(model, candidate, ids),
        "peft_compatibility": peft_compatibility(model, candidate, adapter_path, layer),
        **timing,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--operation", choices=("pruning", "layernorm"), required=True)
    parser.add_argument("--adapter-path", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if not args.model_path.is_dir():
        parser.error("--model-path must be a directory with the pinned GPT-2 snapshot")
    if args.operation == "pruning" and (args.adapter_path is None or not args.adapter_path.is_dir()):
        parser.error("pruning requires a local LoRA checkpoint for the compatibility check")
    if len(set(CALIBRATION + HELDOUT + GENERAL_LANGUAGE_PROBES)) != (
        len(CALIBRATION) + len(HELDOUT) + len(GENERAL_LANGUAGE_PROBES)
    ):
        raise ValueError("Calibration, held-out passages, and regression probes must be disjoint")
    torch.set_num_threads(args.threads)
    model_path = args.model_path.resolve()
    snapshot_hash = _file_hash(model_path / "model.safetensors")
    adapter = create_sleep_enabled_model(str(model_path), execution_mode="real",
                                         local_files_only=True, revision=GPT2_MODEL_REVISION)
    model, tokenizer = adapter.model, adapter.tokenizer
    base_hash = _base_hash(model)
    calibration = batches(CALIBRATION, model, tokenizer, 4)
    heldout = batches(HELDOUT, model, tokenizer, 4)
    probes = batches(GENERAL_LANGUAGE_PROBES, model, tokenizer, 4)
    before, before_probe = language_scores(model, heldout), language_scores(model, probes)
    if args.operation == "pruning":
        candidate, operation = pruning_trial(model, tokenizer, calibration, heldout, args.adapter_path)
    else:
        start = perf_counter()
        candidate, operation = recalibrate_layer_norms(model, calibration)
        operation["copy_and_train_seconds"] = perf_counter() - start
    after, after_probe = language_scores(candidate, heldout), language_scores(candidate, probes)
    heldout_delta = deltas(before, after)
    probe_delta = deltas(before_probe, after_probe)
    passes_quality = (
        heldout_delta["perplexity_change_percent"] <= MAX_PERPLEXITY_REGRESSION
        and probe_delta["perplexity_change_percent"] <= MAX_PERPLEXITY_REGRESSION
    )
    if args.operation == "pruning":
        passed = passes_quality and operation["after_parameters"] < operation["before_parameters"]
        eligible_with_lora = passed and operation["peft_compatibility"]["pruned_model_loaded"]
    else:
        passed = passes_quality and heldout_delta["loss_delta"] < 0
        eligible_with_lora = None
        operation["baseline_calibration_loss"] = answer_loss(model, calibration)
    operation["candidate_calibration_loss"] = answer_loss(candidate, calibration)
    if _base_hash(model) != base_hash or language_scores(model, heldout) != before:
        raise RuntimeError("The reference GPT-2 model changed during the candidate trial")
    if _file_hash(model_path / "model.safetensors") != snapshot_hash:
        raise RuntimeError("The local GPT-2 snapshot changed during the trial")
    result = {
        "operation": args.operation, "model_revision": GPT2_MODEL_REVISION,
        "model_sha256": snapshot_hash, "reference_model_unchanged": True,
        "device": str(model.device), "threads": args.threads,
        "calibration_passages": len(CALIBRATION), "heldout_passages": len(HELDOUT),
        "guard_passages": len(GENERAL_LANGUAGE_PROBES),
        "heldout": {"baseline": before, "candidate": after, **heldout_delta},
        "general_language_guard": {"baseline": before_probe, "candidate": after_probe, **probe_delta},
        "max_perplexity_regression_percent": MAX_PERPLEXITY_REGRESSION,
        "passes_independent_gate": passed,
        "eligible_with_lora": eligible_with_lora,
        "details": operation,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_json(args.output, result)
    print(
        f"{args.operation}: held-out PPL {before['perplexity']:.6f} -> {after['perplexity']:.6f}; "
        f"next-token correct {before['correct']} -> {after['correct']} of {before['tokens']}; "
        f"independent gate={passed}; reference unchanged",
        flush=True,
    )


if __name__ == "__main__":
    main()
