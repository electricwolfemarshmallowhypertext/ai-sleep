"""Test full-workload factual learning before comparing sleep schedules."""

import argparse
from hashlib import sha256
import json
from math import exp
from pathlib import Path
from random import Random
from time import perf_counter

import torch
from peft import LoraConfig, TaskType, get_peft_model
from torch.nn import functional as F

from maintenance_audit import CALIBRATION
from sleep_benchmark import (
    DEV, GPT2_MODEL_REVISION, SEEDS, TRAIN, create_sleep_enabled_model, dataset,
    question_prompt, recall, regression_perplexity, save_json, training_data,
)
from ai_sleep.evaluation import general_language_loss
from ai_sleep.training import _base_hash, _save_adapter


RANK = 64
LEARNING_RATE = 0.001
BATCH_SIZE = 32
MAX_EPOCHS = 18
DEV_TARGET = 0.15
MAX_LANGUAGE_RATIO = 1.05
LANGUAGE_WEIGHT = 0.5
ANCHOR_WEIGHT = 8.0


def load(path, checkpoint=None):
    return create_sleep_enabled_model(str(path.resolve()), execution_mode="real",
                                      local_files_only=True, revision=GPT2_MODEL_REVISION,
                                      adapter_path=checkpoint)


def encode_questions(tokenizer, facts, forms):
    prompts, targets = [], []
    for fact in facts:
        target, = tokenizer.encode(" " + fact.answer, add_special_tokens=False)
        for form in forms:
            prompts.append(tokenizer.encode(
                question_prompt(form.format(name=fact.name)), add_special_tokens=False,
            ))
            targets.append(target)
    if len({len(ids) for ids in prompts}) != 1:
        raise ValueError("This batched control needs equal-length factual questions")
    return torch.tensor(prompts), torch.tensor(targets)


def capture_prefix(model, ids, *, verify=False):
    """Capture the real model input to its final block."""
    transformer = model.transformer
    captured = []

    def record(_block, args, kwargs):
        hidden = args[0] if args else kwargs["hidden_states"]
        captured.append(hidden.detach())

    hook = transformer.h[-1].register_forward_pre_hook(record, with_kwargs=True)
    try:
        with torch.no_grad():
            result = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[:, -1]
            prefix, = captured
            if verify:
                rebuilt = model.lm_head(transformer.ln_f(transformer.h[-1](prefix)[:, -1]))
                torch.testing.assert_close(rebuilt, result, rtol=1e-4, atol=1e-4)
    finally:
        hook.remove()
    return prefix, result


def cached_rows(model, ids, targets):
    split = ids.split(BATCH_SIZE)
    prefixes = [capture_prefix(model, batch, verify=i == 0)[0]
                for i, batch in enumerate(split)]
    return torch.cat(prefixes), targets


def next_logits(model, prefix, *, last_only):
    transformer = model.transformer
    value = transformer.h[-1](prefix)
    return model.lm_head(transformer.ln_f(value[:, -1] if last_only else value[:, :-1]))


def validation(model, cache):
    features, targets = cache
    matched = 0
    total_loss = 0.0
    with torch.inference_mode():
        for batch, target in zip(features.split(BATCH_SIZE), targets.split(BATCH_SIZE)):
            logits = next_logits(model, batch, last_only=True)
            matched += int(logits.argmax(-1).eq(target).sum())
            total_loss += F.cross_entropy(logits, target, reduction="sum").item()
    return matched, total_loss / len(features)


def add_adapter(model, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return get_peft_model(model, LoraConfig(
            task_type=TaskType.CAUSAL_LM, r=RANK, lora_alpha=2 * RANK,
            target_modules=["c_attn", "c_fc", "c_proj"],
            layers_to_transform=[len(model.transformer.h) - 1], layers_pattern="h",
            lora_dropout=0.0, fan_in_fan_out=True, bias="none",
        ))


def run(args):
    initial = load(args.model_path)
    model, tokenizer = initial.model, initial.tokenizer
    reference_hash = _base_hash(model)
    facts, _ = dataset(args.seed, tokenizer)
    train_ids, train_targets = encode_questions(tokenizer, facts, TRAIN)
    dev_ids, dev_targets = encode_questions(tokenizer, facts, (DEV,))
    train, _ = cached_rows(model, train_ids, train_targets)
    dev = cached_rows(model, dev_ids, dev_targets)
    plain = []
    for passage in CALIBRATION:
        ids = tokenizer(passage, add_special_tokens=False, return_tensors="pt").input_ids
        prefix, _ = capture_prefix(model, ids)
        with torch.no_grad():
            reference = next_logits(model, prefix, last_only=False).flatten(0, 1).log_softmax(-1)
        plain.append((prefix, ids[:, 1:].reshape(-1), reference))
    before_probe = exp(general_language_loss(model, tokenizer))
    before_regression = regression_perplexity(model, tokenizer)
    candidate = add_adapter(model, args.seed).eval()
    if any(".lora_" not in name for name, p in candidate.named_parameters() if p.requires_grad):
        raise ValueError("A frozen parameter became trainable")
    parameters = [p for p in candidate.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=LEARNING_RATE)
    rng = torch.Generator().manual_seed(args.seed)
    factual_tokens = prose_tokens = steps = consecutive = 0
    best = None
    logs = []
    started = perf_counter()
    for epoch in range(1, MAX_EPOCHS + 1):
        for ix in torch.randperm(len(train), generator=rng).split(BATCH_SIZE):
            fact_logits = next_logits(model, train[ix], last_only=True)
            context, tokens, reference = plain[steps % len(plain)]
            prose_logits = next_logits(model, context, last_only=False).flatten(0, 1)
            loss = F.cross_entropy(fact_logits, train_targets[ix])
            if args.anchor_language:
                drift = F.kl_div(prose_logits.log_softmax(-1), reference,
                                 reduction="batchmean", log_target=True)
                loss = loss + ANCHOR_WEIGHT * drift
            else:
                loss = loss + LANGUAGE_WEIGHT * F.cross_entropy(prose_logits, tokens)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
            optimizer.step()
            factual_tokens += ix.numel()
            prose_tokens += tokens.numel()
            steps += 1
        correct, dev_loss = validation(model, dev)
        probe = exp(general_language_loss(candidate, tokenizer))
        eligible = probe <= MAX_LANGUAGE_RATIO * before_probe
        log = {"epoch": epoch, "calibration_correct": correct, "calibration_loss": dev_loss,
               "fixed_probe_perplexity": probe, "language_guard": eligible}
        logs.append(log)
        print(f"seed={args.seed} epoch={epoch} validation={correct}/1000 "
              f"probe_ppl={probe:.2f} guard={eligible}", flush=True)
        if eligible and (best is None or correct > best[0]):
            best = correct, epoch, [param.detach().clone() for param in parameters]
        consecutive = consecutive + 1 if eligible and correct / len(facts) >= DEV_TARGET else 0
        if consecutive >= 2:
            break

    out = args.output / str(args.seed)
    out.mkdir(parents=True, exist_ok=True)
    result = {
        "seed": args.seed, "data_sha256": sha256(json.dumps(
            [fact.__dict__ for fact in facts], sort_keys=True).encode()).hexdigest(),
        "rank": RANK, "learning_rate": LEARNING_RATE, "batch_size": BATCH_SIZE,
        "language_objective": "frozen-model KL" if args.anchor_language else "calibration text loss",
        "trainable_parameters": sum(p.numel() for p in parameters),
        "steps": steps, "factual_answer_tokens": factual_tokens, "language_target_tokens": prose_tokens,
        "elapsed_seconds": perf_counter() - started,
        "baseline_probe_perplexity": before_probe,
        "baseline_regression_perplexity": before_regression, "epochs": logs,
    }
    if _base_hash(candidate) != reference_hash:
        raise ValueError("The frozen base changed during the control")
    if best is not None:
        correct, epoch, state = best
        with torch.no_grad():
            for param, value in zip(parameters, state):
                param.copy_(value)
        candidate.requires_grad_(False)
        checkpoint = args.checkpoints / str(args.seed) / "control"
        observations, _ = training_data(facts, range(len(facts)), Random(args.seed))
        revision = _save_adapter(candidate, checkpoint, GPT2_MODEL_REVISION, reference_hash,
                                 observations, perf_counter() + 120)
        restored = load(args.model_path, checkpoint)
        if restored.controller.model_state.model_revision != revision:
            raise RuntimeError("Saved control checkpoint did not reload")
        answers = recall(restored.model, restored.tokenizer, facts, range(len(facts)))
        regression = regression_perplexity(restored.model, restored.tokenizer)
        heldout_correct = sum(row["correct"] for row in answers)
        result.update(selected_epoch=epoch, calibration_correct=correct, checkpoint=revision,
                      heldout_correct=heldout_correct, heldout_total=len(answers),
                      regression_perplexity=regression, heldout_answers=answers,
                      passes_learning_control=heldout_correct / len(answers) >= 0.10
                      and regression <= MAX_LANGUAGE_RATIO * before_regression)
        print(f"seed={args.seed} reloaded heldout={heldout_correct}/{len(answers)} "
              f"regression_ppl={regression:.2f} baseline={before_regression:.2f}", flush=True)
    else:
        result["passes_learning_control"] = False
    save_json(out / "control.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--checkpoints", required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int, choices=SEEDS)
    parser.add_argument("--threads", default=8, type=int)
    parser.add_argument("--anchor-language", action="store_true")
    args = parser.parse_args()
    if not args.model_path.is_dir():
        parser.error("--model-path must be a local snapshot")
    if (args.checkpoints / str(args.seed) / "control").exists():
        parser.error("Use a fresh checkpoint directory for this run")
    torch.set_num_threads(args.threads)
    run(args)


if __name__ == "__main__":
    main()
