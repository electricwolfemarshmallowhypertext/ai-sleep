"""Validate the fixed ten-wave schedule with the full-workload LoRA recipe."""

import argparse
from collections import defaultdict
from copy import deepcopy
from hashlib import sha256
import json
from math import exp
from pathlib import Path
from random import Random
from time import perf_counter

import torch
from torch.nn import functional as F

from lora_learning_control import (
    ANCHOR_WEIGHT, BATCH_SIZE, CALIBRATION, LEARNING_RATE, MAX_LANGUAGE_RATIO,
    add_adapter, cached_rows, capture_prefix, encode_questions, load, next_logits,
)
from sleep_benchmark import (
    CHUNK, DEV, FIXED_TICKS, GPT2_MODEL_REVISION, HOLDOUT, SEEDS, TRAIN,
    WorkMeter, dataset, recall, regression_perplexity, save_json, training_data,
)
from ai_sleep.evaluation import general_language_loss
from ai_sleep.training import _base_hash, _save_adapter


STEPS_PER_CYCLE = 100
CHECK_INTERVAL = 20
MAX_RECALL_DROP_PP = 5
MIN_RECALL_GAIN_PP = 10


def predict(model, cache, count):
    features, targets = cache
    hits = []
    loss = 0.0
    with torch.inference_mode():
        for x, y in zip(features[:count].split(BATCH_SIZE), targets[:count].split(BATCH_SIZE), strict=True):
            logits = next_logits(model, x, last_only=True)
            hits.append(logits.argmax(dim=1).eq(y))
            loss += F.cross_entropy(logits, y, reduction="sum").item()
    return torch.cat(hits), loss / count


def patterns(model, tokenizer, facts, forms):
    return cached_rows(model, *encode_questions(tokenizer, facts, forms))


def heldout_hits(model, caches, count):
    return torch.stack([predict(model, cache, count)[0] for cache in caches], dim=1)


def sampled_rows(start, stop, count, rng):
    if count == 0:
        return torch.empty(0, dtype=torch.long)
    size = stop - start
    return torch.cat([torch.randperm(size, generator=rng) + start
                      for _ in range((count + size - 1) // size)])[:count]


def cycle_batches(previous, arrived, seed, tick):
    rng = torch.Generator().manual_seed(seed + tick * 10_000)
    replay_count = BATCH_SIZE // 2 if previous else 0
    new_count = BATCH_SIZE - replay_count
    old_limit = previous * len(TRAIN)
    new_limit = arrived * len(TRAIN)
    fresh = sampled_rows(old_limit, new_limit, new_count * STEPS_PER_CYCLE, rng)
    replay = sampled_rows(0, old_limit, replay_count * STEPS_PER_CYCLE, rng)
    return torch.cat((fresh.view(STEPS_PER_CYCLE, new_count),
                      replay.view(STEPS_PER_CYCLE, replay_count)), dim=1)


def snapshot(parameters):
    return [parameter.detach().clone() for parameter in parameters]


@torch.no_grad()
def restore(parameters, state):
    for parameter, value in zip(parameters, state, strict=True):
        parameter.copy_(value)


def run_cycle(candidate, optimizer, parameters, train, dev, plain, before,
              previous, arrived, seed, tick, probe_limit, meter, tokenizer):
    model = candidate.get_base_model()
    meter.phase = "candidate_dev"
    initial_hits, initial_loss = predict(model, dev, arrived)
    initial_correct = int(initial_hits.sum())
    old_correct = int(initial_hits[:previous].sum())
    best_score = (initial_correct, -initial_loss)
    best_weights = before
    best_optimizer = deepcopy(optimizer.state_dict())
    selected_step = None
    checks = []
    examples = language_tokens = 0
    for step, indexes in enumerate(cycle_batches(previous, arrived, seed, tick), 1):
        meter.phase = "factual_training"
        x, y = train
        factual = F.cross_entropy(next_logits(model, x[indexes], last_only=True), y[indexes])
        meter.phase = "language_anchor_training"
        prior_steps = FIXED_TICKS.index(tick) * STEPS_PER_CYCLE
        context, reference = plain[(prior_steps + step - 1) % len(plain)]
        logits = next_logits(model, context, last_only=False).flatten(0, 1)
        drift = F.kl_div(logits.log_softmax(-1), reference, reduction="batchmean", log_target=True)
        optimizer.zero_grad(set_to_none=True)
        (factual + ANCHOR_WEIGHT * drift).backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
        optimizer.step()
        examples += len(indexes)
        language_tokens += reference.shape[0]
        if step % CHECK_INTERVAL:
            continue

        meter.phase = "candidate_dev"
        hits, loss = predict(model, dev, arrived)
        correct = int(hits.sum())
        old_change = int(hits[:previous].sum()) - old_correct
        meter.phase = "candidate_language_probe"
        probe = exp(general_language_loss(candidate, tokenizer))
        eligible = probe <= probe_limit and 20 * -old_change <= previous
        checks.append({"step": step, "calibration_correct": correct, "calibration_loss": loss,
                       "earlier_calibration_correct_change": old_change,
                       "general_probe_perplexity": probe, "eligible": eligible})
        if eligible and (correct, -loss) > best_score:
            best_score = correct, -loss
            best_weights = snapshot(parameters)
            best_optimizer = deepcopy(optimizer.state_dict())
            selected_step = step

    optimizer.zero_grad(set_to_none=True)
    restore(parameters, best_weights)
    optimizer.load_state_dict(best_optimizer)
    return best_weights, {
        "tick": tick, "new_facts": arrived - previous, "earlier_facts": previous,
        "steps": STEPS_PER_CYCLE, "factual_answer_tokens": examples, "language_anchor_tokens": language_tokens,
        "selected_step": selected_step, "validation": checks,
    }


def run(args):
    initial = load(args.model_path)
    model, tokenizer = initial.model, initial.tokenizer
    facts, _ = dataset(args.seed, tokenizer)
    reference_hash = _base_hash(model)
    meter = WorkMeter(model.transformer)
    block_positions = defaultdict(int)

    def record_block(_block, values, named):
        data = values[0] if values else named["hidden_states"]
        block_positions[meter.phase] += data.shape[0] * data.shape[1]

    model.transformer.h[-1].register_forward_pre_hook(record_block, with_kwargs=True)
    meter.phase = "base_probe"
    base_probe = exp(general_language_loss(model, tokenizer))
    base_regression = regression_perplexity(model, tokenizer)
    meter.phase = "frozen_feature_extraction"
    train = patterns(model, tokenizer, facts, TRAIN)
    dev = patterns(model, tokenizer, facts, (DEV,))
    holdout = [patterns(model, tokenizer, facts, (form,)) for form in HOLDOUT]
    plain = []
    with torch.no_grad():
        for passage in CALIBRATION:
            ids = tokenizer(passage, add_special_tokens=False, return_tensors="pt").input_ids
            prefix, _ = capture_prefix(model, ids)
            plain.append((prefix, next_logits(model, prefix, last_only=False).flatten(0, 1).log_softmax(-1)))
    meter.phase = "static_holdout"
    static_correct = int(heldout_hits(model, holdout, len(facts)).sum())

    candidate = add_adapter(model, args.seed).eval()
    parameters = [p for p in candidate.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=LEARNING_RATE)
    states = []
    cycles = []
    previous = 0
    previous_state = snapshot(parameters)
    checkpoint = None
    for tick in FIXED_TICKS:
        arrived = min(tick * CHUNK, len(facts))
        state, entry = run_cycle(
            candidate, optimizer, parameters, train, dev, plain, previous_state, previous, arrived,
            args.seed, tick, MAX_LANGUAGE_RATIO * base_probe, meter, tokenizer,
        )
        if entry["selected_step"] is not None:
            if _base_hash(candidate) != reference_hash:
                raise ValueError("The frozen GPT-2 base changed")
            observations, _ = training_data(facts, range(arrived), Random(args.seed))
            checkpoint = args.checkpoints / str(args.seed) / f"tick-{tick:02}"
            entry["checkpoint_revision"] = _save_adapter(
                candidate, checkpoint, GPT2_MODEL_REVISION, reference_hash,
                observations, perf_counter() + 120,
            )
        states.append(state)
        cycles.append(entry)
        previous_state = state
        previous = arrived
        print(f"seed={args.seed} tick={tick} arrived={arrived} selected={entry['selected_step']}", flush=True)

    meter.phase = "cycle_holdout_audit"
    previous_hits = None
    for state, entry in zip(states, cycles, strict=True):
        restore(parameters, state)
        earlier = entry["earlier_facts"]
        hits = heldout_hits(model, holdout, earlier + entry["new_facts"])
        entry["heldout_correct"] = int(hits.sum())
        entry["heldout_total"] = hits.numel()
        if earlier:
            before = int(previous_hits[:earlier].sum())
            after = int(hits[:earlier].sum())
            entry["earlier_heldout_correct_before"] = before
            entry["earlier_heldout_correct_after"] = after
            entry["earlier_heldout_total"] = earlier * len(HOLDOUT)
            entry["earlier_recall_change_pp"] = 100 * (after - before) / entry["earlier_heldout_total"]
        previous_hits = hits

    restored = load(args.model_path, checkpoint)
    final_meter = WorkMeter(restored.model.get_base_model().transformer if checkpoint
                            else restored.model.transformer)
    final_meter.phase = "final_reloaded_evaluation"
    answers = recall(restored.model, restored.tokenizer, facts, range(len(facts)))
    perplexity = regression_perplexity(restored.model, restored.tokenizer)
    last_revision = next((c["checkpoint_revision"] for c in reversed(cycles) if "checkpoint_revision" in c), None)
    if last_revision and restored.controller.model_state.model_revision != last_revision:
        raise RuntimeError("The final checkpoint revision did not restore")
    final_correct = sum(row["correct"] for row in answers)
    for row in answers:
        fact = facts[row["fact"]]
        form = next(i for i, template in enumerate(HOLDOUT)
                    if template.format(name=fact.name) == row["question"])
        if row["correct"] != bool(previous_hits[row["fact"], form]):
            raise RuntimeError("Cached audit differs from the reloaded model's exact score")
    recall_gain = 100 * (final_correct - static_correct) / len(answers)
    worst_drop = min(c["earlier_recall_change_pp"] for c in cycles if c["earlier_facts"])
    ppl_change = 100 * (perplexity / base_regression - 1)
    gates = {
        "new_recall": recall_gain >= MIN_RECALL_GAIN_PP,
        "earlier_recall": worst_drop >= -MAX_RECALL_DROP_PP,
        "general_language": perplexity <= MAX_LANGUAGE_RATIO * base_regression,
    }
    report = {
        "seed": args.seed, "schedule": "fixed", "model_revision": GPT2_MODEL_REVISION,
        "data_sha256": sha256(json.dumps([f.__dict__ for f in facts], sort_keys=True).encode()).hexdigest(),
        "ticks": FIXED_TICKS, "steps": len(cycles) * STEPS_PER_CYCLE,
        "static_correct": static_correct, "heldout_correct": final_correct, "heldout_total": len(answers),
        "recall_gain_pp": recall_gain, "worst_earlier_recall_change_pp": worst_drop,
        "regression_perplexity": perplexity, "static_regression_perplexity": base_regression,
        "perplexity_change_percent": ppl_change, "gates": gates,
        "checkpoint_revision": last_revision, "checkpoint_reloaded": checkpoint is not None,
        "work": {
            "full_model": meter.snapshot(), "final_reloaded_model": final_meter.snapshot(),
            "final_block_positions_by_phase": dict(block_positions),
            "factual_answer_tokens": sum(c["factual_answer_tokens"] for c in cycles),
            "language_anchor_tokens": sum(c["language_anchor_tokens"] for c in cycles),
        },
        "cycles": cycles, "heldout_answers": answers,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    save_json(args.output / f"{args.seed}.json", report)
    print(f"seed={args.seed} heldout={final_correct}/{len(answers)} recall_gain={recall_gain:+.2f}pp "
          f"worst_earlier={worst_drop:+.2f}pp perplexity={ppl_change:+.2f}% gates={gates}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    if not args.model_path.is_dir():
        parser.error("--model-path must be a local GPT-2 snapshot")
    if (args.output / f"{args.seed}.json").exists() or (args.checkpoints / str(args.seed)).exists():
        parser.error("Use fresh output and checkpoint directories for this seed")
    torch.set_num_threads(args.threads)
    run(args)


if __name__ == "__main__":
    main()
