"""Test a question-only factual output adapter on frozen local GPT-2."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path
from time import perf_counter

import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F

from sleep_benchmark import (
    CHUNK, DEV, FACTS_PER_WAVE, FIXED_TICKS, GPT2_MODEL_REVISION, HOLDOUT, PALETTE,
    SEEDS, TRAIN, WAVES, create_sleep_enabled_model, dataset, question_prompt, save_json,
)
from maintenance_audit import CALIBRATION


BATCH_SIZE = 64
CYCLE_STEPS = 300
TOTAL_STEPS = WAVES * CYCLE_STEPS
WIDTH = 1024
LEARNING_RATE = 0.003
GUARD_BATCH_SIZE = 32
GUARD_PENALTY = 0.25


def readout(width, colors, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(width, WIDTH), nn.GELU(), nn.Linear(WIDTH, colors))
        nn.init.zeros_(net[-1].weight)
        nn.init.zeros_(net[-1].bias)
    return net


def encode_questions(model, tokenizer, facts, forms, palette):
    """Pool the question's GPT-2 token embeddings and record frozen LM scores."""
    buckets = defaultdict(list)
    for index, fact in enumerate(facts):
        for offset, form in enumerate(forms):
            ids = tokenizer.encode(question_prompt(form.format(name=fact.name)),
                                   add_special_tokens=False)
            buckets[len(ids)].append((index * len(forms) + offset, ids))
    size = len(facts) * len(forms)
    width = model.config.hidden_size
    result = {
        "features": torch.empty(size, width),
        "base": torch.empty(size, len(palette)),
        "other_logsumexp": torch.empty(size),
        "other_score": torch.empty(size),
        "other_token": torch.empty(size, dtype=torch.long),
        "targets": torch.tensor([PALETTE.index(fact.answer) for fact in facts for _ in forms]),
        "positions": 0,
    }
    with torch.inference_mode():
        for rows in buckets.values():
            for start in range(0, len(rows), 32):
                group = rows[start:start + 32]
                indexes = [row[0] for row in group]
                ids = torch.tensor([row[1] for row in group], device=model.device)
                embeddings = model.transformer.wte(ids).sum(dim=1)
                result["features"][indexes] = (F.normalize(embeddings) * sqrt(width)).cpu()
                logits = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[:, -1]
                result["base"][indexes] = logits[:, palette].cpu()
                logits[:, palette] = -torch.inf
                other_score, other_token = logits.max(dim=1)
                result["other_score"][indexes] = other_score.cpu()
                result["other_token"][indexes] = other_token.cpu()
                result["other_logsumexp"][indexes] = logits.logsumexp(dim=1).cpu()
                result["positions"] += ids.numel()
    return result


def predictions(net, data, palette, end):
    with torch.inference_mode():
        scores = data["base"][:end] + net(data["features"][:end])
        # Sort the answer token IDs so equal logits use the same tie rule as argmax.
        ordered = palette.argsort()
        values, offsets = scores[:, ordered].max(dim=1)
        tokens = palette[ordered[offsets]]
        other_score = data["other_score"][:end]
        other_token = data["other_token"][:end]
        use_color = (values > other_score) | ((values == other_score) & (tokens < other_token))
        return torch.where(use_color, tokens, other_token)


def accuracy(net, data, palette, end):
    tokens = predictions(net, data, palette, end)
    return int(tokens.eq(palette[data["targets"][:end]]).sum())


def stream(start, stop, needed, rng):
    size = stop - start
    if needed == 0:
        return torch.empty(0, dtype=torch.long)
    orders = [torch.randperm(size, generator=rng) + start
              for _ in range((needed + size - 1) // size)]
    return torch.cat(orders)[:needed]


def fit_cycle(net, optimizer, data, guard, previous, arrived, steps, seed):
    rng = torch.Generator().manual_seed(seed)
    old_count = BATCH_SIZE // 2 if previous else 0
    new_count = BATCH_SIZE - old_count
    boundary = previous * len(TRAIN)
    fresh = stream(boundary, arrived * len(TRAIN), steps * new_count, rng).view(steps, new_count)
    replay = stream(0, boundary, steps * old_count, rng).view(steps, old_count)
    positive = torch.cat((fresh, replay), dim=1)
    guard_indexes = (
        stream(0, len(guard), steps * GUARD_BATCH_SIZE, rng).view(steps, GUARD_BATCH_SIZE)
        if guard is not None else (None,) * steps
    )
    for indices, neutral in zip(positive, guard_indexes):
        color_logits = data["base"][indices] + net(data["features"][indices])
        # The residual changes only palette logits. A single logsumexp bucket
        # gives exactly the cross-entropy denominator of the untouched vocabulary.
        logits = torch.cat((color_logits, data["other_logsumexp"][indices, None]), dim=1)
        loss = F.cross_entropy(logits, data["targets"][indices])
        if neutral is not None:
            loss = loss + GUARD_PENALTY * net(guard[neutral]).square().mean()
        if not torch.isfinite(loss):
            raise ValueError("Factual adapter produced a non-finite loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()


def proportional_budget(arrived, total_facts):
    return round(TOTAL_STEPS * arrived * (arrived + FACTS_PER_WAVE)
                 / (total_facts * (total_facts + FACTS_PER_WAVE)))


def train_schedule(train, dev, palette, guard, seed, policy):
    net = readout(train["features"].shape[1], len(palette), seed)
    optimizer = torch.optim.AdamW(net.parameters(), lr=LEARNING_RATE)
    total_facts = WAVES * FACTS_PER_WAVE
    previous = spent = 0
    events = []
    observations = []
    started = perf_counter()
    for tick in range(1, 22):
        arrived = min(tick * CHUNK, total_facts)
        if policy == "adaptive":
            due = (arrived - previous) >= FACTS_PER_WAVE
            steps = proportional_budget(arrived, total_facts) - spent
        else:
            due = tick in FIXED_TICKS
            planned = FACTS_PER_WAVE * (len(events) + 1)
            steps = (CYCLE_STEPS if policy == "fixed"
                     else proportional_budget(planned, total_facts) - spent)
        if due:
            fit_cycle(net, optimizer, train, guard, previous, arrived, steps, seed + tick * 10_000)
            events.append({"tick": tick, "new_facts": arrived - previous, "steps": steps})
            previous = arrived
            spent += steps
        observations.append({
            "tick": tick, "arrived": arrived,
            "correct": accuracy(net, dev, palette, arrived),
        })
    if previous != total_facts or spent != TOTAL_STEPS or len(events) != WAVES:
        raise RuntimeError(f"{policy} did not finish its declared workload")
    return net, {
        "policy": policy, "seed": seed, "steps": spent, "examples": spent * BATCH_SIZE,
        "guard_examples": spent * GUARD_BATCH_SIZE if guard is not None else 0,
        "readout_evaluation_examples": sum(row["arrived"] for row in observations),
        "events": events, "validation_by_tick": observations,
        "dev_correct": observations[-1]["correct"], "dev_total": total_facts,
        "elapsed_seconds": perf_counter() - started,
    }


def get_model(path, seed):
    adapter = create_sleep_enabled_model(str(path.resolve()), execution_mode="real",
                                         local_files_only=True, revision=GPT2_MODEL_REVISION)
    facts, _ = dataset(seed, adapter.tokenizer)
    palette = torch.tensor([adapter.tokenizer.encode(" " + word, add_special_tokens=False)[0]
                            for word in PALETTE])
    digest = sha256(json.dumps([fact.__dict__ for fact in facts], sort_keys=True).encode()).hexdigest()
    return adapter, facts, palette, digest


def neutral_features(model, tokenizer):
    """Pool prefixes from a calibration corpus disjoint from the regression probes."""
    prefixes = []
    with torch.inference_mode():
        for passage in CALIBRATION:
            ids = tokenizer(passage, add_special_tokens=False, return_tensors="pt").input_ids.to(model.device)
            prefix = model.transformer.wte(ids)[0].cumsum(dim=0)[:-1]
            prefixes.append(F.normalize(prefix) * sqrt(model.config.hidden_size))
    return torch.cat(prefixes).cpu()


def build_training_cache(path, seed, cache_path, protect_language):
    adapter, facts, palette, digest = get_model(path, seed)
    train = encode_questions(adapter.model, adapter.tokenizer, facts, TRAIN, palette)
    dev = encode_questions(adapter.model, adapter.tokenizer, facts, (DEV,), palette)
    guard = neutral_features(adapter.model, adapter.tokenizer) if protect_language else None
    torch.save({"train": train, "dev": dev, "palette": palette, "data_sha256": digest, "guard": guard},
               cache_path)
    print(f"seed={seed} cached training and calibration features", flush=True)


def run_training(args, folder, checkpoint):
    cache_path = folder / "training-features.pt"
    if args.stage == "fixed" and not cache_path.is_file():
        build_training_cache(args.model_path, args.seed, cache_path, args.protect_language)
    cache = torch.load(cache_path, weights_only=True)
    guard = cache.get("guard")
    if (guard is not None) != args.protect_language:
        raise ValueError("Cached features use a different language protection setting")
    net, result = train_schedule(cache["train"], cache["dev"], cache["palette"], guard, args.seed, args.stage)
    result["train_feature_positions"] = cache["train"]["positions"]
    result["validation_feature_positions"] = cache["dev"]["positions"]
    result["data_sha256"] = cache["data_sha256"]
    weight_path = checkpoint / f"{args.stage}.safetensors"
    save_file(net.state_dict(), str(weight_path))
    result["adapter_sha256"] = sha256(weight_path.read_bytes()).hexdigest()
    save_json(folder / f"{args.stage}.json", result)
    print(f"seed={args.seed} {args.stage} calibration={result['dev_correct']}/{result['dev_total']} "
          f"steps={result['steps']} examples={result['examples']}", flush=True)


def run_evaluation(args, folder, checkpoint):
    adapter, facts, palette, digest = get_model(args.model_path, args.seed)
    holdout = encode_questions(adapter.model, adapter.tokenizer, facts, HOLDOUT, palette)
    size = len(holdout["targets"])
    results = {}
    target_tokens = palette[holdout["targets"]]
    policies = ("fixed", "adaptive")
    if (folder / "fixed-backloaded.json").is_file():
        policies += ("fixed-backloaded",)
    for policy in policies:
        result = json.loads((folder / f"{policy}.json").read_text(encoding="utf-8"))
        if bool(result.get("guard_examples", 0)) != args.protect_language:
            raise ValueError("Saved models use a different language protection setting")
        if result["data_sha256"] != digest:
            raise ValueError("Held-out data do not match the training seed")
        path = checkpoint / f"{policy}.safetensors"
        if sha256(path.read_bytes()).hexdigest() != result["adapter_sha256"]:
            raise ValueError("Factual adapter weights changed before evaluation")
        net = readout(holdout["features"].shape[1], len(palette), args.seed)
        net.load_state_dict(load_file(str(path)))
        predicted = predictions(net, holdout, palette, size)
        result["heldout_correct"] = int(predicted.eq(target_tokens).sum())
        result["heldout_total"] = size
        result["heldout_feature_positions"] = holdout["positions"]
        result["heldout_predicted_tokens"] = predicted.tolist()
        result["useful_work"] = {
            "frozen_gpt2_token_positions": (
                result["train_feature_positions"] + result["validation_feature_positions"] + holdout["positions"]
            ),
            "readout_training_examples": result["examples"],
            "readout_guard_training_examples": result.get("guard_examples", 0),
            "readout_scoring_examples": result["readout_evaluation_examples"] + size,
        }
        results[policy] = result
        print(f"seed={args.seed} {policy} heldout={result['heldout_correct']}/{size}", flush=True)
    if any(arm["useful_work"] != results["fixed"]["useful_work"] for arm in results.values()):
        raise RuntimeError("Fixed and adaptive useful work did not match")
    save_json(folder / "comparison.json", {
        "seed": args.seed, "model_revision": GPT2_MODEL_REVISION, "arms": results,
        "heldout_target_tokens": target_tokens.tolist(),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True, choices=SEEDS)
    parser.add_argument("--stage", choices=("fixed", "fixed-backloaded", "adaptive", "evaluate"), required=True)
    parser.add_argument("--protect-language", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if not args.model_path.is_dir():
        parser.error("--model-path must be a local GPT-2 snapshot")
    torch.set_num_threads(args.threads)
    folder = args.output / str(args.seed)
    checkpoint = args.checkpoints / str(args.seed)
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint.mkdir(parents=True, exist_ok=True)
    if args.stage == "evaluate":
        run_evaluation(args, folder, checkpoint)
    else:
        run_training(args, folder, checkpoint)


if __name__ == "__main__":
    main()
