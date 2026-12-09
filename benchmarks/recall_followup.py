"""Diagnose Phase 5 station-specific recall with matched LoRA practice."""

import argparse
from collections import Counter
import json
from pathlib import Path
from random import Random
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import torch

from benchmarks.sleep_benchmark import (
    DEV, HOLDOUT, PALETTE, SEEDS, TRAIN, WorkMeter, dataset, recall,
    regression_perplexity, save_json,
)
from ai_sleep.evaluation import answer_loss
from ai_sleep.huggingface_integration import GPT2_MODEL_REVISION, create_sleep_enabled_model
from ai_sleep.training import (
    Observation, _base_hash, _batch, _encode, _new_lora, _save_adapter, make_optimizer,
)


PRACTICES = 40
BATCH_SIZE = 4
ARMS = ("spread", "repeat")


def load_base(model_path):
    return create_sleep_enabled_model(
        str(model_path.resolve()), execution_mode="real", local_files_only=True,
        revision=GPT2_MODEL_REVISION,
    )


def score(rows):
    return {"correct": sum(row["correct"] for row in rows), "total": len(rows)}


def collapse(rows, tokenizer):
    token, count = Counter(row["predicted_token"] for row in rows).most_common(1)[0]
    return {"top_prediction": tokenizer.decode([token]).strip(),
            "top_prediction_count": count, "total": len(rows)}


def exposure(arm_report, checkpoint_root):
    """Reconstruct the original draws and retain only published update prefixes."""
    if arm_report.get("sampling", "random") != "random":
        raise ValueError("Exposure reconstruction requires the original random sampler")
    retained = Counter()
    all_draws = Counter()
    replay = []
    first_new = 0
    last_accepted = None
    for update in arm_report["updates"]:
        last_new = first_new + update["new_facts"]
        fresh = [i for i in range(first_new, last_new) for _ in TRAIN]
        first_new = last_new
        rng = Random(arm_report["seed"])
        replay_per_batch = 2 if replay else 0
        if update["replay_examples"] != replay_per_batch * update["completed_steps"]:
            raise ValueError("Reconstruction does not match the logged replay budget")
        if update["new_examples"] != (BATCH_SIZE - replay_per_batch) * update["completed_steps"]:
            raise ValueError("Reconstruction does not match the logged new-example budget")
        for step in range(1, update["completed_steps"] + 1):
            rows = (
                rng.choices(fresh, k=BATCH_SIZE - replay_per_batch)
                + rng.choices(replay, k=replay_per_batch)
            )
            rng.shuffle(rows)
            all_draws.update(rows)
            if update["status"] == "success" and step <= update["selected_step"]:
                retained.update(rows)
        if update["status"] == "success":
            replay.extend(fresh)
            last_accepted = update["tick"]
    if first_new != arm_report["facts_delivered"]:
        raise ValueError("Reconstruction does not cover every delivered fact")
    if last_accepted is not None:
        path = checkpoint_root / str(arm_report["seed"]) / arm_report["arm"]
        manifest = json.loads((path / f"tick-{last_accepted:02}" / "consolidation.json").read_text())
        sources = [row["source"] for row in manifest["observations"]]
        if sources != [f"synthetic-stations/{index}" for index in replay]:
            raise ValueError("Reconstructed replay ordering differs from the saved adapter")
    return retained, all_draws


def archived_diagnosis(model_path, prior_results, prior_checkpoints):
    tokenizer = load_base(model_path).tokenizer
    results = []
    for seed in SEEDS:
        for arm in ("C", "E"):
            report = json.loads((prior_results / str(seed) / f"{arm}.json").read_text())
            counts, attempted = exposure(report, prior_checkpoints)
            holdout = report["heldout_answers"]
            groups = {}
            for label, eligible in (
                ("zero", lambda n: n == 0),
                ("one", lambda n: n == 1),
                ("two_or_more", lambda n: n >= 2),
            ):
                group = [row for row in holdout if eligible(counts[row["fact"]])]
                groups[label] = {"facts": len({row["fact"] for row in group}), **score(group)}
            results.append({
                "seed": seed, "arm": arm,
                "facts_with_any_retained_draw": len(counts),
                "facts_in_any_attempt": len(attempted),
                "retained_draws": sum(counts.values()),
                "attempted_draws": sum(attempted.values()),
                "by_retained_exposure": groups,
                "predictions": collapse(holdout, tokenizer),
            })
    return results


def design(facts, seed):
    indexes = {}
    targets = {}
    untouched = []
    rng = Random(seed + 7021)
    for color in PALETTE:
        matching = [i for i, fact in enumerate(facts) if fact.answer == color]
        rng.shuffle(matching)
        targets[color] = matching[0]
        indexes[color] = matching[1:PRACTICES]
        untouched.append(matching[PRACTICES])
    plan = {arm: [] for arm in ARMS}
    for repetition in range(PRACTICES):
        colors = list(PALETTE)
        rng.shuffle(colors)
        for color in colors:
            target = targets[color]
            # Match the last presentation of every target across both arms.
            alternate = indexes[color][repetition] if repetition < PRACTICES - 1 else target
            form = (repetition + PALETTE.index(color)) % len(TRAIN)
            plan["spread"].append((alternate, form))
            plan["repeat"].append((target, form))
    return plan, list(targets.values()), untouched, [i for group in indexes.values() for i in group]


def counterfactual(rows, facts, targets):
    predictions = {
        (row["fact"], form): row["predicted_token"]
        for row in rows
        for form, template in enumerate(HOLDOUT)
        if row["question"] == template.format(name=facts[row["fact"]].name)
    }
    rotated = targets[1:] + targets[:1]
    return {
        "changed_token": sum(
            predictions[i, form] != predictions[j, form]
            for i, j in zip(targets, rotated)
            for form in range(len(HOLDOUT))
        ),
        "comparison_count": len(targets) * len(HOLDOUT),
    }


def fit(model_path, seed, arm, checkpoint, plan, facts, targets, untouched, other_spread):
    adapter = load_base(model_path)
    tokenizer = adapter.tokenizer
    base = adapter.model
    initial_hash = _base_hash(base)
    meter = WorkMeter(base.transformer)
    meter.phase = "baseline_evaluation"
    initial = recall(base, tokenizer, facts, targets)
    before_ppl = regression_perplexity(base, tokenizer)
    model = _new_lora(base, seed).eval()
    trainable = [param for param in model.parameters() if param.requires_grad]
    optimizer, _ = make_optimizer(trainable)
    encoded = [
        _encode(tokenizer, TRAIN[form].format(name=facts[index].name), facts[index].answer)
        for index, form in plan
    ]
    if {len(row[0]) for row in encoded} != {18} or len(encoded) % BATCH_SIZE:
        raise ValueError("Follow-up training batches must have the matched GPT-2 token shape")
    losses = []
    for start in range(0, len(encoded), BATCH_SIZE):
        batch = _batch(encoded[start:start + BATCH_SIZE], model, tokenizer.eos_token_id)
        optimizer.zero_grad(set_to_none=True)
        loss = model(**batch, use_cache=False).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0, error_if_nonfinite=True)
        optimizer.step()
        losses.append(loss.item())

    if _base_hash(model) != initial_hash:
        raise AssertionError("Frozen GPT-2 base weights changed")
    meter.phase = "report_evaluation"
    heldout = recall(model, tokenizer, facts, targets)
    novel = recall(model, tokenizer, facts, untouched)
    other = recall(model, tokenizer, facts, other_spread)
    after_ppl = regression_perplexity(model, tokenizer)
    work = meter.snapshot()
    assert work["training_positions"] == len(encoded) * 18
    rows = [
        Observation(TRAIN[form].format(name=facts[i].name), facts[i].answer,
                    f"synthetic-stations/{i}", approved=True)
        for i, form in dict.fromkeys(plan)
    ]
    _save_adapter(
        model, checkpoint, GPT2_MODEL_REVISION, initial_hash, rows, perf_counter() + 300
    )
    return {
        "seed": seed, "arm": arm,
        "training_examples": len(encoded), "optimizer_steps": len(losses),
        "training_tokens": len(encoded) * 18,
        "target_practice_counts": {i: sum(row[0] == i for row in plan) for i in targets},
        "train_label_sequence": [facts[i].answer for i, _ in plan],
        "train_form_sequence": [form for _, form in plan],
        "target_facts": targets,
        "base_sha256": initial_hash,
        "initial_targets": score(initial),
        "targets": score(heldout),
        "untouched": score(novel),
        "other_spread_stations": score(other),
        "name_swaps": counterfactual(heldout, facts, targets),
        "predictions": collapse(heldout, tokenizer),
        "base_perplexity": before_ppl, "final_perplexity": after_ppl,
        "first_20_training_loss": sum(losses[:20]) / 20,
        "last_20_training_loss": sum(losses[-20:]) / 20,
        "work": work,
        "heldout_answers": heldout,
    }


def run(model_path, output, checkpoints, seed):
    tokenizer = load_base(model_path).tokenizer
    facts, _ = dataset(seed, tokenizer)
    plan, targets, untouched, other_spread = design(facts, seed)
    folder = output / str(seed)
    folder.mkdir(parents=True, exist_ok=True)
    for arm in ARMS if seed != 43 else tuple(reversed(ARMS)):
        destination = folder / f"{arm}.json"
        if destination.exists():
            continue
        result = fit(
            model_path, seed, arm, checkpoints / str(seed) / arm,
            plan[arm], facts, targets, untouched, other_spread,
        )
        save_json(destination, result)
        print(
            f"seed={seed} {arm} targets={result['targets']} "
            f"name_swaps={result['name_swaps']} train_tokens={result['training_tokens']}",
            flush=True,
        )


def summarize(output, model_path, phase5, phase5_checkpoints):
    archived = archived_diagnosis(model_path, phase5, phase5_checkpoints)
    arms = []
    for seed in SEEDS:
        rows = {
            arm: json.loads((output / str(seed) / f"{arm}.json").read_text())
            for arm in ARMS
        }
        left, right = (rows[arm] for arm in ARMS)
        for field in ("train_label_sequence", "train_form_sequence", "training_tokens",
                      "base_sha256", "target_facts", "initial_targets", "work"):
            if left[field] != right[field]:
                raise AssertionError(f"Arms did not match {field} for seed {seed}")
        if set(left["target_practice_counts"].values()) != {1}:
            raise AssertionError("Spread arm must expose each target once")
        if set(right["target_practice_counts"].values()) != {PRACTICES}:
            raise AssertionError("Repeat arm exposure count changed")
        deltas = {"seed": seed}
        for name, result in rows.items():
            deltas[name] = {
                field: result[field]
                for field in ("targets", "untouched", "other_spread_stations", "name_swaps",
                              "predictions", "base_perplexity", "final_perplexity", "training_tokens",
                              "first_20_training_loss", "last_20_training_loss", "work")
            }
        arms.append(deltas)
    report = {"phase5_exposure": archived, "controlled_followup": arms}
    save_json(output / "summary.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    trial = commands.add_parser("run")
    trial.add_argument("--seed", required=True, type=int, choices=SEEDS)
    trial.add_argument("--checkpoints", required=True, type=Path)
    report = commands.add_parser("summarize")
    report.add_argument("--phase5", required=True, type=Path)
    report.add_argument("--phase5-checkpoints", required=True, type=Path)
    args = parser.parse_args()
    if not args.model_path.is_dir():
        parser.error("--model-path must be a local GPT-2 snapshot directory")
    torch.set_num_threads(4)
    if args.command == "run":
        run(args.model_path, args.output, args.checkpoints.resolve(), args.seed)
    else:
        summarize(args.output, args.model_path, args.phase5, args.phase5_checkpoints)


if __name__ == "__main__":
    main()
