"""Compare archived GPT-2 recall on trained questions and new wording."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random

from sleep_benchmark import (
    CoverageSampler, GPT2_MODEL_REVISION, SEEDS, TRAIN,
    create_sleep_enabled_model, dataset, recall, save_json, torch, training_data,
)


def retained_questions(report, facts):
    """Recover exact question draws from the recorded sampler and saved prefixes."""
    retained_facts, questions = Counter(), Counter()
    replay = ()
    first = 0
    for update in report["updates"]:
        last = first + update["new_facts"]
        tick = update["tick"]
        seed = report["seed"]
        new, _ = training_data(facts, range(first, last), Random(seed + 100_000 + tick))
        first = last
        rows = new + replay
        sampler = CoverageSampler(new, replay, retained_facts, seed, tick)
        kept_steps = update["selected_step"] if update["status"] == "success" else 0
        replay_slots = 2 if replay else 0
        observed = update["sampled_facts_by_step"]
        if len(observed) != update["completed_steps"]:
            raise ValueError(f"Draw log length differs at tick {tick}")
        for step, logged_facts in enumerate(observed, 1):
            indexes = sampler(4 - replay_slots, replay_slots)
            if sampler.trace[-1] != logged_facts:
                raise ValueError(f"Reconstructed draws differ at tick {tick}, step {step}")
            if step <= kept_steps:
                retained_facts.update(logged_facts)
                questions.update(rows[index].question for index in indexes)
        if kept_steps:
            replay += new
    if first != len(facts) or [retained_facts[i] for i in range(first)] != report["coverage"]["retained_draw_counts"]:
        raise ValueError("Reconstructed retained coverage differs from the archived report")
    return questions, replay


def score(rows):
    return {"correct": sum(row["correct"] for row in rows), "total": len(rows)}


def score_adapter(model_path, report_path, checkpoint_root, seed, arm):
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if (report["seed"], report["arm"], report["sampling"]) != (seed, arm, "coverage"):
        raise ValueError(f"Unexpected experiment in {report_path}")
    tick = max(update["tick"] for update in report["updates"] if update["status"] == "success")
    checkpoint = checkpoint_root / str(seed) / arm / f"tick-{tick:02}"
    adapter = create_sleep_enabled_model(
        str(model_path), execution_mode="real", local_files_only=True,
        revision=GPT2_MODEL_REVISION, adapter_path=checkpoint,
    )
    facts, _ = dataset(seed, adapter.tokenizer)
    data_hash = sha256(json.dumps([fact.__dict__ for fact in facts], sort_keys=True).encode()).hexdigest()
    if data_hash != report["data_sha256"]:
        raise ValueError(f"Dataset differs from {report_path}")
    questions, replay = retained_questions(report, facts)
    if replay != adapter.controller.replay_observations:
        raise ValueError(f"Reconstructed replay differs from {checkpoint}")
    holdout = recall(adapter.model, adapter.tokenizer, facts, range(len(facts)))
    if holdout != report["heldout_answers"]:
        raise ValueError(f"Reloaded checkpoint did not reproduce held-out predictions in {report_path}")
    train = recall(adapter.model, adapter.tokenizer, facts, range(len(facts)), forms=TRAIN)
    seen_by_fact, holdout_by_fact = defaultdict(list), defaultdict(list)
    for row in train:
        row["retained_draws"] = questions[row["question"]]
        if row["retained_draws"]:
            seen_by_fact[row["fact"]].append(row)
    for row in holdout:
        holdout_by_fact[row["fact"]].append(row)
    exact_seen = [row for items in seen_by_fact.values() for row in items]
    matched_holdout = [row for fact in seen_by_fact for row in holdout_by_fact[fact]]
    return {
        "steps_per_cycle": report.get("steps_per_cycle", 30),
        "checkpoint": str(checkpoint),
        "all_training_questions": score(train),
        "heldout_questions": score(holdout),
        "exact_training_questions_seen": score(exact_seen),
        "heldout_same_facts": score(matched_holdout),
        "training_answers": train,
        "heldout_answers": holdout,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--coverage-run", default="phase5-coverage")
    parser.add_argument("--repeat-run", default="phase5-repeats")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    results = {"seed": args.seed, "arms": {}}
    for arm in ("C", "E"):
        results["arms"][arm] = {}
        for run in (args.coverage_run, args.repeat_run):
            report = Path("benchmarks/results") / run / str(args.seed) / f"{arm}.json"
            measured = score_adapter(
                args.model_path.resolve(), report, Path("checkpoints") / run, args.seed, arm,
            )
            results["arms"][arm][run] = measured
            print(
                f"seed={args.seed} arm={arm} steps={measured['steps_per_cycle']} "
                f"train={measured['all_training_questions']} heldout={measured['heldout_questions']} "
                f"seen={measured['exact_training_questions_seen']} "
                f"same-fact heldout={measured['heldout_same_facts']}",
                flush=True,
            )
    args.output.mkdir(parents=True, exist_ok=True)
    save_json(args.output / f"{args.seed}.json", results)


if __name__ == "__main__":
    main()
