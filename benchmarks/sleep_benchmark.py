"""Compare GPT-2 maintenance schedules offline with matched model work."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from heapq import heapify, heappop, heappush
from itertools import product
import json
import math
from pathlib import Path
from random import Random
from statistics import mean, median
import sys
from time import perf_counter, process_time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch

from ai_sleep.evaluation import answer_loss, fixed_probe_losses, question_prompt, require_finite_tensors
from ai_sleep.huggingface_integration import GPT2_MODEL_REVISION, create_sleep_enabled_model
from ai_sleep.sleep_controller import SleepTrigger
from ai_sleep.training import Observation, _batch, _encode, consolidate_model


SEEDS = (42, 43, 44)
ARMS = {
    "A": "static",
    "B": "continuous",
    "C": "fixed_sleep",
    "D": "adaptive_consolidation_and_layernorm",
    "E": "adaptive_consolidation",
}
WAVES = 10
FACTS_PER_WAVE = 100
CHUNK = 50
STEPS_PER_CYCLE = 30
FIXED_TICKS = tuple(range(3, 22, 2))
ADAPTIVE_TICKS = tuple(range(2, 21, 2))
MATCH_TOLERANCE = 0.01
TRAIN = (
    "What color is assigned to the fictional station {name}?",
    "Which color appears on the sign at station {name}?",
    "Name the color shown on the sign for {name}.",
)
DEV = "Which color identifies fictional station {name}?"
HOLDOUT = ("What is the sign color at {name}?", "What color marks the station called {name}?")
PALETTE = "red blue green yellow purple black white pink orange brown gray gold silver violet cyan amber".split()
HEADS = (
    "Silent Bright Broken Golden Silver Ancient Frozen Hidden Quiet Greater Northern Southern "
    "Eastern Western Gentle Hollow Rocky Dry Heavy Long Short Swift Plain Deep Open Dark Wild "
    "Iron Stone Dust Steel Shell"
).split()
TAILS = (
    "River Bridge Harbor Field Lake Hill Rock Forest Storm Garden Cave Castle Tower Hall Park "
    "Trail Shore Port Bank Island Road Street House School Gate Square Court Creek Glen Ridge Point Cross"
).split()
REGRESSION = (
    "The museum opens in the morning and closes before dinner.",
    "A cool breeze carried the scent of rain through the open window.",
    "A bicycle has two wheels connected by a metal frame.",
    "The students compared their notes before the lesson began.",
    "The baker let the bread rest before slicing it.",
    "Some birds fly south when the days become colder.",
    "The librarian placed the returned books on a cart near the desk.",
    "The river flows past the fields before it reaches the sea.",
)


@dataclass(frozen=True)
class Fact:
    name: str
    answer: str


def dataset(seed, tokenizer):
    rng = Random(seed)
    stations = [f"{a} {b}" for a, b in product(HEADS, TAILS)]
    rng.shuffle(stations)
    facts = []
    for start in range(0, WAVES * FACTS_PER_WAVE, FACTS_PER_WAVE):
        answers = (PALETTE * math.ceil(FACTS_PER_WAVE / len(PALETTE)))[:FACTS_PER_WAVE]
        rng.shuffle(answers)
        names = stations[start:start + FACTS_PER_WAVE]
        facts.extend(Fact(name, answer) for name, answer in zip(names, answers))
    if len(facts) != 1000 or len({fact.name for fact in facts}) != len(facts):
        raise ValueError("The benchmark requires 1,000 distinct facts")
    lengths = set()
    training_questions, evaluation_questions = set(), set()
    for fact in facts:
        if len(tokenizer.encode(" " + fact.answer, add_special_tokens=False)) != 1:
            raise ValueError("Recall answers must be a single GPT-2 token")
        for form in TRAIN:
            question = form.format(name=fact.name)
            training_questions.add(question)
            lengths.add(len(_encode(tokenizer, question, fact.answer)[0]))
        evaluation_questions.update(form.format(name=fact.name) for form in (*HOLDOUT, DEV))
    if len(training_questions) != 3000 or training_questions & evaluation_questions:
        raise ValueError("Training and evaluation question sets overlap or have duplicates")
    if len(evaluation_questions) != 3000 or len(lengths) != 1:
        raise ValueError("Evaluation forms must be distinct and training lengths must match")
    return facts, lengths.pop()


class WorkMeter:
    """Count real forward calls and token positions through every arm's GPT-2."""

    def __init__(self, transformer):
        self.phase = "initial"
        self.counts = defaultdict(lambda: {"forwards": 0, "positions": 0, "input_tokens": 0})

        def record(module, args, kwargs):
            ids = kwargs.get("input_ids")
            if ids is None:
                ids = args[0]
            mode = "training" if torch.is_grad_enabled() else self.phase
            bucket = self.counts[mode]
            bucket["forwards"] += 1
            bucket["positions"] += ids.numel()
            mask = kwargs.get("attention_mask")
            bucket["input_tokens"] += ids.numel() if mask is None else mask.sum().item()

        # PEFT calls the outer GPT-2 forward directly. The inner transformer
        # still runs through this hook, including in the trainer's model copies.
        transformer.register_forward_pre_hook(record, with_kwargs=True)

    def snapshot(self):
        by_phase = dict(self.counts)
        training = by_phase.get("training", {}).get("positions", 0)
        forward_positions = sum(bucket["positions"] for bucket in by_phase.values())
        return {
            "by_phase": by_phase,
            "forward_positions": forward_positions,
            "training_positions": training,
            "forward_equivalent_positions": forward_positions + 2 * training,
        }


def recall(model, tokenizer, facts, indexes, *, forms=HOLDOUT):
    """Score an exact greedy first-token answer over the full GPT-2 vocabulary."""
    queries = [
        (index, form.format(name=facts[index].name), facts[index].answer)
        for index in indexes
        for form in forms
    ]
    examples = []
    # Equal-length buckets avoid padding effects on GPT-2's absolute positions.
    buckets = defaultdict(list)
    for index, question, answer in queries:
        prompt = tokenizer.encode(question_prompt(question), add_special_tokens=False)
        target = tokenizer.encode(" " + answer, add_special_tokens=False)[0]
        buckets[len(prompt)].append((index, question, answer, prompt, target))
    with torch.inference_mode():
        for bucket in buckets.values():
            for start in range(0, len(bucket), 32):
                group = bucket[start:start + 32]
                ids = torch.tensor([row[3] for row in group], device=model.device)
                predictions = model(
                    input_ids=ids, use_cache=False, logits_to_keep=1
                ).logits[:, -1].argmax(dim=-1).tolist()
                examples.extend(
                    {
                        "fact": index, "question": question, "expected": answer,
                        "predicted_token": token, "correct": token == target,
                    }
                    for (index, question, answer, _, target), token in zip(group, predictions)
                )
    return examples


def fraction_correct(rows):
    return sum(row["correct"] for row in rows) / len(rows) if rows else None


def regression_perplexity(model, tokenizer):
    rows = [
        tokenizer.encode(text, add_special_tokens=False) for text in REGRESSION
    ]
    batch = _batch([(ids, [-100] + ids[1:]) for ids in rows], model, tokenizer.eos_token_id)
    return math.exp(answer_loss(model, [batch]))


def training_data(facts, indexes, rng):
    observations = tuple(
        Observation(form.format(name=facts[i].name), facts[i].answer,
                    f"synthetic-stations/{i}", approved=True)
        for i in indexes
        for form in TRAIN
    )
    calibration = tuple(
        (DEV.format(name=facts[i].name), facts[i].answer)
        for i in rng.sample(indexes, 16)
    )
    return observations, calibration


class CoverageSampler:
    """Use each pool's slots on the least-practiced facts, rotating question forms."""

    def __init__(self, new, replay, retained, seed, tick):
        self.rng = Random(seed + 1000 * tick)
        self.trace = []
        self.forms = defaultdict(list)
        for index, row in enumerate(new + replay):
            fact = int(row.source.rsplit("/", 1)[-1])
            self.forms[fact].append(index)
        self.offsets = {
            fact: Random(seed + fact).randrange(len(indexes))
            for fact, indexes in self.forms.items()
        }
        self.pools = ([], [])
        for fact, indexes in self.forms.items():
            pool = self.pools[indexes[0] >= len(new)]
            pool.append((retained[fact], self.rng.random(), fact))
        for pool in self.pools:
            heapify(pool)

    def __call__(self, new_count, old_count):
        batch = []
        for pool, slots in zip(self.pools, (new_count, old_count)):
            for _ in range(slots):
                count, _, fact = heappop(pool)
                indexes = self.forms[fact]
                index = indexes[(self.offsets[fact] + count) % len(indexes)]
                batch.append((index, fact))
                heappush(pool, (count + 1, self.rng.random(), fact))
        self.rng.shuffle(batch)
        self.trace.append([fact for _, fact in batch])
        return [index for index, _ in batch]


def attempt_update(adapter, arm, clock, rows, validation, checkpoint, seed, steps, sampler, norm_batches):
    controller = adapter.controller
    history = controller.model_state.maintenance_history
    if arm in ("D", "E"):
        controller.measured_sleep.stage_consolidation(
            rows, validation, checkpoint_dir=checkpoint, steps=steps, seed=seed,
            batch_sampler=sampler, layer_norm_batches=norm_batches,
        )
        trigger = adapter.poll_sleep_triggers(force_probe=True)
        if trigger is None:
            return None
        if trigger != SleepTrigger.KNOWLEDGE_ACCUMULATION:
            raise RuntimeError(f"Unexpected adaptive trigger at tick {clock}: {trigger}")
        operation = next(
            item for item in history[-1]["operations"] if item["name"] == "semantic_consolidation"
        )
    elif arm == "C":
        try:
            controller.consolidate(
                rows, validation, checkpoint_dir=checkpoint, steps=steps, seed=seed,
                trigger=SleepTrigger.SCHEDULED, measurements={"scheduled": {"tick": clock}},
                batch_sampler=sampler, layer_norm_batches=norm_batches,
            )
        except ValueError as error:
            if "within the fixed probe limit" not in str(error):
                raise
        operation = next(
            item for item in history[-1]["operations"] if item["name"] == "semantic_consolidation"
        )
    else:
        operation = {"status": "failed"}
        try:
            candidate, revision = consolidate_model(
                adapter.model, adapter.tokenizer, rows, controller.replay_observations,
                validation, checkpoint, controller.base_model_revision,
                steps=steps, seed=seed, deadline=perf_counter() + 1800, report=operation,
                batch_sampler=sampler,
            )
        except ValueError as error:
            if "within the fixed probe limit" not in str(error):
                raise
            operation["reason"] = str(error)
        else:
            controller.model = candidate
            controller.adapter_checkpoint = checkpoint
            controller.replay_observations += rows
            controller.model_state.model_revision = revision
            controller.model_state.invalidate_session_caches()
            operation["status"] = "success"
    if operation.get("completed_steps") != steps:
        raise RuntimeError(f"Update did not spend its full budget at tick {clock}: {operation.get('reason')}")
    fields = (
        "status", "reason", "completed_steps", "selected_step", "new_examples", "replay_examples",
        "training_tokens", "answer_tokens", "validation_loss_before", "validation_loss_after", "layer_norm",
    )
    return {field: operation[field] for field in fields if field in operation}


def percentile(values, quantile):
    ordered = sorted(values)
    return ordered[math.ceil(len(ordered) * quantile) - 1]


def save_json(path, content):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def run_arm(args, seed, arm, report_path, checkpoint_root):
    adapter = create_sleep_enabled_model(
        str(args.model_path), execution_mode="real", local_files_only=True,
        revision=GPT2_MODEL_REVISION,
    )
    controller = adapter.controller
    tokenizer = adapter.tokenizer
    facts, example_length = dataset(seed, tokenizer)
    meter = WorkMeter(adapter.model.transformer)
    norm_batches = None
    if args.phase7 and arm in ("C", "D"):
        from maintenance_audit import CALIBRATION, batches

        norm_batches = batches(CALIBRATION, adapter.model, tokenizer, 4)
    if arm in ("D", "E"):
        # One hundred factual records carry three approved formulations each.
        controller.set_trigger_threshold(SleepTrigger.KNOWLEDGE_ACCUMULATION, 300)
        controller.measured_sleep.configure(probe_interval=86400)
        adapter.enable_sleep_cycles()

    rng = Random(seed + 10_000)
    monitoring = [
        index
        for start in range(0, len(facts), FACTS_PER_WAVE)
        for index in sorted(rng.sample(list(range(start, start + FACTS_PER_WAVE)), 5))
    ]
    cpu_start = process_time()
    wall_start = perf_counter()
    inference_times, updates, snapshots = [], [], []
    backlog, previously_attempted = [], set()
    attempted_facts, retained_facts = Counter(), Counter()
    previous_rows = []
    steps = args.steps_per_cycle // 2 if arm == "B" else args.steps_per_cycle
    for tick in range(1, 22):
        if tick <= 20:
            backlog.extend(range((tick - 1) * CHUNK, tick * CHUNK))
        meter.phase = "workload_inference"
        serving_started = perf_counter()
        adapter.infer("The books were delivered to the library on Tuesday.")
        inference_times.append(perf_counter() - serving_started)

        is_due = (
            (arm == "B" and tick <= 20)
            or (arm == "C" and tick in FIXED_TICKS)
            or (arm in ("D", "E") and bool(backlog))
        )
        meter.phase = "maintenance_evaluation"
        if arm not in ("D", "E") and (arm != "A" or not args.phase7):
            require_finite_tensors(dict(adapter.model.named_parameters()))
            fixed_probe_losses(adapter.model, tokenizer)

        update = None
        if is_due:
            rows, validation = training_data(facts, backlog, Random(seed + 100_000 + tick))
            checkpoint = checkpoint_root / arm / f"tick-{tick:02}"
            started = perf_counter()
            sampler = None
            if args.sampling == "coverage":
                sampler = CoverageSampler(
                    rows, controller.replay_observations, retained_facts, seed, tick
                )
            update = attempt_update(
                adapter, arm, tick, rows, validation, checkpoint, seed, steps, sampler, norm_batches,
            )
            if update is not None:
                if sampler is not None:
                    update["sampled_facts_by_step"] = sampler.trace
                    attempted_facts.update(fact for batch in sampler.trace for fact in batch)
                    kept_steps = update["selected_step"] if update["status"] == "success" else 0
                    retained_facts.update(fact for batch in sampler.trace[:kept_steps] for fact in batch)
                update.update(tick=tick, new_facts=len(backlog), elapsed_seconds=perf_counter() - started)
                if arm != "B":
                    event = controller.model_state.maintenance_history[-1]
                    update["sleep_seconds"] = event["elapsed_seconds"]
                    update["trigger"] = event["trigger"]
                    update["trigger_measurements"] = event["trigger_measurements"]
                updates.append(update)
        elif arm in ("D", "E"):
            if adapter.poll_sleep_triggers(force_probe=True) is not None:
                raise RuntimeError(f"Unexpected adaptive event at tick {tick}")

        meter.phase = "report_evaluation"
        arrived = min(tick * CHUNK, len(facts))
        current_rows = recall(adapter.model, tokenizer, facts, [i for i in monitoring if i < arrived])
        snapshots.append({
            "tick": tick, "arrived_facts": arrived,
            "correct": sum(row["correct"] for row in current_rows), "questions": len(current_rows),
            "recall": fraction_correct(current_rows),
        })
        if update:
            pre = fraction_correct([row for row in previous_rows if row["fact"] in previously_attempted])
            post = fraction_correct([row for row in current_rows if row["fact"] in previously_attempted])
            update["old_recall_change_pp"] = None if pre is None else 100 * (post - pre)
            previously_attempted.update(backlog)
            backlog.clear()
            print(
                f"seed={seed} arm={arm} tick={tick} {update['status']} "
                f"steps={update['completed_steps']} held-out sample={snapshots[-1]['correct']}/{len(current_rows)}",
                flush=True,
            )
        previous_rows = current_rows

    all_rows = recall(adapter.model, tokenizer, facts, range(len(facts)))
    perplexity = regression_perplexity(adapter.model, tokenizer)
    work = meter.snapshot()
    budget_steps = 0 if arm == "A" else len(FIXED_TICKS) * args.steps_per_cycle
    expected_positions = budget_steps * 4 * example_length
    if arm in ("D", "E") and tuple(update["tick"] for update in updates) != ADAPTIVE_TICKS:
        raise RuntimeError("Measured knowledge events did not match the predeclared workload")
    reported_positions = sum(update["training_tokens"] for update in updates)
    norm_updates = [step for update in updates for step in update.get("layer_norm", {}).get("updates", ())]
    norm_positions = sum(step["forward_positions"] for step in norm_updates)
    if not (work["training_positions"] - norm_positions == reported_positions == expected_positions):
        raise RuntimeError(
            f"Training did not match budget {expected_positions}: "
            f"meter={work['training_positions']}, optimizer log={reported_positions}"
        )
    if arm != "A" and (len(previously_attempted) != len(facts) or backlog):
        raise RuntimeError("The schedule did not expose all facts to its update windows")
    if args.phase7:
        work["layer_norm_training_positions"] = norm_positions
        work["layer_norm_training_scored_tokens"] = sum(step["scored_tokens"] for step in norm_updates)
        work["lora_training_positions"] = reported_positions
    result = {
        "seed": seed, "arm": arm, "policy": ARMS[arm], "phase7": args.phase7, "model_revision": GPT2_MODEL_REVISION,
        "sampling": args.sampling, "steps_per_cycle": args.steps_per_cycle,
        "torch": torch.__version__, "device": str(adapter.model.device), "gpu_memory_bytes": None,
        "data_sha256": sha256(json.dumps([fact.__dict__ for fact in facts], sort_keys=True).encode()).hexdigest(),
        "facts_delivered": len(facts), "training_formulations_delivered": len(facts) * len(TRAIN),
        "example_length": example_length, "training_budget_tokens": expected_positions,
        "training_tokens": reported_positions, "work": work,
        "train_and_candidate_eval_seconds": sum(update["elapsed_seconds"] for update in updates),
        "sleep_seconds": sum(update.get("sleep_seconds", 0) for update in updates),
        "process_cpu_seconds": process_time() - cpu_start, "wall_seconds": perf_counter() - wall_start,
        "inference_latency_p50_s": median(inference_times),
        "inference_latency_p95_s": percentile(inference_times, 0.95),
        "regression_perplexity": perplexity,
        "recall_correct": sum(row["correct"] for row in all_rows), "recall_total": len(all_rows),
        "recall": fraction_correct(all_rows),
        "updates": updates, "snapshots": snapshots, "heldout_answers": all_rows,
    }
    if args.sampling == "coverage":
        result["coverage"] = {
            "attempted_facts": len(attempted_facts),
            "retained_facts": len(retained_facts),
            "retained_draw_counts": [retained_facts[index] for index in range(len(facts))],
        }
    save_json(report_path, result)
    print(
        f"seed={seed} arm={arm} final={result['recall_correct']}/{result['recall_total']} "
        f"training_tokens={reported_positions} proxy={work['forward_equivalent_positions']}",
        flush=True,
    )


def measured_work(work):
    """Recover measured workload cost from archived runs with post-score forwards."""
    phases = dict(work["by_phase"])
    post_score = phases.pop("budget_balance", None)
    if post_score is None:
        return work

    forward_positions = sum(phase["positions"] for phase in phases.values())
    equivalent = forward_positions + 2 * work["training_positions"]
    discarded = post_score["positions"]
    if (
        work["forward_positions"] != forward_positions + discarded
        or work["forward_equivalent_positions"] != equivalent + discarded
        or work["useful_forward_equivalent_positions"] != equivalent
        or work["budget_balance_positions"] != discarded
    ):
        raise ValueError("Inconsistent post-score work in the run archive")

    normalized = dict(work)
    del normalized["useful_forward_equivalent_positions"], normalized["budget_balance_positions"]
    normalized.update(
        by_phase=phases,
        forward_positions=forward_positions,
        forward_equivalent_positions=equivalent,
        excluded_post_score_forward_positions=discarded,
    )
    return normalized


def summarize(output, sleep_only=False, phase7=False):
    arm_keys = tuple(arm for arm in ARMS if (phase7 or arm != "D") and (not sleep_only or arm != "B"))
    adaptive_key = "D" if phase7 else "E"
    results = {"protocol": {
        "facts": 1000, "waves": WAVES, "holdout_questions": 2000,
        "fixed_ticks": FIXED_TICKS, "adaptive_ticks": ADAPTIVE_TICKS,
        "adaptive_backlog_formulations": 300,
        "match_tolerance": MATCH_TOLERANCE,
        "compute_proxy": "padded forward positions plus twice the training positions",
        "scoring": "exact greedy first token over full vocabulary on two held-out forms per fact",
    }, "seeds": []}
    sampling_modes = set()
    cycle_steps = set()
    for seed in SEEDS:
        arms = {
            arm: json.loads((output / str(seed) / f"{arm}.json").read_text())
            for arm in arm_keys
        }
        if len({record["data_sha256"] for record in arms.values()}) != 1:
            raise RuntimeError(f"Arms for seed {seed} did not receive the same data")
        sampling_modes.update(record.get("sampling", "random") for record in arms.values())
        cycle_steps.update(record.get("steps_per_cycle", STEPS_PER_CYCLE) for record in arms.values())
        fixed, adaptive = arms["C"], arms[adaptive_key]
        if phase7:
            for arm in arms.values():
                arm["work"] = measured_work(arm["work"])
            if len({arms[arm]["training_tokens"] for arm in ("B", "C", "D", "E")}) != 1:
                raise RuntimeError(f"Seed {seed} did not match factual training budgets")
        if fixed["training_tokens"] != adaptive["training_tokens"]:
            raise RuntimeError(f"Training budgets differ on seed {seed}")
        fixed_cost = fixed["work"]["forward_equivalent_positions"]
        adaptive_cost = adaptive["work"]["forward_equivalent_positions"]
        ratio = adaptive_cost / fixed_cost
        gain = 100 * (adaptive["recall"] - fixed["recall"])
        matches = abs(ratio - 1) <= MATCH_TOLERANCE
        qualifies = (matches and gain >= 5) or (ratio <= 0.90 and gain >= 0)
        per_arm = {}
        for key, arm in arms.items():
            per_arm[key] = {
                k: arm[k] for k in (
                    "policy", "recall_correct", "recall_total", "recall", "training_tokens",
                    "regression_perplexity", "sleep_seconds", "process_cpu_seconds",
                    "inference_latency_p50_s", "inference_latency_p95_s", "work",
                )
            }
            mode_count = Counter(
                row["predicted_token"] for row in arm["heldout_answers"]
            ).most_common(1)[0][1]
            if "coverage" in arm:
                draw_counts = arm["coverage"]["retained_draw_counts"]
                per_arm[key]["coverage"] = {
                    "attempted_facts": arm["coverage"]["attempted_facts"],
                    "retained_facts": arm["coverage"]["retained_facts"],
                    "retained_draws": sum(draw_counts),
                    "facts_repeated": sum(count >= 2 for count in draw_counts),
                }
            per_arm[key]["modal_prediction_share"] = mode_count / arm["recall_total"]
            if phase7:
                norm_results = Counter(u["layer_norm"]["status"] for u in arm["updates"]
                                       if "layer_norm" in u)
                per_arm[key]["layer_norm_updates"] = dict(norm_results)
            per_arm[key]["rejected_updates"] = sum(
                row["status"] == "failed" for row in arm["updates"]
            )
            per_arm[key]["worst_old_recall_change_pp"] = min(
                (row["old_recall_change_pp"] for row in arm["updates"]
                 if row["old_recall_change_pp"] is not None),
                default=None,
            )
            per_arm[key]["perplexity_change_percent"] = 100 * (
                arm["regression_perplexity"] / arms["A"]["regression_perplexity"] - 1
            )
        results["seeds"].append({
            "seed": seed, "arms": per_arm, "adaptive_minus_fixed_recall_pp": gain,
            "constant_answer_recall": max(Counter(
                row["expected"] for row in arms["A"]["heldout_answers"]
            ).values()) / arms["A"]["recall_total"],
            "adaptive_over_fixed_compute": ratio, "compute_matched": matches,
            "meets_adaptive_target": qualifies,
        })
        if phase7:
            seed_report = results["seeds"][-1]
            seed_report["layer_norm_effect_recall_pp"] = 100 * (adaptive["recall"] - arms["E"]["recall"])
            learned = [per_arm[arm] for arm in ("B", "C", "D", "E")]
            baseline = per_arm["A"]["recall"]
            seed_report["quality_targets"] = {
                "new_recall": all(arm["recall"] - baseline >= 0.10 for arm in learned),
                "earlier_recall": all(
                    arm["worst_old_recall_change_pp"] is not None
                    and arm["worst_old_recall_change_pp"] >= -5 for arm in learned
                ),
                "general_language_perplexity": all(
                    arm["perplexity_change_percent"] <= 5 for arm in learned
                ),
            }
        print(
            f"seed={seed} {'/'.join(arm_keys)}="
            + "/".join(str(arms[arm]["recall_correct"]) for arm in arm_keys)
            + f" of 2000, {adaptive_key}-C={gain:+.2f} pp, {adaptive_key}/C proxy={ratio:.6f}",
            flush=True,
        )
    if len(sampling_modes) != 1:
        raise RuntimeError("Cannot summarize reports from different sampling modes")
    if len(cycle_steps) != 1:
        raise RuntimeError("Cannot summarize reports from different training budgets")
    results["protocol"]["sampling"] = sampling_modes.pop()
    results["protocol"]["steps_per_training_arm"] = cycle_steps.pop() * len(FIXED_TICKS)
    results["mean_adaptive_minus_fixed_pp"] = mean(
        row["adaptive_minus_fixed_recall_pp"] for row in results["seeds"]
    )
    results["passes_expansion_gate"] = all(
        row["meets_adaptive_target"] and all(row.get("quality_targets", {}).values())
        for row in results["seeds"]
    )
    if phase7:
        results["protocol"]["archive_work_accounting"] = (
            "Post-score forwards are excluded from model work. Archived process time still includes them."
        )
        results["protocol"]["recalibration_arms"] = ["C", "D"]
        results["protocol"]["pruning"] = False
        results["mean_layer_norm_effect_recall_pp"] = mean(
            row["layer_norm_effect_recall_pp"] for row in results["seeds"]
        )
    save_json(output / "summary.json", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--sleep-only", action="store_true", help="Run or summarize only static, fixed, and adaptive arms")
    parser.add_argument("--phase7", action="store_true", help="Run the five-arm LayerNorm comparison")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--model-path", type=Path, required=True)
    run.add_argument("--checkpoints", type=Path, required=True)
    run.add_argument("--seed", type=int, required=True, choices=SEEDS)
    run.add_argument("--threads", type=int, default=4)
    run.add_argument("--sampling", choices=("random", "coverage"), default="random")
    run.add_argument("--steps-per-cycle", type=int, default=STEPS_PER_CYCLE)
    sub.add_parser("summarize")
    args = parser.parse_args()
    if args.phase7 and args.sleep_only:
        parser.error("--phase7 runs all five arms")
    if args.command == "summarize":
        summarize(args.output, args.sleep_only, args.phase7)
        return
    if not 1 <= args.steps_per_cycle <= 100:
        parser.error("--steps-per-cycle must be from 1 to 100")
    if not args.sleep_only and args.steps_per_cycle % 2:
        parser.error("--steps-per-cycle must be even when the continuous arm is included")
    if args.phase7 and (args.steps_per_cycle != STEPS_PER_CYCLE or args.sampling != "coverage"):
        parser.error("--phase7 uses 30 steps per cycle and --sampling coverage")
    if not args.model_path.is_dir():
        parser.error("--model-path must be a local GPT-2 snapshot directory")
    args.model_path = args.model_path.resolve()
    torch.set_num_threads(args.threads)
    reports = args.output / str(args.seed)
    reports.mkdir(parents=True, exist_ok=True)
    checkpoint_root = args.checkpoints.resolve() / str(args.seed)
    # Reverse the relative order of fixed/adaptive on the middle seed.
    order = ("A", "B", "E", "C") if args.seed == 43 else ("A", "B", "C", "E")
    if args.phase7:
        order = ("A", "B", "E", "D", "C") if args.seed == 43 else ("A", "B", "C", "D", "E")
    for arm in order:
        if arm == "B" and args.sleep_only:
            continue
        report_path = reports / f"{arm}.json"
        if not report_path.is_file():
            if (checkpoint_root / arm).exists():
                raise FileExistsError(f"Incomplete prior arm at {checkpoint_root / arm}; use a new checkpoint root")
            run_arm(args, args.seed, arm, report_path, checkpoint_root)
        else:
            existing = json.loads(report_path.read_text(encoding="utf-8"))
            if existing.get("phase7", False) != args.phase7:
                raise ValueError(f"Existing report at {report_path} uses a different protocol")
            if existing.get("sampling", "random") != args.sampling:
                raise ValueError(f"Existing report at {report_path} uses a different sampler")
            if existing.get("steps_per_cycle", STEPS_PER_CYCLE) != args.steps_per_cycle:
                raise ValueError(f"Existing report at {report_path} uses a different training budget")


if __name__ == "__main__":
    main()
