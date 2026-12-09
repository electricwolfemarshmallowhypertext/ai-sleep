"""Run a small offline GPT-2 consolidation and restart experiment."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ai_sleep.evaluation import recall_answers
from ai_sleep.huggingface_integration import GPT2_MODEL_REVISION, create_sleep_enabled_model
from ai_sleep.training import Observation


FACTS = (
    ("Larkhaven", "red"),
    ("Brindlewick", "blue"),
    ("Mossford", "yellow"),
    ("Dunmere", "green"),
)
TRAIN_QUESTIONS = (
    "What is the official badge color of {town}?",
    "Which color is used on the {town} town badge?",
    "What color appears on the municipal badge for {town}?",
)
DEV_QUESTION = "Which color does {town} assign to its official town badge?"
TEST_QUESTIONS = (
    "What color is {town}'s badge?",
    "Name the color of the official badge worn by residents of {town}.",
)


def training_examples(facts):
    return [
        Observation(pattern.format(town=town), color, f"synthetic-town-register/{town}",
                    approved=True)
        for town, color in facts
        for pattern in TRAIN_QUESTIONS
    ]


def test_examples(facts):
    return [
        (pattern.format(town=town), color)
        for town, color in facts
        for pattern in TEST_QUESTIONS
    ]


def load(model_path, checkpoint=None):
    return create_sleep_enabled_model(
        model_path, execution_mode="real", revision=GPT2_MODEL_REVISION,
        local_files_only=True, adapter_path=checkpoint,
    )


def score(adapter):
    with adapter.controller.inference_access():
        return {
            "first_cycle": recall_answers(adapter.model, adapter.tokenizer, test_examples(FACTS[:2])),
            "second_cycle": recall_answers(adapter.model, adapter.tokenizer, test_examples(FACTS[2:])),
        }


def summary(label, report):
    counts = " ".join(
        f"{group}={value['correct']}/{value['total']}" for group, value in report.items()
    )
    print(f"{label} {counts}", flush=True)


def train(args):
    adapter = load(args.model_path)
    root = Path(args.output).resolve()
    root.mkdir(parents=True, exist_ok=False)
    results = {"base_revision": GPT2_MODEL_REVISION, "seed": args.seed, "stages": []}
    results["baseline"] = score(adapter)
    summary("Before training", results["baseline"])
    for index, facts in enumerate((FACTS[:2], FACTS[2:]), 1):
        checkpoint = root / f"cycle-{index}"
        validation = [
            (DEV_QUESTION.format(town=town), color) for town, color in FACTS[:index * 2]
        ]
        print(f"Training cycle {index}", flush=True)
        try:
            adapter.controller.consolidate(
                training_examples(facts), validation, checkpoint_dir=checkpoint,
                steps=args.steps, seed=args.seed, duration=1800,
            )
        finally:
            maintenance = adapter.controller.model_state.maintenance_history[-1]
            operation = maintenance["operations"][-1]
            results["stages"].append({"training": operation, "cycle": index})
            (root / "train-results.json").write_text(
                json.dumps(results, indent=2) + "\n", encoding="utf-8"
            )
        learned = score(adapter)
        results["stages"][-1]["recall"] = learned
        (root / "train-results.json").write_text(
            json.dumps(results, indent=2) + "\n", encoding="utf-8"
        )
        summary(f"After cycle {index}", learned)
        print(f"Adapter saved to {checkpoint}", flush=True)


def evaluate(args):
    adapter = load(args.model_path, args.checkpoint)
    result = score(adapter)
    if args.report:
        Path(args.report).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    summary("After process restart", result)


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--threads", type=int, default=4)
    subcommands = parser.add_subparsers(dest="command", required=True)
    training = subcommands.add_parser("train")
    training.add_argument("--output", required=True)
    training.add_argument("--steps", type=int, default=100)
    training.add_argument("--seed", type=int, default=42)
    comparison = subcommands.add_parser("evaluate")
    comparison.add_argument("--checkpoint", required=True)
    comparison.add_argument("--report")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if args.command == "train":
        train(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
