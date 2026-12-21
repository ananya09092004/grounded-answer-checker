"""Evaluate checker predictions against the small labelled evaluation set."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from checker import SUPPORTED, UNCERTAIN, UNSUPPORTED, check_answer


LABELS = (SUPPORTED, UNSUPPORTED, UNCERTAIN)


def evaluate(cases: list[dict[str, str]]) -> dict[str, object]:
    if not isinstance(cases, list):
        raise ValueError("Evaluation dataset must be a JSON list of cases")
    if not cases:
        raise ValueError("Evaluation dataset must contain at least one case")

    predictions: list[dict[str, str]] = []
    matrix = {actual: {predicted: 0 for predicted in LABELS} for actual in LABELS}
    for case in cases:
        actual = case["expected"]
        if actual not in LABELS:
            raise ValueError(f"Case {case.get('id', '<unknown>')} has an invalid expected verdict: {actual}")
        results = check_answer(case["reference"], case["answer"])
        if len(results) != 1:
            raise ValueError(
                f"Case {case.get('id', '<unknown>')} must contain exactly one checkable claim; "
                f"got {len(results)}."
            )
        result = results[0]
        predicted = result.verdict
        matrix[actual][predicted] += 1
        predictions.append({"id": case["id"], "expected": actual, "predicted": predicted})

    correct = sum(item["expected"] == item["predicted"] for item in predictions)
    metrics = {}
    for label in LABELS:
        true_positive = matrix[label][label]
        false_positive = sum(matrix[actual][label] for actual in LABELS if actual != label)
        false_negative = sum(matrix[label][predicted] for predicted in LABELS if predicted != label)
        metrics[label] = {
            "precision": true_positive / (true_positive + false_positive) if true_positive + false_positive else None,
            "recall": true_positive / (true_positive + false_negative) if true_positive + false_negative else None,
        }
    return {
        "mode": "fallback",
        "total_cases": len(predictions),
        "accuracy": correct / len(predictions) if predictions else 0.0,
        "metrics": metrics,
        "confusion_matrix": matrix,
        "false_positives": [item for item in predictions if item["predicted"] == SUPPORTED and item["expected"] != SUPPORTED],
        "incorrect": [item for item in predictions if item["expected"] != item["predicted"]],
    }


def _accuracy_threshold(value: str) -> float:
    try:
        threshold = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("min accuracy must be a number between 0 and 1") from error
    if not 0.0 <= threshold <= 1.0:
        raise argparse.ArgumentTypeError("min accuracy must be between 0 and 1")
    return threshold


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate deterministic fallback predictions.")
    parser.add_argument("--dataset", default="evaluation/cases.json", help="Labelled JSON dataset")
    parser.add_argument(
        "--min-accuracy",
        type=_accuracy_threshold,
        default=0.80,
        help="Fail with exit code 1 if fallback accuracy is lower (default: 0.80)",
    )
    args = parser.parse_args(argv)
    try:
        cases = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
        report = evaluate(cases)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        parser.error(str(error))

    print(json.dumps(report, indent=2))
    return 0 if report["accuracy"] >= args.min_accuracy else 1


if __name__ == "__main__":
    raise SystemExit(main())
