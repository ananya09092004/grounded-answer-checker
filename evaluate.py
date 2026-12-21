"""Evaluate checker predictions against the small labelled evaluation set."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from checker import SUPPORTED, UNCERTAIN, UNSUPPORTED, check_answer


LABELS = (SUPPORTED, UNSUPPORTED, UNCERTAIN)


def evaluate(cases: list[dict[str, str]]) -> dict[str, object]:
    predictions: list[dict[str, str]] = []
    matrix = {actual: {predicted: 0 for predicted in LABELS} for actual in LABELS}
    for case in cases:
        result = check_answer(case["reference"], case["answer"])[0]
        actual, predicted = case["expected"], result.verdict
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


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate deterministic fallback predictions.")
    parser.add_argument("--dataset", default="evaluation/cases.json", help="Labelled JSON dataset")
    args = parser.parse_args()
    cases = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    print(json.dumps(evaluate(cases), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
