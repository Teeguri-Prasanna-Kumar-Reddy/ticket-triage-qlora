"""Compute classification metrics and a confusion-matrix figure."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from src.prompts import parse_prediction


ROOT = Path(__file__).resolve().parents[1]
INVALID_LABEL = "__INVALID__"


def load_eval_subset(
    test_path: Path, subset_size: int, seed: int
) -> pd.DataFrame:
    """Return one deterministic subset shared by every evaluation runner."""
    frame = pd.read_csv(test_path, keep_default_na=False)
    if len(frame) > subset_size:
        frame = frame.sample(n=subset_size, random_state=seed)
    return frame.reset_index(drop=True)


def evaluate_predictions(
    examples: pd.DataFrame,
    predictions: list[dict[str, Any]],
    categories: list[str],
    output_dir: Path,
    run_name: str,
    model_name: str,
) -> dict[str, Any]:
    if examples.empty:
        raise ValueError("Cannot evaluate an empty example set.")
    if len(examples) != len(predictions):
        raise ValueError(
            f"Prediction count ({len(predictions)}) must match "
            f"example count ({len(examples)})."
        )

    y_true = examples["category"].astype(str).tolist()
    parsed = [
        parse_prediction(
            str(item.get("raw_output", "")),
            categories,
            item.get("priority_labels"),
        )
        for item in predictions
    ]
    y_pred = [
        result.category if result.valid else INVALID_LABEL for result in parsed
    ]
    invalid_count = sum(not result.valid for result in parsed)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=categories,
        zero_division=0,
    )
    latency_values = [
        float(item["latency_seconds"])
        for item in predictions
        if item.get("latency_seconds") is not None
    ]
    latency_values.sort()
    p50_latency = _percentile(latency_values, 50)
    p95_latency = _percentile(latency_values, 95)
    failures = []
    for index, result in enumerate(parsed):
        if y_pred[index] != y_true[index]:
            failures.append(
                {
                    "row_id": str(examples.iloc[index].get("row_id", "")),
                    "text": str(examples.iloc[index].get("text", "")),
                    "true_category": y_true[index],
                    "predicted_category": (
                        result.category if result.valid else None
                    ),
                    "parse_error": result.error,
                    "raw_output": str(predictions[index].get("raw_output", "")),
                }
            )
        if len(failures) == 5:
            break

    labels_with_invalid = categories + [INVALID_LABEL]
    matrix = confusion_matrix(
        y_true, y_pred, labels=labels_with_invalid
    ).tolist()
    metrics: dict[str, Any] = {
        "run_name": run_name,
        "model": model_name,
        "sample_count": len(examples),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(
            f1_score(y_true, y_pred, labels=categories, average="macro", zero_division=0)
        ),
        "weighted_f1": float(
            f1_score(
                y_true,
                y_pred,
                labels=categories,
                average="weighted",
                zero_division=0,
            )
        ),
        "invalid_output_count": invalid_count,
        "invalid_output_rate": invalid_count / len(examples),
        "latency_seconds_per_example": {
            "p50": p50_latency,
            "p95": p95_latency,
            "mean": sum(latency_values) / len(latency_values) if latency_values else None,
            "measured_count": len(latency_values),
        },
        "per_class": {
            label: {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(support[index]),
            }
            for index, label in enumerate(categories)
        },
        "confusion_matrix_labels": labels_with_invalid,
        "confusion_matrix": matrix,
        "parse_errors": {
            error: sum(result.error == error for result in parsed)
            for error in sorted({result.error for result in parsed if result.error})
        },
        "failure_cases": failures,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"{run_name}.json"
    json_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    _save_confusion_matrix(metrics, output_dir / f"{run_name}.png")
    print(json.dumps(metrics, indent=2))
    return metrics


def _percentile(sorted_values: list[float], percentile: int) -> float | None:
    if not sorted_values:
        return None
    index = min(round((percentile / 100) * (len(sorted_values) - 1)), len(sorted_values) - 1)
    return sorted_values[index]


def _save_confusion_matrix(metrics: dict[str, Any], path: Path) -> None:
    labels = metrics["confusion_matrix_labels"]
    matrix = metrics["confusion_matrix"]
    figure_width = max(8, len(labels) * 1.15)
    fig, axis = plt.subplots(figsize=(figure_width, 7))
    image = axis.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=axis)
    axis.set(
        xticks=range(len(labels)),
        yticks=range(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        xlabel="Predicted",
        ylabel="True",
        title=f"Confusion Matrix: {metrics['run_name']}",
    )
    plt.setp(axis.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")
    threshold = max((max(row) for row in matrix), default=0) / 2
    for row_index, row in enumerate(matrix):
        for column_index, value in enumerate(row):
            axis.text(
                column_index,
                row_index,
                str(value),
                ha="center",
                va="center",
                color="white" if value > threshold else "black",
            )
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, default=ROOT / "data/processed/test.csv")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()

    examples = pd.read_csv(args.split, keep_default_na=False)
    categories = sorted(examples["category"].astype(str).unique().tolist())
    predictions = [
        json.loads(line)
        for line in args.predictions.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    evaluate_predictions(
        examples, predictions, categories, args.output_dir, args.run_name, args.model_name
    )


if __name__ == "__main__":
    main()

