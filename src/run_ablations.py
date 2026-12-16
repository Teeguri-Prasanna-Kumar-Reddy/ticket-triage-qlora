"""Run LoRA-rank and training-size ablations on a CUDA host."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from typing import Any

import pandas as pd

from src.evaluate import ROOT
from src.train_qlora import _has_cuda_device


def build_plan(train_size: int) -> list[dict[str, Any]]:
    """Build unique runs; requested sizes above the available set are capped."""
    full_size = min(2000, train_size)
    return [
        {"run_name": "rank_4", "axis": "rank", "value": 4, "rank": 4, "size": full_size},
        {"run_name": "rank_16", "axis": "rank", "value": 16, "rank": 16, "size": full_size},
        {"run_name": "rank_64", "axis": "rank", "value": 64, "rank": 64, "size": full_size},
        {
            "run_name": "train_size_500",
            "axis": "training_size",
            "value": 500,
            "rank": 16,
            "size": min(500, train_size),
        },
        {
            "run_name": "train_size_2000",
            "axis": "training_size",
            "value": 2000,
            "rank": 16,
            "size": full_size,
        },
        {
            "run_name": "train_size_full",
            "axis": "training_size",
            "value": "full",
            "rank": 16,
            "size": train_size,
            "alias_of": "rank_16",
        },
    ]


def _write_results(rows: list[dict[str, Any]], status: str, reason: str | None) -> None:
    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "status": status,
        "reason": reason,
        "seed": 42,
        "same_test_subset": True,
        "runs": rows,
        "training_size_note": (
            "The 2,000-requested-example condition is capped by the available "
            "training split; the full-subset row aliases that same actual-size run."
        ),
    }
    (results_dir / "ablations.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    with (results_dir / "ablations.csv").open("w", newline="", encoding="utf-8") as file:
        fieldnames = [
            "axis",
            "value",
            "run_name",
            "actual_train_examples",
            "lora_rank",
            "status",
            "macro_f1",
        ]
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "axis": row["axis"],
                    "value": row["value"],
                    "run_name": row["run_name"],
                    "actual_train_examples": row["size"],
                    "lora_rank": row["rank"],
                    "status": row["status"],
                    "macro_f1": row["macro_f1"],
                }
            )
    print(json.dumps(payload, indent=2))


def run() -> None:
    train_path = ROOT / "data/processed/train.csv"
    if not train_path.exists():
        raise FileNotFoundError("Run src.data_prep before the ablation workflow.")
    train_size = len(pd.read_csv(train_path))
    plan = build_plan(train_size)

    if not _has_cuda_device():
        for row in plan:
            row["status"] = "blocked"
            row["macro_f1"] = None
        _write_results(
            plan,
            "blocked",
            "No NVIDIA GPU was detected; QLoRA ablations were not run.",
        )
        return

    completed: dict[tuple[int, int], dict[str, Any]] = {}
    for row in plan:
        if row.get("alias_of"):
            continue
        command = [
            sys.executable,
            "-m",
            "src.train_qlora",
            "--lora-rank",
            str(row["rank"]),
            "--max-train-examples",
            str(row["size"]),
            "--output-dir",
            str(ROOT / "models" / row["run_name"]),
            "--adapter-dir",
            str(ROOT / "models" / f"{row['run_name']}-adapter"),
            "--resume-from-checkpoint",
            "auto",
        ]
        subprocess.run(command, cwd=ROOT, check=True)
        status = json.loads(
            (ROOT / "results/training_status.json").read_text(encoding="utf-8")
        )
        if status["status"] != "completed":
            row["status"] = status["status"]
            row["macro_f1"] = None
            continue

        metric_run_name = f"ablation_{row['run_name']}"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "src.baselines_local",
                "--model",
                "Qwen/Qwen2.5-3B-Instruct",
                "--adapter",
                str(ROOT / "models" / f"{row['run_name']}-adapter"),
                "--run-name",
                metric_run_name,
            ],
            cwd=ROOT,
            check=True,
        )
        metrics = json.loads(
            (ROOT / "results" / f"{metric_run_name}.json").read_text(encoding="utf-8")
        )
        row["status"] = "completed"
        row["macro_f1"] = metrics["macro_f1"]
        completed[(row["rank"], row["size"])] = row

    full_size_key = (16, min(2000, train_size))
    full_run = completed.get(full_size_key)
    full_row = next(row for row in plan if row["run_name"] == "train_size_full")
    if full_run:
        full_row["status"] = "alias_of_rank_16"
        full_row["macro_f1"] = full_run["macro_f1"]
    else:
        full_row["status"] = "blocked"
        full_row["macro_f1"] = None
    overall_status = (
        "completed"
        if all(row["status"] in {"completed", "alias_of_rank_16"} for row in plan)
        else "partial"
    )
    _write_results(plan, overall_status, None)


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()


if __name__ == "__main__":
    main()
