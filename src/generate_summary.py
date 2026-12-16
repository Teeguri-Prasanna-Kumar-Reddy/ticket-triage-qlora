"""Generate traceable README tables and results/summary.md from run artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from src.evaluate import ROOT


MODEL_ROWS = [
    ("Base zero-shot", "base_zero_shot.json", "base_zero_shot_status.json", None),
    ("Base few-shot", "base_few_shot.json", "base_few_shot_status.json", None),
    (
        "Groq Llama 3.3 70B",
        None,
        "groq_llama_3_3_70b_status.json",
        "groq_llama_3_3_70b",
    ),
    (
        "Fine-tuned (FP16 merged)",
        "finetuned_fp16.json",
        None,
        "fp16",
    ),
    (
        "Fine-tuned (GGUF Q4_K_M)",
        "finetuned_gguf_q4_k_m.json",
        None,
        "gguf",
    ),
]


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _format_metric(value: Any, places: int = 3) -> str:
    return "N/A" if value is None else f"{float(value):.{places}f}"


def _format_size(value: Any) -> str:
    if value is None:
        return "N/A"
    size = float(value)
    units = ["B", "KB", "MB", "GB", "TB"]
    for unit in units:
        if size < 1024 or unit == units[-1]:
            return f"{size:.2f} {unit}"
        size /= 1024
    return "N/A"


def _model_entry(
    results_dir: Path,
    metric_file: str | None,
    status_file: str | None,
    export_key: str | None,
) -> tuple[dict[str, Any] | None, str | None, Any]:
    metrics = _read_json(results_dir / metric_file) if metric_file else None
    status = _read_json(results_dir / status_file) if status_file else None
    export_status = _read_json(results_dir / "export_status.json")
    size_bytes = None

    if export_key and export_status:
        if export_key == "fp16":
            metrics = metrics or export_status.get("fp16_metrics")
            size_bytes = export_status.get("fp16_size_bytes")
        else:
            metrics = metrics or export_status.get("gguf_metrics")
            size_bytes = export_status.get("gguf_size_bytes")
    if metrics and metrics.get("model_size_bytes") is not None:
        size_bytes = metrics["model_size_bytes"]

    reason = None
    if not metrics:
        if status:
            reason = status.get("reason")
        elif export_status:
            reason = export_status.get("reason")
        else:
            reason = "No run artifact is available."
    return metrics, reason, size_bytes


def build_results_table(results_dir: Path) -> tuple[str, list[str]]:
    lines = [
        "| Model | Accuracy | Macro-F1 | Invalid output % | p95 latency | Size |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    notes: list[str] = []
    for name, metric_file, status_file, export_key in MODEL_ROWS:
        metrics, reason, size_bytes = _model_entry(
            results_dir, metric_file, status_file, export_key
        )
        if not metrics:
            lines.append(f"| {name} | N/A | N/A | N/A | N/A | N/A |")
            notes.append(f"- **{name}:** not run - {reason}")
            continue

        latency = metrics.get("latency_seconds_per_example", {}).get("p95")
        latency_text = "N/A" if latency is None else f"{float(latency) * 1000:.1f} ms"
        invalid_rate = metrics.get("invalid_output_rate")
        invalid_text = (
            "N/A" if invalid_rate is None else f"{float(invalid_rate) * 100:.2f}%"
        )
        lines.append(
            "| "
            + " | ".join(
                [
                    name,
                    _format_metric(metrics.get("accuracy")),
                    _format_metric(metrics.get("macro_f1")),
                    invalid_text,
                    latency_text,
                    _format_size(size_bytes),
                ]
            )
            + " |"
        )
    if notes:
        lines.extend(["", *notes])
    return "\n".join(lines), notes


def build_ablation_table(results_dir: Path) -> str:
    artifact = _read_json(results_dir / "ablations.json")
    lines = [
        "| Ablation | Requested value | Actual training rows | Macro-F1 | Status |",
        "|---|---:|---:|---:|---|",
    ]
    if not artifact:
        return "\n".join(
            lines + ["| Not run | N/A | N/A | N/A | No ablation artifact |"]
        )
    for row in artifact.get("runs", []):
        axis = "LoRA rank" if row["axis"] == "rank" else "Training set size"
        score = _format_metric(row.get("macro_f1"))
        lines.append(
            f"| {axis} | {row['value']} | {row['size']} | {score} | {row['status']} |"
        )
    if artifact.get("reason"):
        lines.extend(["", artifact["reason"]])
    if artifact.get("training_size_note"):
        lines.extend(["", artifact["training_size_note"]])
    return "\n".join(lines)


def build_failure_section(results_dir: Path) -> str:
    order = [
        "finetuned_fp16.json",
        "finetuned_gguf_q4_k_m.json",
        "base_zero_shot.json",
        "base_few_shot.json",
    ]
    for filename in order:
        metrics = _read_json(results_dir / filename)
        if metrics and metrics.get("failure_cases"):
            lines = []
            for index, case in enumerate(metrics["failure_cases"][:5], start=1):
                if case.get("parse_error"):
                    analysis = (
                        f"Output format failure ({case['parse_error']}); the parser "
                        "counts this as an incorrect prediction."
                    )
                else:
                    analysis = (
                        f"Predicted {case['predicted_category']!r} instead of "
                        f"{case['true_category']!r}; inspect this confusion for "
                        "overlapping category cues before assigning a root cause."
                    )
                lines.append(
                    f"{index}. **True:** `{case['true_category']}`; "
                    f"**predicted:** `{case['predicted_category'] or 'invalid'}`. "
                    f"**Ticket excerpt:** {case['text'][:300]!r}. **Analysis:** {analysis}"
                )
            return "\n".join(lines)
    return (
        "No model predictions were produced in this environment, so there are no "
        "measured failure examples to analyze. This section will be populated from "
        "the evaluation JSON after inference runs."
    )


def build_confusion_section(results_dir: Path) -> str:
    for filename in (
        "finetuned_fp16.png",
        "finetuned_gguf_q4_k_m.png",
        "base_zero_shot.png",
        "base_few_shot.png",
    ):
        if (results_dir / filename).is_file():
            return f"![Measured confusion matrix](results/{filename})"
    return (
        "No confusion matrix is available yet because no model produced test "
        "predictions. Evaluation writes a PNG alongside each metrics JSON."
    )


def build_dataset_profile(summary_path: Path, config_path: Path) -> str:
    summary = _read_json(summary_path)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not summary:
        return "Run `python -m src.data_prep` to generate the dataset profile."
    language_counts = ", ".join(
        f"{language}: {count}"
        for language, count in summary["language_counts_before_english_filter"].items()
    )
    category_rows = "\n".join(
        f"| {category} | {count} |"
        for category, count in summary["class_distribution"].items()
    )
    return "\n".join(
        [
            f"- Source rows: {summary['source_rows']}; retained after filtering: {summary['retained_rows']}.",
            f"- Pre-filter language estimates from langid: {language_counts}.",
            f"- Removed: {summary['removed_non_english']} non-English rows, "
            f"{summary['removed_exact_duplicates']} exact duplicates, "
            f"{summary.get('removed_conflicting_duplicate_rows', 0)} conflicting duplicate rows, "
            f"{summary['removed_near_empty']} near-empty rows, and "
            f"{summary['removed_rare_class_rows']} rare-class rows.",
            f"- Redacted in source text: {summary.get('redacted_approver_fields', 0)} "
            f"approver field values and {summary.get('redacted_email_addresses', 0)} email addresses.",
            f"- Text characters: min {summary['text_char_length']['min']}, "
            f"median {summary['text_char_length']['median']}, "
            f"mean {summary['text_char_length']['mean']:.2f}, "
            f"max {summary['text_char_length']['max']}.",
            f"- Split sizes: {summary['split_sizes']}; overlapping split IDs: "
            f"{summary['split_overlap_count']}. Seed: {summary['seed']}.",
            "",
            "| Retained category | Rows |",
            "|---|---:|",
            category_rows,
            "",
            f"Source revision: `{summary['revision']}`; license: `{summary['license']}`. "
            f"Configured split ratios: {config['splits']}.",
        ]
    )


def _replace_section(
    document: str, start_marker: str, end_marker: str, content: str
) -> str:
    start = document.find(start_marker)
    end = document.find(end_marker)
    if start < 0 or end < 0 or end <= start:
        raise ValueError(f"README markers are missing or out of order: {start_marker}")
    return (
        document[: start + len(start_marker)]
        + "\n"
        + content
        + "\n"
        + document[end:]
    )


def generate() -> str:
    results_dir = ROOT / "results"
    readme_path = ROOT / "README.md"
    readme = readme_path.read_text(encoding="utf-8")
    results_table, _ = build_results_table(results_dir)
    ablation_table = build_ablation_table(results_dir)
    failures = build_failure_section(results_dir)
    confusion = build_confusion_section(results_dir)
    dataset_profile = build_dataset_profile(
        ROOT / "data/processed/data_summary.json", ROOT / "configs/train.yaml"
    )
    readme = _replace_section(
        readme,
        "<!-- GENERATED_DATASET_START -->",
        "<!-- GENERATED_DATASET_END -->",
        dataset_profile,
    )
    readme = _replace_section(
        readme,
        "<!-- GENERATED_RESULTS_START -->",
        "<!-- GENERATED_RESULTS_END -->",
        results_table,
    )
    readme = _replace_section(
        readme,
        "<!-- GENERATED_ABLATIONS_START -->",
        "<!-- GENERATED_ABLATIONS_END -->",
        ablation_table,
    )
    readme = _replace_section(
        readme,
        "<!-- GENERATED_FAILURES_START -->",
        "<!-- GENERATED_FAILURES_END -->",
        failures,
    )
    readme = _replace_section(
        readme,
        "<!-- GENERATED_CONFUSION_START -->",
        "<!-- GENERATED_CONFUSION_END -->",
        confusion,
    )
    readme_path.write_text(readme, encoding="utf-8")

    summary = "\n".join(
        [
            "# Run summary",
            "",
            "Generated by `python -m src.generate_summary` from the JSON artifacts in `results/` and the data-preparation report.",
            "",
            "## Model results",
            "",
            results_table,
            "",
            "## Ablations",
            "",
            ablation_table,
            "",
            "## Failure cases",
            "",
            failures,
            "",
            "## Confusion matrix",
            "",
            confusion,
            "",
            "## Data profile",
            "",
            dataset_profile,
            "",
        ]
    )
    summary_path = results_dir / "summary.md"
    summary_path.write_text(summary, encoding="utf-8")
    print(summary)
    return summary


if __name__ == "__main__":
    generate()
