"""Download, inspect, clean, and deterministically split the ticket corpus."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter
from html import unescape
from pathlib import Path
from typing import Any

import langid
import pandas as pd
import requests
import yaml
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
SAMPLE_PATH = DATA_DIR / "sample.csv"
APPROVER_PATTERN = re.compile(r"(?i)(\bapprover\s*=\s*)[^,;.!?]+")
EMAIL_PATTERN = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)


def clean_text(value: Any) -> str:
    """Normalize markup, controls, and whitespace without rewriting content."""
    text = unescape(str(value))
    text = unicodedata.normalize("NFKC", text)
    text = APPROVER_PATTERN.sub(r"\1[REDACTED]", text)
    text = EMAIL_PATTERN.sub("[EMAIL]", text)
    text = "".join(char for char in text if char.isprintable() or char.isspace())
    return re.sub(r"\s+", " ", text).strip()


def _download_split(split: str, dataset_id: str, revision: str) -> Path:
    owner, name = dataset_id.split("/", maxsplit=1)
    url = (
        f"https://huggingface.co/datasets/{owner}/{name}/resolve/"
        f"{revision}/data/{split}-00000-of-00001.parquet"
    )
    destination = RAW_DIR / f"{split}.parquet"
    if destination.exists():
        return destination
    response = requests.get(url, timeout=120)
    response.raise_for_status()
    destination.write_bytes(response.content)
    return destination


def _load_sources(dataset_id: str, revision: str) -> pd.DataFrame:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    frames: list[pd.DataFrame] = []
    for split in ("train", "test"):
        path = _download_split(split, dataset_id, revision)
        frame = pd.read_parquet(path)
        frame["source_split"] = split
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def _stratified_splits(
    frame: pd.DataFrame, seed: int, ratios: dict[str, float]
) -> dict[str, pd.DataFrame]:
    train_ratio = ratios["train"]
    validation_ratio = ratios["validation"]
    test_ratio = ratios["test"]
    if abs(train_ratio + validation_ratio + test_ratio - 1.0) > 1e-9:
        raise ValueError("Train, validation, and test ratios must sum to 1.")

    train_frame, remainder = train_test_split(
        frame,
        test_size=validation_ratio + test_ratio,
        random_state=seed,
        stratify=frame["category"],
    )
    relative_test_ratio = test_ratio / (validation_ratio + test_ratio)
    validation_frame, test_frame = train_test_split(
        remainder,
        test_size=relative_test_ratio,
        random_state=seed,
        stratify=remainder["category"],
    )
    return {
        "train": train_frame.reset_index(drop=True),
        "validation": validation_frame.reset_index(drop=True),
        "test": test_frame.reset_index(drop=True),
    }


def prepare(config_path: Path) -> dict[str, Any]:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    dataset_config = config["dataset"]
    seed = int(config["seed"])
    langid.set_languages(["en", "de", "pt", "es"])
    source = _load_sources(dataset_config["id"], dataset_config["revision"])
    initial_count = len(source)
    redacted_approver_fields = sum(
        len(APPROVER_PATTERN.findall(str(text))) for text in source["text"]
    )
    redacted_email_addresses = sum(
        len(EMAIL_PATTERN.findall(str(text))) for text in source["text"]
    )

    class_names = dataset_config["class_names"]
    source["category"] = source["label"].map(
        lambda value: class_names[int(value)]
        if isinstance(value, (int, float))
        else str(value)
    )
    source["text"] = source["text"].map(clean_text)
    source = source.loc[source["text"].str.len() >= int(dataset_config["minimum_text_chars"])].copy()
    after_short_filter = len(source)

    source["language"] = source["text"].map(lambda text: langid.classify(text)[0])
    language_counts = dict(sorted(Counter(source["language"]).items()))
    if dataset_config["english_only"]:
        source = source.loc[source["language"] == "en"].copy()

    source["row_id"] = source["text"].map(
        lambda text: hashlib.sha256(text.casefold().encode("utf-8")).hexdigest()
    )
    duplicate_groups = source.groupby("row_id")["category"].nunique()
    conflicting_ids = set(duplicate_groups[duplicate_groups > 1].index)
    conflicting_duplicate_rows = int(source["row_id"].isin(conflicting_ids).sum())
    source = source.loc[~source["row_id"].isin(conflicting_ids)].copy()
    duplicate_count = int(source["row_id"].duplicated(keep="first").sum())
    source = source.drop_duplicates("row_id", keep="first").copy()

    counts = source["category"].value_counts()
    rare_labels = counts[counts < int(dataset_config["minimum_class_count"])].index.tolist()
    removed_rare_class_rows = int(source["category"].isin(rare_labels).sum())
    if rare_labels:
        source = source.loc[~source["category"].isin(rare_labels)].copy()

    if source.empty:
        raise ValueError("No rows remain after text/language/class filtering.")
    if source["category"].value_counts().min() < 3:
        raise ValueError("Every retained class needs at least 3 rows for splitting.")
    source["priority"] = None

    splits = _stratified_splits(source, seed, config["splits"])
    max_train = dataset_config.get("max_train_examples")
    if max_train and len(splits["train"]) > int(max_train):
        # Stratified truncation is used only when a configured cap is smaller
        # than the split; all validation and test examples remain untouched.
        capped, _ = train_test_split(
            splits["train"],
            train_size=int(max_train),
            random_state=seed,
            stratify=splits["train"]["category"],
        )
        splits["train"] = capped.reset_index(drop=True)

    row_sets = {name: set(frame["row_id"]) for name, frame in splits.items()}
    if (
        row_sets["train"] & row_sets["validation"]
        or row_sets["train"] & row_sets["test"]
        or row_sets["validation"] & row_sets["test"]
    ):
        raise AssertionError("A cleaned ticket appears in more than one split.")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    columns = ["text", "category", "priority", "row_id", "language"]
    for name, frame in splits.items():
        frame[columns].to_csv(PROCESSED_DIR / f"{name}.csv", index=False)

    sample_size = min(int(dataset_config["sample_size"]), len(splits["train"]))
    sample = splits["train"].sample(n=sample_size, random_state=seed)
    sample[columns].to_csv(SAMPLE_PATH, index=False)

    labels = sorted(source["category"].unique())
    text_lengths = source["text"].str.len()
    summary: dict[str, Any] = {
        "dataset_id": dataset_config["id"],
        "revision": dataset_config["revision"],
        "license": dataset_config["license"],
        "seed": seed,
        "source_rows": initial_count,
        "redacted_approver_fields": redacted_approver_fields,
        "redacted_email_addresses": redacted_email_addresses,
        "removed_near_empty": initial_count - after_short_filter,
        "language_counts_before_english_filter": language_counts,
        "removed_non_english": after_short_filter - int(
            sum(language_counts.get(language, 0) for language in ["en"])
        )
        if dataset_config["english_only"]
        else 0,
        "removed_exact_duplicates": duplicate_count,
        "removed_conflicting_duplicate_rows": conflicting_duplicate_rows,
        "removed_rare_class_rows": removed_rare_class_rows,
        "removed_rare_classes": rare_labels,
        "retained_rows": len(source),
        "priority_labels": [],
        "labels": labels,
        "class_distribution": {
            key: int(value) for key, value in source["category"].value_counts().sort_index().items()
        },
        "text_char_length": {
            "min": int(text_lengths.min()),
            "median": float(text_lengths.median()),
            "mean": float(text_lengths.mean()),
            "max": int(text_lengths.max()),
        },
        "split_sizes": {name: len(frame) for name, frame in splits.items()},
        "split_class_distribution": {
            name: {key: int(value) for key, value in frame["category"].value_counts().sort_index().items()}
            for name, frame in splits.items()
        },
        "split_overlap_count": 0,
        "language_filter": "langid, keep only language code en"
        if dataset_config["english_only"]
        else "disabled",
    }
    summary_path = PROCESSED_DIR / "data_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "train.yaml")
    args = parser.parse_args()
    summary = prepare(args.config)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

