import pandas as pd

from src.evaluate import evaluate_predictions, load_eval_subset


def test_invalid_responses_are_errors_and_in_confusion_matrix(tmp_path):
    examples = pd.DataFrame(
        [
            {"text": "first", "category": "Fileservice", "row_id": "one"},
            {"text": "second", "category": "Software", "row_id": "two"},
        ]
    )
    predictions = [
        {"raw_output": '{"category":"Fileservice","priority":null}', "latency_seconds": 0.1},
        {"raw_output": "not-json", "latency_seconds": 0.2},
    ]
    metrics = evaluate_predictions(
        examples,
        predictions,
        ["Fileservice", "Software"],
        tmp_path,
        "unit",
        "test-model",
    )

    assert metrics["accuracy"] == 0.5
    assert metrics["invalid_output_count"] == 1
    assert metrics["invalid_output_rate"] == 0.5
    assert metrics["confusion_matrix"] == [
        [1, 0, 0],
        [0, 0, 1],
        [0, 0, 0],
    ]
    assert (tmp_path / "unit.json").exists()
    assert (tmp_path / "unit.png").exists()


def test_subset_returns_all_rows_when_test_is_smaller_than_cap(tmp_path):
    path = tmp_path / "test.csv"
    pd.DataFrame(
        [{"text": "a", "category": "Software"}, {"text": "b", "category": "O365"}]
    ).to_csv(path, index=False)
    assert len(load_eval_subset(path, 300, 42)) == 2
