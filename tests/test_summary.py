import json

from src.generate_summary import build_ablation_table, build_results_table


def test_results_table_marks_unrun_metrics_as_not_available(tmp_path):
    status = {
        "status": "blocked",
        "reason": "No CUDA GPU.",
        "metrics": None,
    }
    (tmp_path / "base_zero_shot_status.json").write_text(json.dumps(status))

    table, notes = build_results_table(tmp_path)

    assert "| Base zero-shot | N/A | N/A | N/A | N/A | N/A |" in table
    assert any("No CUDA GPU" in note for note in notes)


def test_ablation_table_uses_only_saved_macro_f1(tmp_path):
    payload = {
        "status": "blocked",
        "reason": "No GPU.",
        "runs": [
            {
                "axis": "rank",
                "value": 16,
                "size": 844,
                "status": "blocked",
                "macro_f1": None,
            }
        ],
    }
    (tmp_path / "ablations.json").write_text(json.dumps(payload))

    table = build_ablation_table(tmp_path)

    assert "| LoRA rank | 16 | 844 | N/A | blocked |" in table
