from src.run_ablations import build_plan


def test_ablation_plan_caps_requested_training_sizes_to_available_data():
    plan = build_plan(844)
    rank_runs = [row for row in plan if row["axis"] == "rank"]
    size_runs = [row for row in plan if row["axis"] == "training_size"]

    assert [row["rank"] for row in rank_runs] == [4, 16, 64]
    assert [row["value"] for row in size_runs] == [500, 2000, "full"]
    assert [row["size"] for row in size_runs] == [500, 844, 844]
