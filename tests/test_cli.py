import json

from segmentation.cli import main


def test_generate_then_run_end_to_end(tmp_path, capsys):
    data, results = tmp_path / "data", tmp_path / "results"
    main(["generate", "--out", str(data), "--seed", "5", "--population-rows", "3000", "--customer-rows", "1000"])
    main(["run", "--data", str(data), "--out", str(results)])
    printed = capsys.readouterr().out

    for name in ("summary.json", "cluster_comparison.csv", "elbow.csv", "explained_variance.csv",
                 "cluster_profiles.csv", "assignments.csv"):
        assert (results / name).exists(), name
    summary = json.loads((results / "summary.json").read_text())
    assert summary["rows"] == {"population": 3000, "customers": 1000, "input_columns": 75}
    assert len(summary["sparse_columns"]["dropped"]) == 6
    assert summary["pca"]["components"] == 40
    assert len(summary["comparison"]) == 4
    assert summary["peak_memory_mb"] > 0
    assert summary["planted_alignment"]["population"]
    assert "Share of rows per cluster" in printed
