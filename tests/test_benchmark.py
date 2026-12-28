import csv

from autotrack import benchmark
from autotrack.demo import Sweep


def test_csv_records_scores_by_seed_without_wall_clock_timings(tmp_path, monkeypatch):
    monkeypatch.setattr(benchmark, "DURATION", 3.0)
    jobs = [("city", 201), ("city", 202)]
    scores = [benchmark.run(job, director=Sweep) for job in jobs]
    path = tmp_path / "sweep.csv"
    benchmark.save_scores(path, jobs, scores, "sweep")

    with path.open(newline="") as file:
        rows = list(csv.DictReader(file))
    assert [(r["challenge"], r["seed"], r["policy"]) for r in rows] == [
        ("city", "201", "sweep"), ("city", "202", "sweep")]
    for row, score in zip(rows, scores, strict=True):
        assert float(row["coverage"]) == score["coverage"]
        assert int(row["forecast_count"]) == score["forecast_count"]
        assert "ms" not in row
