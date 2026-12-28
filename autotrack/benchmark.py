"""Runs the tracker through every challenge and prints the scores.

uv run python -m autotrack.benchmark [challenge ...] [--seeds 0-7] [--jobs 4]
"""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

from .city import CHALLENGES, DT
from .session import Session

DURATION = 70.0
COLUMNS = {  # name: (heading, format)
    "error": ("error m", "{:.2f}"), "coverage": ("coverage", "{:.1%}"), "rmse": ("rmse m", "{:.2f}"),
    "forecast_mae": ("2s MAE m", "{:.2f}"),
    "false_rate": ("false", "{:.1%}"), "switches": ("switches", "{:.2f}"), "identity": ("identity", "{:.3f}"),
    "honest": ("honest", "{:.1%}"), "held": ("held", "{:.0f}"), "lost": ("lost", "{:.0f}"), "ms": ("ms/step", "{:.0f}"),
}


def run(job: tuple[str, int]) -> dict:
    challenge, seed = job
    session, spent = Session(seed, challenge=challenge), []
    for _ in range(round(DURATION / DT)):
        start = time.perf_counter()
        snapshot = session.step()
        spent.append(time.perf_counter() - start)
    drones = session.metrics.truths * DT / 60  # drone minutes
    return {
        **snapshot.scores, "switches": snapshot.scores["id_switches"] / drones,
        "held": snapshot.held, "lost": snapshot.lost, "ms": 1000 * np.median(spent)}


def row(name: str, results: list[dict]) -> str:
    """Means over the runs, but totals for held and lost."""
    cells = []
    for key, (_, form) in COLUMNS.items():
        values = [r.get(key, np.nan) for r in results]
        cells.append(form.format(np.sum(values) if key in ("held", "lost") else np.nanmean(values)))
    return f"{name:<11}" + "".join(f"{c:>10}" for c in cells)


def main() -> None:
    parser = argparse.ArgumentParser(description="Scores per challenge. `switches` is per drone and minute.")
    parser.add_argument("challenges", nargs="*", default=[], help=f"default: all of {', '.join(CHALLENGES)}")
    parser.add_argument("--seeds", default="0-7", help="first-last")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    names = args.challenges or list(CHALLENGES)
    first, _, last = args.seeds.partition("-")
    seeds = range(int(first), int(last or first) + 1)
    jobs = [(name, seed) for name in names for seed in seeds]
    with ProcessPoolExecutor(args.jobs, get_context("spawn")) as pool:
        results = list(pool.map(run, jobs))
    print(f"{'':<11}" + "".join(f"{heading:>10}" for heading, _ in COLUMNS.values()))
    for name in names:
        print(row(name, [r for job, r in zip(jobs, results) if job[0] == name]))
    if len(names) > 1:
        print(row("all", results))


if __name__ == "__main__":
    main()
