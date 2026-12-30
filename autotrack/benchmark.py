"""Runs the tracker through every challenge and prints the scores.

uv run python -m autotrack.benchmark [challenge ...] [--seeds 0-7] [--jobs 4] [--placed]
"""

import argparse
import csv
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from .city import CHALLENGES, DT
from .demo import Sweep
from .director import Director
from .session import Session

COLUMNS = {  # name: (heading, format)
    "error": ("error m", "{:.2f}"), "coverage": ("coverage", "{:.1%}"), "rmse": ("rmse m", "{:.2f}"),
    "forecast_mae": ("2s MAE m", "{:.2f}"), "forecast_honest": ("2s honest", "{:.1%}"),
    "false_rate": ("false", "{:.1%}"), "switches": ("switches", "{:.2f}"), "identity": ("identity", "{:.3f}"),
    "honest": ("honest", "{:.1%}"), "held": ("held", "{:.0f}"), "lost": ("lost", "{:.0f}"), "ms": ("ms/step", "{:.0f}"),
}
GUARD_COLUMNS = {
    "stopped": ("stopped", "{:.2f}"), "breaches": ("breaches", "{:.2f}"),
    "friends_removed": ("friends", "{:.2f}"), "empty_removals": ("empty", "{:.2f}"),
    "warning": ("warning s", "{:.2f}"), "decision": ("decide s", "{:.2f}"),
}
PRISON_COLUMNS = {
    "deliveries": ("deliver", "{:.2f}"), "in_time": ("in time", "{:.2f}"), "late": ("late", "{:.2f}"),
    "wrong_wing": ("wrong", "{:.2f}"), "missed": ("missed", "{:.2f}"), "false_alarms": ("alarms", "{:.2f}"),
    "warning": ("warning s", "{:.2f}"), "lead": ("lead s", "{:.2f}"), "launch": ("launch m", "{:.1f}"),
}
EXTRA = {"guard": GUARD_COLUMNS, "prison": PRISON_COLUMNS}


def run(job: tuple[str, int], director: type[Director] = Director, placed: bool = False, guard_policy="full",
        prison_policy="goals", duration: float | None = None) -> dict:
    challenge, seed = job
    setup = CHALLENGES[challenge]
    session, spent = Session(seed, director_type=director, challenge=replace(setup, placed=placed or setup.placed)), []
    if session.guard:
        session.guard.policy = guard_policy
    if session.watch:
        session.watch.policy = prison_policy
    for _ in range(round((duration or setup.seconds) / DT)):
        start = time.perf_counter()
        snapshot = session.step()
        spent.append(time.perf_counter() - start)
    drones = session.metrics.truths * DT / 60  # drone minutes
    return {
        **snapshot.scores, "switches": snapshot.scores["id_switches"] / drones if drones else np.nan,
        "held": snapshot.held, "lost": snapshot.lost, "ms": 1000 * np.median(spent),
        **(snapshot.guard.scores if snapshot.guard else {})}


def row(name: str, results: list[dict]) -> str:
    """Means over the runs, but totals for held and lost."""
    cells = []
    columns = COLUMNS | EXTRA.get(name, {})
    for key, (_, form) in columns.items():
        values = [r.get(key, np.nan) for r in results]
        known = np.isfinite(values).any()
        cells.append(form.format(np.sum(values) if key in ("held", "lost") else np.nanmean(values) if known else np.nan))
    return f"{name:<11}" + "".join(f"{c:>10}" for c in cells)


def save_scores(path: Path, jobs: list[tuple[str, int]], results: list[dict], policy: str, guard_policy="full",
                prison_policy="goals") -> None:
    """Keep the per-city scores, omitting machine-dependent timings."""
    special = {"guard": guard_policy, "prison": prison_policy}
    fields = ["challenge", "seed", "policy", *(key for key in COLUMNS if key != "ms"), "forecast_count"]
    for extra, columns in EXTRA.items():
        if any(name == extra for name, _ in jobs):
            fields.extend(key for key in columns if key not in fields)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for (challenge, seed), scores in zip(jobs, results, strict=True):
            label = f"{policy}-{special[challenge]}" if challenge in special else policy
            writer.writerow(dict(challenge=challenge, seed=seed, policy=label, **scores))


def main() -> None:
    parser = argparse.ArgumentParser(description="Scores per challenge. `switches` is per drone and minute.")
    parser.add_argument("challenges", nargs="*", default=[], help=f"default: all of {', '.join(CHALLENGES)}")
    parser.add_argument("--seeds", default="0-7", help="first-last")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--sweep", action="store_true", help="rotate the dishes at full speed instead of planning scans")
    parser.add_argument("--placed", action="store_true", help="put the dishes where they see the most, not at the corners")
    parser.add_argument("--guard-policy", choices=["full", "behaviour", "replies"], default="full",
                        help="guard only: all evidence, never ask, or replies alone without priority")
    parser.add_argument("--prison-policy", choices=["goals", "straight", "waiting"], default="goals",
                        help="prison only: weigh all goals, the first wing straight ahead, or wait until it stops at one")
    parser.add_argument("--csv", type=Path, help="write one row of scores per challenge and seed")
    args = parser.parse_args()
    names = args.challenges or list(CHALLENGES)
    first, _, last = args.seeds.partition("-")
    seeds = range(int(first), int(last or first) + 1)
    if not seeds:
        parser.error("the first seed must be less than or equal to the last")
    jobs = [(name, seed) for name in names for seed in seeds]
    with ProcessPoolExecutor(args.jobs, get_context("spawn")) as pool:
        score = partial(run, director=Sweep if args.sweep else Director, placed=args.placed, guard_policy=args.guard_policy,
                        prison_policy=args.prison_policy)
        results = list(pool.map(score, jobs))
    if args.csv:
        policy = ("sweep" if args.sweep else "director") + args.placed * "-placed"
        save_scores(args.csv, jobs, results, policy, args.guard_policy, args.prison_policy)
    shown = None
    for name in names:
        columns = COLUMNS | EXTRA.get(name, {})
        if columns != shown:
            print(f"{'':<11}" + "".join(f"{heading:>10}" for heading, _ in columns.values()))
            shown = columns
        print(row(name, [r for job, r in zip(jobs, results) if job[0] == name]))
    if len(names) > 1:
        print(row("all", results))


if __name__ == "__main__":
    main()
