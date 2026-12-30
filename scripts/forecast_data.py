"""Simulate flights and store what the forecast sees, together with where each drone really went.

uv run python scripts/forecast_data.py out_folder [--first 1000] [--runs 1200] [--jobs 8]

Finished runs are kept, so an interrupted call can be repeated.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np

from autotrack.city import CHALLENGES, DT, build_city
from autotrack.forecast import FORECAST_STEPS, FlightForecast
from autotrack.metrics import Metrics

# One block of runs. Racing has the largest errors, so it appears most often.
BLOCK = ("fast", "fast", "mix", "city", "fast", "maze", "fast", "storm", "evasive", "fast",
         "mix", "maze", "fast", "city", "fast", "storm", "crossing", "fast", "swarm", "crowd")


def simulate(mode: str, seed: int, seconds: float = 70) -> dict[str, np.ndarray]:
    challenge = replace(CHALLENGES["city"], racing=0.5) if mode == "mix" else CHALLENGES[mode]
    sim, system = build_city(seed, challenge=challenge)
    scores = Metrics(match_distance=30)
    truth, rows, active, sequences = [], [], {}, 0
    for step in range(round(seconds / DT)):
        sim.advance(DT)
        tracks = system.step(sim.time, sim.scan)
        truth.append({d.id: d.position.copy() for d in sim.active})
        matched = scores.add(truth[-1], {t.id: t.position for t in tracks})
        labels = {t: d for d, t in matched.items()}
        active = {t: active[t] for t in tracks if t in active}
        for t in tracks:
            if t not in active:
                active[t] = FlightForecast(sim.obstacles, sim.flight_box), sequences
                sequences += 1
            history, sequence = active[t]
            path = np.array([t.motion.advance(t.belief, s).moments()[0][:3] for s in (1, 2)])
            vectors, scalars, around = history.observe(t, path, sim.time)
            rows.append((sequence, step, labels.get(t.id, -1), np.r_[vectors.ravel(), scalars, around], t.x))

    # Drone positions now and at each of the next eight scans. NaN where no drone is matched or the run is over.
    future = np.full((len(rows), FORECAST_STEPS + 1, 3), np.nan)
    for k, (_, step, drone, *_) in enumerate(rows):
        for j in range(FORECAST_STEPS + 1):
            if step + j < len(truth) and drone in truth[step + j]:
                future[k, j] = truth[step + j][drone]
    sequence, step, _, features, state = zip(*rows)
    return dict(
        mode=mode, seed=seed, sequence=np.array(sequence), step=np.array(step), features=np.array(features, np.float32),
        state=np.array(state), future=future)


def save(job: tuple[str, int], folder: Path) -> None:
    mode, seed = job
    target = folder / f"{mode}-{seed}.npz"
    if not target.exists():
        part = target.with_suffix(".part")
        with part.open("wb") as file:
            np.savez_compressed(file, **simulate(mode, seed))
        part.rename(target)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--first", type=int, default=1000, help="first seed. Tests and benchmarks use seeds below 1000")
    parser.add_argument("--runs", type=int, default=1200)
    parser.add_argument("--modes", nargs="+", default=BLOCK)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    jobs = [(args.modes[i % len(args.modes)], args.first + i) for i in range(args.runs)]
    with ProcessPoolExecutor(args.jobs) as pool:
        for done, _ in enumerate(pool.map(partial(save, folder=args.folder), jobs), 1):
            if done % 50 == 0:
                print(f"{done} of {len(jobs)} runs", flush=True)


if __name__ == "__main__":
    main()
