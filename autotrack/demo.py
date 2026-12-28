"""2D demo: narrow-view sensors have to find and follow eight manoeuvring targets.

python -m autotrack.demo [--seed N] [--out replay.html]
"""

import argparse
import json
from pathlib import Path

import numpy as np

from . import AngularSensor, Director, Kinematic, Tracker, TrackingSystem
from .metrics import Metrics
from .sim import Simulation, Target, wander

SIZE, DT = 1000.0, 0.25


class Sweep(Director):
    """Baseline for comparison: every sensor rotates at full speed and ignores the tracks.

    In 3D it alternates between a low and a high elevation on each turn.
    """

    def aim(self, tracker, sensors, dt):
        for s in sensors:
            pointing = s.pointing.copy()
            pointing[0] += s.slew_rate * dt
            if s.dims == 3:
                turns = int(tracker.time * s.slew_rate / (2 * np.pi))
                pointing[1] = s.fov * (0.5 + turns % 2)
            s.slew(pointing, dt)


def make_targets(rng) -> list[Target]:
    """Eight targets. The first leaves after 55 s and the last two arrive after 25 s."""
    targets = []
    for i in range(8):
        position = rng.uniform(200, 800, 2)
        heading, speed = rng.uniform(-np.pi, np.pi), rng.uniform(5, 15)
        targets.append(Target(
            i + 1, position, speed * np.array([np.cos(heading), np.sin(heading)]),
            wander([[150, 150], [850, 850]], rng.uniform(0.1, 0.4), rng.uniform(10, 25)),
            start=25.0 if i >= 6 else 0.0, end=55.0 if i == 0 else np.inf,
        ))
    return targets


def run(seed: int = 0, director_type: type[Director] = Director, duration: float = 90.0) -> tuple[dict, dict]:
    """Returns the metrics and the scene for the replay page."""
    sim = Simulation(make_targets(np.random.default_rng(seed)), seed)
    sensors = [
        AngularSensor(p, max_range=900, fov=np.radians(30), range_sigma=3, angle_sigma=np.radians(0.5),
                      slew_rate=np.radians(90), pointing=a, pd=0.9, false_alarms=0.3)
        for p, a in (((0, 0), 0.8), ((SIZE, 0), 2.3), ((SIZE / 2, SIZE), -1.6))
    ]
    system = TrackingSystem(
        Tracker(Kinematic(2, 5.0, (15.0,)), lost_sigma=60), sensors, director_type([[0, 0], [SIZE, SIZE]]))
    metrics, frames = Metrics(match_distance=30), []

    while sim.time < duration:
        sim.advance(DT)
        detections = []

        def scan(sensor):
            Z = sim.scan(sensor)
            detections.extend(sensor.locate(z)[0] for z in Z)
            return Z

        tracks = system.step(sim.time, scan)
        metrics.add({t.id: t.position for t in sim.active}, {t.id: t.position for t in tracks})
        frames.append({
            "t": round(sim.time, 2),
            "truth": [t.position.round(1).tolist() for t in sim.active],
            "tracks": [{"id": t.id, "p": t.position.round(1).tolist(), "v": t.velocity.round(1).tolist(),
                        "P": t.P[:2, :2].round(2).tolist(), "age": round(sim.time - t.last_seen, 2)} for t in tracks],
            "detections": [d.round(1).tolist() for d in detections],
            "aim": [s.pointing.round(3).tolist() for s in sensors],
        })
    scene = {"size": SIZE, "dt": DT, "frames": frames,
             "sensors": [{"p": s.position.tolist(), "range": s.max_range, "fov": s.fov} for s in sensors]}
    return metrics.summary(), scene


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("replay.html"))
    args = parser.parse_args()
    for name, director_type in (("sweep", Sweep), ("autonomous", Director)):
        summary, scene = run(args.seed, director_type)
        print(f"{name:>10}: " + "  ".join(f"{k}={v:.3g}" for k, v in summary.items()))
    template = Path(__file__).with_name("replay.html").read_text()
    args.out.write_text(template.replace("/*SCENE*/null", json.dumps(scene, separators=(",", ":"))))
    print(f"replay: {args.out.resolve()}")


if __name__ == "__main__":
    main()
