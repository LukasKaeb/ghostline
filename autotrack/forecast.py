"""One- and two-second viewer forecasts from an uninterrupted sequence of track estimates."""

from collections import deque
from functools import cache
from pathlib import Path

import numpy as np
from scipy.special import expit

from .city import DT
from .obstacles import Obstacles
from .tracker import Track

FORECAST_SECONDS = 2
FORECAST_STEPS = round(FORECAST_SECONDS / DT)
_HORIZONS = np.arange(1, FORECAST_SECONDS + 1)[:, None]

# Average over the eight symmetries of the square city to avoid favouring a particular heading.
_AXES = np.array([
    [[a, 0, 0], [0, b, 0], [0, 0, 1]] for a in (-1, 1) for b in (-1, 1)
], dtype=np.float32)
_AXES = np.concatenate((_AXES, _AXES[:, [1, 0, 2]]))

SIGHT = 150.0  # metres. Buildings further away say little about the next two seconds
_COMPASS = np.arange(16) * np.pi / 8  # directions in the city
_FAN = np.radians([-90, -60, -40, -25, -12, 0, 12, 25, 40, 60, 90])  # directions relative to the flight


def _reorder(axes: np.ndarray) -> np.ndarray:
    """Which entry of `surroundings` ends up where when the city is turned or mirrored."""
    turned = np.stack((np.cos(_COMPASS), np.sin(_COMPASS)), axis=1) @ axes[:2, :2]
    compass = np.argsort(np.round(np.arctan2(turned[:, 1], turned[:, 0]) / (np.pi / 8)).astype(int) % 16)
    fan = np.arange(len(_FAN))[::-1 if np.linalg.det(axes) < 0 else 1]
    return np.concatenate((compass, 16 + fan, 16 + len(_FAN) + fan))


_ORDER = np.array([_reorder(axes) for axes in _AXES])


def surroundings(positions: np.ndarray, velocities: np.ndarray, buildings: Obstacles, box: np.ndarray) -> np.ndarray:
    """Per row: how far it is to the next building in all directions and ahead, and ahead to the edge of the flight area."""
    heading = np.arctan2(velocities[:, 1], velocities[:, 0])[:, None] + _FAN
    angles = np.concatenate((np.broadcast_to(_COMPASS, (len(positions), len(_COMPASS))), heading), axis=1)
    direction = np.stack((np.cos(angles), np.sin(angles)), axis=-1)
    inverse = 1 / np.where(np.abs(direction) < 1e-9, 1e-9, direction)
    here = positions[:, None, None, :2]
    a, b = (buildings.lo[:, :2] - here) * inverse[:, :, None], (buildings.hi[:, :2] - here) * inverse[:, :, None]
    enter, leave = np.minimum(a, b).max(axis=-1), np.maximum(a, b).min(axis=-1)
    hit = (enter <= leave) & (leave >= 0) & (buildings.hi[:, 2] > positions[:, None, None, 2])
    walls = np.where(hit, enter.clip(0), np.inf).min(axis=-1, initial=SIGHT)
    ahead, here = inverse[:, len(_COMPASS):], positions[:, None, :2]
    edge = np.maximum((box[0, :2] - here) * ahead, (box[1, :2] - here) * ahead).min(axis=-1)
    return np.concatenate((walls, edge.clip(0, 2 * SIGHT)), axis=1).astype(np.float32) / np.float32(SIGHT)


@cache
def _weights() -> dict[str, np.ndarray]:
    with np.load(Path(__file__).with_name("forecast.npz")) as archive:
        return dict(archive)


class FlightForecast:
    def __init__(self, buildings: Obstacles, box: np.ndarray):
        """buildings, box: the same map that the tracker has, and the area in which drones fly."""
        self.buildings, self.box = buildings, box
        self.centre = box.mean(axis=0)
        self.history: deque[tuple[np.ndarray, np.ndarray]] = deque(maxlen=FORECAST_STEPS)
        self.hidden: np.ndarray | None = None

    def observe(self, track: Track, path: np.ndarray, time: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """What the network sees: vectors that turn with the city, plain numbers, and the surroundings.

        path: where the motion model expects the track after one and two seconds.
        """
        x, cov = track.belief.moments()
        p, v = x[:3], x[3:]
        speed = np.linalg.norm(v)
        error, change = np.zeros(3), np.zeros(3)
        if self.history:
            last, velocity = self.history[-1]
            error, change = p - last - DT * velocity, v - velocity

        age = time - track.born
        peak = track.top_speed
        turning = track.belief.x[-1] - x
        variance = cov.diagonal().reshape(2, 3)
        horizontal = np.sqrt(variance[:, :2].mean(axis=1))
        vertical = np.sqrt(variance[:, 2])
        vectors = [(p - self.centre) / [230, 230, 60], v / [24, 24, 6], error / [3, 3, 2],
                   change / [3, 3, 1.3], turning[:3] / [2, 2, 1.5], turning[3:] / [4, 4, 1.5]]
        scalars = [
            track.belief.weights[-1], time - track.last_seen, sum(t == time for t in track.seen_by.values()) / 2,
            peak / 35, max(0, 1 - age / 5), np.log1p(age) / 3, speed / 25, np.linalg.norm(change) / 4,
            min(2, max(0, (peak - speed) / 15)), horizontal[0] / 5, vertical[0] / 5,
            horizontal[1] / 7, vertical[1] / 3,
        ]
        for seconds in range(1, FORECAST_SECONDS + 1):
            steps = round(seconds / DT)
            lag = min(steps, len(self.history))
            last, velocity = self.history[-lag] if lag else (p, v)
            miss = p - last - velocity * (lag * DT)
            delta = v - velocity
            vectors.extend((miss / (steps * 1.6), delta / (steps + 3)))
            scalars.extend((np.linalg.norm(miss) / (steps * 2), np.linalg.norm(delta) / (steps + 3),
                            np.linalg.norm(velocity) / 25))
        vectors.extend((path - p - _HORIZONS * v) / (6 * _HORIZONS))
        self.history.append((p, v))
        return (np.asarray(vectors, np.float32), np.asarray(scalars, np.float32),
                surroundings(p[None], v[None], self.buildings, self.box)[0])

    def _correction(self, vectors: np.ndarray, scalars: np.ndarray, around: np.ndarray) -> np.ndarray:
        """One GRU step. Each output is a displacement relative to constant velocity."""
        w = _weights()
        if self.hidden is None:
            self.hidden = np.zeros((len(_AXES), len(w["r.bhn"])), dtype=np.float32)
        rotated = (vectors @ _AXES).reshape(len(_AXES), -1)
        features = np.concatenate((rotated, np.broadcast_to(scalars, (len(_AXES), len(scalars))), around[_ORDER]), axis=1)
        features = features.clip(-4, 4)
        r, z, n = np.split(features @ w["r.Wx"].T + w["r.b"], 3, axis=1)
        a, b, c = np.split(self.hidden @ w["r.Wh"].T, 3, axis=1)
        keep = expit(z + b)
        update = np.tanh(n + expit(r + a) * (c + w["r.bhn"]))
        self.hidden = keep * self.hidden + (1 - keep) * update
        state = np.concatenate((features, self.hidden), axis=1)
        h = state @ w["d.weight"].T + w["d.bias"]
        offsets = (h * expit(h)) @ w["o.weight"].T + w["o.bias"]
        return (offsets.reshape(-1, FORECAST_SECONDS, 3) @ _AXES.mT).mean(axis=0) * (10 * _HORIZONS)

    def predict(self, track: Track, time: float) -> tuple[np.ndarray, np.ndarray]:
        path = []
        for seconds in range(1, FORECAST_SECONDS + 1):
            state, cov = track.motion.advance(track.belief, seconds).moments()
            path.append(state[:3])
        correction = self._correction(*self.observe(track, np.array(path), time))
        position, velocity = self.history[-1]
        return position + _HORIZONS * velocity + correction, cov[:3, :3].copy()
