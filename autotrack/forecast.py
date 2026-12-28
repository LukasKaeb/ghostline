"""One- and two-second viewer forecasts from an uninterrupted sequence of track estimates."""

from collections import deque
from functools import cache
from pathlib import Path

import numpy as np
from scipy.special import expit

from .city import CHALLENGES, DT, RACING
from .tracker import Track

FORECAST_SECONDS = 2
FORECAST_STEPS = round(FORECAST_SECONDS / DT)
_HORIZONS = np.arange(1, FORECAST_SECONDS + 1)[:, None]

# Average over the eight symmetries of the square city to avoid favouring a particular heading.
_AXES = np.array([
    [[a, 0, 0], [0, b, 0], [0, 0, 1]] for a in (-1, 1) for b in (-1, 1)
], dtype=np.float32)
_AXES = np.concatenate((_AXES, _AXES[:, [1, 0, 2]]))


@cache
def _weights() -> dict[str, np.ndarray]:
    with np.load(Path(__file__).with_name("forecast.npz")) as archive:
        return dict(archive)


class FlightForecast:
    def __init__(self):
        self.history: deque[tuple[np.ndarray, np.ndarray]] = deque(maxlen=FORECAST_STEPS)
        self.sustained_speed = 0.0
        self.hidden: np.ndarray | None = None

    def observe(self, track: Track, centre: np.ndarray, time: float) -> tuple[np.ndarray, np.ndarray]:
        """Scale distances and speeds consistently with the simulated training runs."""
        x, cov = track.belief.moments()
        p, v = x[:3], x[3:]
        speed = np.linalg.norm(v)
        error, change = np.zeros(3), np.zeros(3)
        if self.history:
            last, velocity = self.history[-1]
            error, change = p - last - DT * velocity, v - velocity
            self.sustained_speed = max(self.sustained_speed, min(speed, np.linalg.norm(velocity)))

        age = time - track.born
        peak = track.top_speed
        turning = track.belief.x[-1] - x
        variance = cov.diagonal().reshape(2, 3)
        horizontal = np.sqrt(variance[:, :2].mean(axis=1))
        vertical = np.sqrt(variance[:, 2])
        vectors = [(p - centre) / [230, 230, 60], v / [24, 24, 6], error / [3, 3, 2],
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
        self.history.append((p, v))
        return np.asarray(vectors, np.float32), np.asarray(scalars, np.float32)

    def _correction(self, vectors: np.ndarray, scalars: np.ndarray) -> np.ndarray:
        """One GRU step. Each output is a displacement relative to constant velocity."""
        w = _weights()
        if self.hidden is None:
            self.hidden = np.zeros((len(_AXES), len(w["r.bhn"])), dtype=np.float32)
        rotated = (vectors @ _AXES).reshape(len(_AXES), -1)
        features = np.concatenate((rotated, np.broadcast_to(scalars, (len(_AXES), len(scalars)))), axis=1)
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

    def predict(self, track: Track, centre: np.ndarray, time: float) -> tuple[np.ndarray, np.ndarray]:
        correction = self._correction(*self.observe(track, centre, time))
        path = []
        for seconds in range(1, FORECAST_SECONDS + 1):
            state, cov = track.motion.advance(track.belief, seconds).moments()
            path.append(state[:3])
        # Blend across the gap between the two cruise ranges. A single spike cannot enable it.
        slow, fast = CHALLENGES["city"].cruise[1], RACING["cruise"][0]
        weight = min(1.0, max(0.0, (self.sustained_speed - slow) / (fast - slow)))
        position, velocity = self.history[-1]
        predicted = position + _HORIZONS * velocity + correction
        model = np.array(path)
        return model + weight * (predicted - model), cov[:3, :3].copy()
