"""A small reference simulation. Replace it with your own; the tracker does not depend on it."""

import copy
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .sensors import Sensor


@dataclass
class Target:
    id: int
    position: np.ndarray
    velocity: np.ndarray
    acceleration: Callable[[float, np.ndarray, np.ndarray], np.ndarray] | None = None
    start: float = 0.0
    end: float = np.inf


@dataclass(frozen=True)
class Flaws:
    """How the real sensors differ from what the tracker was told. It has to find out by itself."""

    pd: float | None = None
    false_alarms: float | None = None
    bias: float = 0.0  # each measurement component of each sensor is off by a fixed error, this many sigmas (typical)
    glint: float = 0.0  # share of detections with GLINT_FACTOR times the usual noise
    merge: float = 0.0  # targets closer than this many sigmas in every component give one detection between them
    outages: tuple[tuple[int, float, float], ...] = ()  # (sensor, from, until): it reports nothing, and no fault either
    low: float = 0.0  # share of detections that echoes swallow within LOW metres of the ground or a wall


GLINT_FACTOR = 6.0
LOW = 12.0


def wander(bounds, turn_rate: float, period: float) -> Callable:
    """2D behaviour at constant speed: weave left and right, and turn back when outside bounds."""
    lo, hi = np.asarray(bounds, float)

    def acceleration(time, position, velocity):
        left = np.array([-velocity[1], velocity[0]])
        if np.any((position < lo) | (position > hi)):
            return turn_rate * np.sign(left @ ((lo + hi) / 2 - position)) * left
        return turn_rate * np.sign(np.sin(2 * np.pi * time / period)) * left

    return acceleration


class Simulation:
    def __init__(self, targets: list[Target], seed: int = 0, flaws: Flaws = Flaws()):
        self.targets = targets
        self.flaws = flaws
        self._real: dict[Sensor, tuple[Sensor, np.ndarray, int]] = {}  # the true sensor, its bias, its number
        self._flaw_rng = np.random.default_rng([seed, 1])
        self._seed = seed
        self.rng = np.random.default_rng(seed)
        self.time = 0.0

    @property
    def active(self) -> list[Target]:
        return [t for t in self.targets if t.start <= self.time <= t.end]

    def advance(self, dt: float) -> None:
        for t in self.active:
            if t.acceleration is not None:
                t.velocity = t.velocity + t.acceleration(self.time, t.position, t.velocity) * dt
            t.position = t.position + t.velocity * dt
        self.time += dt

    def scan(self, sensor: Sensor) -> np.ndarray:
        """Noisy detections of visible targets plus false alarms, in random order."""
        real, bias, number = self._reality(sensor)
        if any(number == i and start <= self.time < end for i, start, end in self.flaws.outages):
            return np.empty((0, len(real.sigmas)))
        # Each scan has random numbers of its own, so the targets move the same way whatever the tracker does.
        rng = np.random.default_rng([self._seed, 2, number, round(self.time * 1000)])
        lo, hi = real.view_bounds()
        clutter = rng.uniform(lo, hi, (rng.poisson(real.false_alarms), len(lo)))
        rows = [clutter[real.possible(clutter)] + bias]
        if self.active:
            X = np.array([np.r_[t.position, t.velocity] for t in self.active])
            chance = real.detection_probability(X)
            if self.flaws.low:
                near = X[:, 2] < LOW
                walls = getattr(real, "obstacles", None)
                if walls is not None:
                    gaps = X[:, None, :3] - X[:, None, :3].clip(walls.lo, walls.hi)
                    near |= (np.linalg.norm(gaps, axis=2) < LOW).any(axis=1)
                chance = chance * np.where(near, 1 - self.flaws.low, 1)
            Z = real.measure(X[rng.random(len(X)) < chance])
            if self.flaws.merge:
                Z = self._merge(Z, real)
            noise = rng.normal(0, real.sigmas, Z.shape)
            if self.flaws.glint:
                noise[rng.random(len(Z)) < self.flaws.glint] *= GLINT_FACTOR
            rows.append(Z + noise + bias)
        return rng.permutation(np.concatenate(rows))

    def _reality(self, sensor: Sensor) -> tuple[Sensor, np.ndarray, int]:
        """The sensor as it really is. The tracker may adjust its own idea of it without changing this."""
        if sensor not in self._real:
            real = copy.copy(sensor)
            real.pd = self.flaws.pd or sensor.pd
            real.false_alarms = sensor.false_alarms if self.flaws.false_alarms is None else self.flaws.false_alarms
            bias = self._flaw_rng.normal(0, self.flaws.bias, len(sensor.sigmas)) * sensor.sigmas
            self._real[sensor] = real, bias, len(self._real)
        real, bias, number = self._real[sensor]
        if hasattr(sensor, "pointing"):
            angles = len(sensor.pointing)
            real.position, real.pointing = sensor.position, sensor.pointing - bias[-angles:]
        return real, bias, number

    def _merge(self, Z: np.ndarray, sensor: Sensor) -> np.ndarray:
        """Average the detections that the sensor cannot tell apart."""
        left, merged = list(range(len(Z))), []
        while left:
            group, queue = [], [left.pop(0)]
            while queue:
                i = queue.pop()
                group.append(i)
                close = [j for j in left if np.all(
                    np.abs(sensor.residual(Z[j], Z[i])) < self.flaws.merge * sensor.sigmas)]
                left = [j for j in left if j not in close]
                queue += close
            merged.append(Z[group[0]] + np.mean([sensor.residual(Z[j], Z[group[0]]) for j in group], axis=0))
        return np.array(merged).reshape(-1, Z.shape[1])
