"""Motion models and cubature Kalman filter.

A state is [position, velocity, (acceleration)], each block `dims` long. The cubature filter
pushes sample points through the sensor model, so sensors never need to supply a Jacobian.
"""

from dataclasses import dataclass, replace
from functools import cache, lru_cache
from math import factorial
from typing import NamedTuple

import numpy as np


class Belief(NamedTuple):
    """What is known about a target: one estimate for each way (mode) in which it may be moving.

    With a single motion model there is one mode.
    """

    weights: np.ndarray  # (modes,): how likely each one is
    x: np.ndarray  # (modes, n)
    P: np.ndarray  # (modes, n, n)

    def moments(self) -> tuple[np.ndarray, np.ndarray]:
        """Overall mean and covariance."""
        x = self.weights @ self.x
        off = self.x - x
        return x, np.tensordot(self.weights, self.P, 1) + off.T @ (off * self.weights[:, None])


@dataclass(frozen=True)
class Kinematic:
    """Constant velocity (order=1) or constant acceleration (order=2) with random disturbance.

    `agility` is the disturbance strength: over dt seconds the highest derivative drifts by about
    agility * sqrt(dt). Raise it for targets that manoeuvre harder.
    `prior_sigmas` is the spread of each derivative for a target that was only just detected.
    Each of these can also be a tuple with one value per axis, for example if targets climb slowly.
    """

    dims: int = 2
    agility: float | tuple[float, ...] = 3.0
    prior_sigmas: tuple[float | tuple[float, ...], ...] = (20.0,)

    @property
    def order(self) -> int:
        return len(self.prior_sigmas)

    def predict(self, x: np.ndarray, P: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
        F, Q = self._transition(dt)
        return x @ F.T, F @ P @ F.T + Q

    @lru_cache(maxsize=256)  # many tracks need the same one
    def _transition(self, dt: float) -> tuple[np.ndarray, np.ndarray]:
        f, q = self._one_axis(dt)
        return np.kron(f, np.eye(self.dims)), np.kron(q, np.diag(self._per_axis(self.agility) ** 2))

    def _one_axis(self, dt: float) -> tuple[np.ndarray, np.ndarray]:
        """Transition matrix and disturbance covariance (for agility 1) of the motion along one axis."""
        m = self.order
        f = np.zeros((m + 1, m + 1))
        q = np.zeros((m + 1, m + 1))
        for i in range(m + 1):
            for j in range(m + 1):
                if j >= i:
                    f[i, j] = dt ** (j - i) / factorial(j - i)
                p = 2 * m + 1 - i - j
                q[i, j] = dt**p / (p * factorial(m - i) * factorial(m - j))
        return f, q

    def _per_axis(self, value) -> np.ndarray:
        return np.broadcast_to(np.asarray(value, float), self.dims)

    def initial(self, position: np.ndarray, cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        d = self.dims
        x = np.zeros(d * (self.order + 1))
        x[:d] = position
        P = np.diag(np.concatenate([self._per_axis(s) for s in (0.0, *self.prior_sigmas)]) ** 2)
        P[:d, :d] = cov
        return x, P

    def start(self, position: np.ndarray, cov: np.ndarray) -> Belief:
        """The belief about a target that was only just detected."""
        x, P = self.initial(position, cov)
        return Belief(np.ones(1), x[None], P[None])

    def advance(self, belief: Belief, dt: float) -> Belief:
        """The belief dt seconds later."""
        return Belief(belief.weights, *self.predict(belief.x, belief.P, dt))

    def at_speed(self, speed: float) -> "Kinematic":
        """The model for a target that flies at this speed."""
        return self


@dataclass(frozen=True)
class Wandering(Kinematic):
    """Like constant velocity, but the target forgets its velocity over `memory` seconds.

    Its speed therefore stays bounded, at about agility * sqrt(memory / 2) per axis. That suits
    targets that turn often and may go unseen for long, where constant velocity would run away.
    """

    memory: float = 8.0

    def _one_axis(self, dt):
        if self.order != 1:
            raise ValueError("Wandering needs exactly one prior sigma, the typical speed")
        m, keep = self.memory, np.exp(-dt / self.memory)
        f = np.array([[1, m * (1 - keep)], [0, keep]])
        both = m**2 / 2 * (1 - keep) ** 2
        q = np.array([
            [m**2 * (dt - 2 * m * (1 - keep) + m / 2 * (1 - keep**2)), both], [both, m / 2 * (1 - keep**2)]])
        return f, q

    def at_speed(self, speed: float) -> "Wandering":
        """A turn changes the velocity of a fast target more. Slow ones may speed up, so they keep the usual model."""
        factor = max(1.0, round(speed / np.linalg.norm(self._per_axis(self.prior_sigmas[0])), 1))
        return replace(self, agility=tuple(factor * self._per_axis(self.agility)))


@dataclass(frozen=True)
class Switching:
    """For targets that mostly keep their course and change it now and then.

    Both models run side by side (an interacting multiple model filter). The detections show which
    one holds, so tracks are smooth in straight flight and still follow a turn.
    `times` says for how many seconds a target typically does the one before it does the other.
    """

    straight: Kinematic
    turning: Kinematic
    times: tuple[float, float] = (20.0, 4.0)

    @property
    def dims(self) -> int:
        return self.straight.dims

    @property
    def order(self) -> int:
        return self.straight.order

    @property
    def prior_sigmas(self) -> tuple:
        return self.straight.prior_sigmas

    @property
    def _shares(self) -> np.ndarray:
        """Of the time that a target spends in each mode."""
        return np.array(self.times) / sum(self.times)

    def at_speed(self, speed: float) -> "Switching":
        return replace(self, straight=self.straight.at_speed(speed), turning=self.turning.at_speed(speed))

    def start(self, position: np.ndarray, cov: np.ndarray) -> Belief:
        x, P = zip(self.straight.initial(position, cov), self.turning.initial(position, cov))
        return Belief(self._shares, np.array(x), np.array(P))

    def advance(self, belief: Belief, dt: float) -> Belief:
        stay = np.exp(-dt * sum(1 / t for t in self.times))
        joint = belief.weights[:, None] * (stay * np.eye(2) + (1 - stay) * self._shares)  # (mode before, mode after)
        weights = joint.sum(axis=0)
        x, P = zip(*(
            model.predict(*Belief(origins, belief.x, belief.P).moments(), dt)
            for model, origins in zip((self.straight, self.turning), (joint / weights).T)))
        return Belief(weights, np.array(x), np.array(P))


SAMPLES = 128


@cache
def _standard_samples(n: int) -> np.ndarray:
    """A fixed cloud of points with exactly zero mean and unit covariance."""
    half = np.random.default_rng(0).normal(size=(SAMPLES // 2, n))
    cloud = np.concatenate([half, -half])
    return cloud @ np.linalg.inv(np.linalg.cholesky(cloud.T @ cloud / len(cloud))).T


# The functions below also accept stacks of estimates: x of shape (..., n) with P of shape (..., n, n).


def samples(x: np.ndarray, P: np.ndarray) -> np.ndarray:
    """(..., SAMPLES, n) states spread like the estimate. Always the same pattern, so runs are repeatable."""
    return x[..., None, :] + _standard_samples(x.shape[-1]) @ np.linalg.cholesky(P).mT


def reweigh(belief: Belief, X: np.ndarray, weights: np.ndarray) -> Belief:
    """The belief after giving each of its samples X (modes, SAMPLES, n) a weight (modes, SAMPLES)."""
    modes = belief.weights * weights.mean(axis=1)
    w = (weights / weights.sum(axis=1, keepdims=True))[..., None]
    x = np.sum(w * X, axis=1)
    off = X - x[:, None]
    return Belief(modes / modes.sum(), x, off.mT @ (off * w))


def mix(weights: np.ndarray, beliefs: list[Belief]) -> Belief:
    """The belief when it is unclear which of several holds. Each mode keeps an estimate of its own."""
    w = weights[:, None] * np.array([b.weights for b in beliefs])  # (beliefs, modes)
    x, P = np.array([b.x for b in beliefs]), np.array([b.P for b in beliefs])
    modes = w.sum(axis=0)
    share = (w / modes)[..., None]
    mean = np.sum(share * x, axis=0)
    off = (x - mean)[..., None]
    return Belief(modes / modes.sum(), mean, np.sum(share[..., None] * (P + off @ off.mT), axis=0))


def cubature_points(x: np.ndarray, P: np.ndarray) -> np.ndarray:
    """2n equally weighted points with mean x and covariance P."""
    offsets = np.sqrt(x.shape[-1]) * np.linalg.cholesky(P).mT
    return x[..., None, :] + np.concatenate([offsets, -offsets], axis=-2)


def project(x: np.ndarray, P: np.ndarray, sensor) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predicted measurement, its covariance S, and the state/measurement cross-covariance."""
    n, k = x.shape[-1], len(sensor.sigmas)
    X = cubature_points(x, P)
    centre = sensor.measure(x.reshape(-1, n)).reshape(*x.shape[:-1], 1, k)
    # Averaging offsets from the centre, not raw values, keeps angles correct across +-pi.
    D = sensor.residual(sensor.measure(X.reshape(-1, n)).reshape(*X.shape[:-1], k), centre)
    mean = D.mean(axis=-2, keepdims=True)
    D = D - mean
    return (centre + mean)[..., 0, :], D.mT @ D / (2 * n) + sensor.R, (X - x[..., None, :]).mT @ D / (2 * n)


def posterior_cov(P: np.ndarray, S: np.ndarray, C: np.ndarray) -> np.ndarray:
    P = P - C @ np.linalg.solve(S, C.mT)
    return (P + P.mT) / 2


def correct(belief: Belief, residual: np.ndarray, S: np.ndarray, C: np.ndarray) -> Belief:
    """Update every mode, and believe more in those that predicted the measurement well.

    residual (modes, k): how far the measurement is from the prediction. S, C: see `project`.
    """
    correction = np.linalg.solve(S, residual[..., None])
    fit = np.log(belief.weights) - (np.sum(residual * correction[..., 0], axis=1) + np.linalg.slogdet(S)[1]) / 2
    weights = np.exp(fit - fit.max())
    return Belief(weights / weights.sum(), belief.x + (C @ correction)[..., 0], posterior_cov(belief.P, S, C))
