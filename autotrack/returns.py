"""Where a drone may turn up again after it was out of sight, learned from simulated flights."""

from functools import cache
from pathlib import Path

import numpy as np
from scipy.special import expit, log_softmax, logsumexp

from .obstacles import Obstacles

LONGEST = 19.0  # seconds out of sight that the network was trained for
FAST = 22.0  # m/s. The motion model already suits slower drones
_SIDE = np.linspace(-200, 200, 17)  # metres ahead and to the left
_GRID = np.stack(np.meshgrid(_SIDE, _SIDE, indexing="ij"), axis=-1).reshape(-1, 2)
_LOWER = np.tril_indices(6)
_DIAGONAL = _LOWER[0] == _LOWER[1]


def to_heading(velocities: np.ndarray) -> np.ndarray:
    """Per row the rotation of a state into axes along the flight, to its left, and up."""
    c, s = (velocities[:, :2] / np.linalg.norm(velocities[:, :2], axis=1, keepdims=True).clip(1e-3)).T
    turn = np.zeros((len(velocities), 6, 6))
    for k in (0, 3):
        turn[:, k, k], turn[:, k, k + 1], turn[:, k + 1, k], turn[:, k + 1, k + 1] = c, s, -s, c
        turn[:, k + 2, k + 2] = 1
    return turn


def outlook(
    states: np.ndarray, variances: np.ndarray, top_speeds: np.ndarray, gaps: np.ndarray, buildings: Obstacles, box: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """What the network sees, per row: which places around the last sighting are blocked, and plain numbers."""
    turn = to_heading(states[:, 3:])[:, :2, :2]
    places = (_GRID @ turn + states[:, None, :2])[:, :, None]
    z = states[:, None, None, 2]
    inside = (buildings.lo[:, 2] <= z.clip(0)) & (z < buildings.hi[:, 2])
    for axis in (0, 1):
        inside = inside & (places[..., axis] >= buildings.lo[:, axis]) & (places[..., axis] <= buildings.hi[:, axis])
    outside = ((places[:, :, 0] < box[0, :2]) | (places[:, :, 0] > box[1, :2])).any(axis=-1)
    speed = np.linalg.norm(states[:, 3:5], axis=1)
    top = np.maximum(top_speeds, np.linalg.norm(states[:, 3:], axis=1))
    middle = (turn @ (box[:, :2].mean(axis=0) - states[:, :2])[..., None])[..., 0]
    sigmas = np.sqrt(np.c_[variances[:, :2].mean(axis=1), variances[:, 2], variances[:, 3:5].mean(axis=1), variances[:, 5]])
    numbers = np.c_[
        middle[:, 1] / 400, middle[:, 0] / 400, speed / 25, states[:, 5] / 5, sigmas / 5, top / 30, (speed - top) / 15,
        gaps / 10, np.log(gaps), (states[:, 2] - 100) / 60, np.full(len(states), (box[1, 2] - 100) / 100)]
    return inside.any(axis=-1) | outside, numbers.astype(np.float32)


def scales(gaps: np.ndarray) -> np.ndarray:
    """Roughly how far each part of the state changes in that time. The network works in these units."""
    far, one = 6 + 9 * gaps, np.ones_like(gaps)
    return np.stack((far, far, 3 + 2 * gaps, 12 * one, 12 * one, 2 * one), axis=-1)


@cache
def _weights() -> dict[str, np.ndarray]:
    with np.load(Path(__file__).with_name("returns.npz")) as archive:
        return {name: archive[name].astype(np.float32) for name in archive.files}


class Returns:
    def __init__(self, buildings: Obstacles, box: np.ndarray):
        """buildings, box: the same map that the tracker has, and the area in which drones fly."""
        self.buildings, self.box = buildings, np.asarray(box, float)

    def log_density(
        self, start: np.ndarray, spread: np.ndarray, top_speed: float, gap: float, x: np.ndarray, P: np.ndarray,
    ) -> float:
        """How likely a drone last seen in state `start` is in state x after `gap` seconds. Both are estimates with a covariance."""
        w = _weights()

        def layer(name, value):
            return value @ w[f"{name}.weight"].T + w[f"{name}.bias"]

        def bend(value):
            return value * expit(value)

        blocked, numbers = outlook(
            start[None], np.diag(spread)[None], np.array([top_speed]), np.array([gap]), self.buildings, self.box)
        h = bend(layer("join", np.concatenate((bend(layer("map", blocked[0])), bend(layer("numbers", numbers[0]))))))
        raw = layer("out", h + bend(layer("deep", h))).reshape(-1, 28).astype(float)

        unit, turn = scales(np.array(gap)), to_heading(start[None, 3:])[0]
        root = np.zeros((len(raw), 6, 6))
        root[:, *_LOWER] = np.where(_DIAGONAL, np.exp(raw[:, 7:].clip(-4, 2) - 0.5), raw[:, 7:])
        root *= unit[:, None]
        S = root @ root.mT + turn @ P @ turn.T
        moved = x - np.r_[start[:3], np.zeros(3)]
        off = turn @ moved - raw[:, 1:7] * unit
        d2 = np.sum(off * np.linalg.solve(S, off[..., None])[..., 0], axis=-1)
        return float(logsumexp(log_softmax(raw[:, 0]) - (np.linalg.slogdet(2 * np.pi * S)[1] + d2) / 2))
