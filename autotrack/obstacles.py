"""Solid boxes that block the line of sight."""

import numpy as np


class Obstacles:
    def __init__(self, lo, hi):
        """lo, hi: opposite corners of each box, both (n, 3)."""
        self.lo = np.asarray(lo, float).reshape(-1, 3)
        self.hi = np.asarray(hi, float).reshape(-1, 3)

    def inflated(self, margin: float) -> "Obstacles":
        return Obstacles(self.lo - margin, self.hi + margin)

    def contains(self, points) -> np.ndarray:
        p = np.asarray(points, float)[:, None]
        return np.any(np.all((p >= self.lo) & (p <= self.hi), axis=2), axis=1)

    def hits(self, origin, points) -> np.ndarray:
        """(points, boxes): how far along the way from origin to each point it enters each box.

        0 is at the origin and 1 at the point. The result is inf where the way misses the box.
        """
        d = np.asarray(points, float) - origin
        inverse = 1 / np.where(np.abs(d) < 1e-9, 1e-9, d)
        enter, leave = np.zeros((len(d), len(self.lo))), np.full((len(d), len(self.lo)), np.inf)
        for axis in range(3):
            a = np.multiply.outer(inverse[:, axis], self.lo[:, axis] - origin[axis])
            b = np.multiply.outer(inverse[:, axis], self.hi[:, axis] - origin[axis])
            enter = np.maximum(enter, np.minimum(a, b))
            leave = np.minimum(leave, np.maximum(a, b))
        return np.where((enter <= leave) & (enter <= 1), enter, np.inf)

    def first_hit(self, origin, points) -> np.ndarray:
        """Like `hits`, but only the nearest box counts."""
        return self.hits(origin, points).min(axis=1, initial=np.inf)

    def clear(self, origin, points) -> np.ndarray:
        """Whether each point can be seen from the origin."""
        return np.isinf(self.first_hit(origin, points))
