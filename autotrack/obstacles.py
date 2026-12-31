"""Solid boxes that block the line of sight."""

import numpy as np


class Obstacles:
    def __init__(self, lo, hi):
        """lo, hi: opposite corners of each box, both (n, 3)."""
        self._bearings = {}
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

    def index(self, origin) -> None:
        """For a stationary observer only the boxes in the ray's bearing can block it."""
        count = 512
        az = (np.arange(count) + 0.5) * (2 * np.pi / count)
        centres = (self.lo + self.hi)[:, :2] / 2 - origin[:2]
        size = np.linalg.norm((self.hi - self.lo)[:, :2] / 2, axis=1)
        distance = np.linalg.norm(centres, axis=1)
        bearing = np.arctan2(centres[:, 1], centres[:, 0])
        half = np.arcsin(np.minimum(size / distance.clip(1e-9), 1))
        spans = np.cos(az[:, None] - bearing) >= np.cos(half + np.pi / count)
        spans[:, distance <= size] = True
        # Pad shorter rows with box zero. Extra boxes only cost an intersection test.
        rows, boxes = np.nonzero(spans)
        n = spans.sum(axis=1)
        indices = np.zeros((count, n.max()), int)
        indices[rows, np.arange(len(rows)) - (n.cumsum() - n)[rows]] = boxes
        self._bearings[tuple(origin)] = np.hstack((self.lo - origin, self.hi - origin)).T[:, indices]

    def clear(self, origin, points) -> np.ndarray:
        """Whether each point can be seen from the origin."""
        edges = self._bearings.get(tuple(origin))
        if edges is None:
            return np.isinf(self.first_hit(origin, points))
        d = np.asarray(points, float) - origin
        az = np.arctan2(d[:, 1], d[:, 0]) / (2 * np.pi)
        row = np.floor(az * edges.shape[1]).astype(int)
        inverse = 1 / np.where(np.abs(d) < 1e-9, 1e-9, d)
        enter, leave = 0.0, 1.0
        for axis in range(3):
            a = edges[axis, row] * inverse[:, axis, None]
            b = edges[axis + 3, row] * inverse[:, axis, None]
            enter = np.maximum(enter, np.minimum(a, b))
            leave = np.minimum(leave, np.maximum(a, b))
        return ~(enter <= leave).any(axis=1)
