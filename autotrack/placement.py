"""Decides where the dishes stand, from the map alone."""

import numpy as np

from .obstacles import Obstacles

SPACING = 50.0  # metres between possible sites along the edge of the city
APART = 200.0  # metres that the dishes keep between each other
GRID = 30.0  # metres between the places in the air that the dishes should see
WORTH = np.array([1.0, 0.3, 0.05])  # of seeing a place that no, one or several other dishes see already


def place_dishes(count: int, buildings: Obstacles, size: float, height: float, flight_box) -> np.ndarray:
    """(count, 2): sites on the edge of the square city that leave as little of the flight box unseen as possible.

    Picks one site after the other. A second view of the same place still counts a little, because it is more
    precise and helps when the first dish looks elsewhere.
    """
    axes = [np.arange(lo + GRID / 2, hi, GRID) for lo, hi in np.transpose(flight_box)]
    air = np.stack(np.meshgrid(*axes), axis=-1).reshape(-1, 3)
    air = air[~buildings.contains(air)]
    along = np.arange(0, size, SPACING)
    start, end = np.zeros_like(along), np.full_like(along, size)
    edge = np.concatenate([np.c_[along, start], np.c_[end, along], np.c_[size - along, end], np.c_[start, size - along]])
    sees = np.array([buildings.clear(np.r_[site, height], air) for site in edge])
    seen_by, chosen, apart = np.zeros(len(air), int), [], np.full(len(edge), APART)
    for _ in range(count):
        # With few buildings many sites are equally good. Then the dishes spread out.
        gain = sees @ WORTH[np.minimum(seen_by, 2)] + 1e-6 * apart
        best = np.argmax(np.where(apart >= APART, gain, -1))
        chosen.append(best)
        seen_by += sees[best]
        apart = np.linalg.norm(edge[:, None] - edge[chosen], axis=2).min(axis=1)
    return edge[chosen]
