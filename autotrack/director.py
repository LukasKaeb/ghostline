"""Decides where each steerable sensor looks next.

Every possible aim is valued as (information gained on known tracks) + (chance of finding new
targets), divided by the time it takes to get there. Searching and tracking therefore trade off
by themselves and need no mode switch. A track that is probably a false alarm counts for little,
or the sensors would spend their time on those.
"""

from collections.abc import Callable, Sequence

import numpy as np

from .filter import posterior_cov, project, samples
from .sensors import Sensor
from .tracker import Track, Tracker


class Director:
    """
    bounds: (2, dims) box to search.
    expected_targets: how many undiscovered targets to assume at the start.
    arrival_rate: expected new targets per second over the whole box.
    search_weight: value of finding a target, in the same unit (nats) as information on a track.
    priority: optional weight per track, for example to favour one region or class.
    lookahead: seconds to look ahead of a track that has gone out of sight.
    """

    def __init__(
        self, bounds, expected_targets: float = 5.0, arrival_rate: float = 0.05,
        search_weight: float = 10.0, priority: Callable[[Track], float] = lambda track: 1.0,
        cells: int = 20, aims: int = 6, lookahead: float = 0.0,
    ):
        self.bounds = np.asarray(bounds, float)
        self.search_weight = search_weight
        self.priority = priority
        self.arrival_rate = arrival_rate
        self.lookahead = lookahead
        self.cells = self._grid(cells)
        self.aims = self._grid(aims)
        self.undiscovered = np.full(len(self.cells), expected_targets / len(self.cells))

    def _grid(self, n: int) -> np.ndarray:
        """Centres of n cells per axis."""
        axes = [lo + (hi - lo) * (np.arange(n) + 0.5) / n for lo, hi in self.bounds.T]
        return np.stack(np.meshgrid(*axes), axis=-1).reshape(-1, len(axes))

    def aim(self, tracker: Tracker, sensors: Sequence[Sensor], dt: float) -> None:
        """Turn the sensors for a scan dt seconds after the tracker's current time."""
        self.undiscovered += self.arrival_rate * dt / len(self.undiscovered)
        tracks = tracker.tracks
        dims = len(self.bounds.T)
        size = (tracker.motion.order + 1) * dims
        states = [t.motion.advance(t.belief, dt).moments() for t in tracks]
        x = np.array([s[0] for s in states]).reshape(-1, size)
        P = np.array([s[1] for s in states]).reshape(-1, size, size)
        weights = np.array([self.priority(t) for t in tracks])
        exists = np.array([t.existence for t in tracks])
        points = np.concatenate([self.aims, x[:, :dims]])
        if self.lookahead:
            # Give a dish time to slew to the far side of the obstruction before contact resumes.
            missing = np.array([t.confirmed and t.last_seen < tracker.time for t in tracks], bool)
            ahead = self.lookahead * x[missing, dims:2 * dims]
            points = np.concatenate([points, x[missing, :dims] + ahead])
        cells = np.pad(self.cells, ((0, 0), (0, size - dims)))

        # Fixed sensors go first, because their view is known. Each later sensor plans around
        # what the earlier ones are about to see.
        for sensor in sorted(sensors, key=lambda s: s.steerable):
            after = posterior_cov(P, *project(x, P, sensor)[1:])
            # One batch holds the possible states of every track, then the search cells. To compare
            # aims, a quarter of the usual samples is enough.
            clouds = samples(x, P)[:, ::4]
            n = clouds.shape[1]
            batch = np.concatenate([clouds.reshape(-1, size), cells])
            if sensor.steerable:
                gain = weights * exists * (np.linalg.slogdet(P)[1] - np.linalg.slogdet(after)[1]) / 2
                # Finding out whether a track is real is worth as much as finding a target in a cell.
                gain += self.search_weight * exists * (1 - exists)
                worth = np.concatenate([np.repeat(gain / n, n), self.search_weight * self.undiscovered])
                pointings = sensor.pointing_to(points)
                search = batch
                if self.lookahead and missing.any():
                    # Aim for the next opening with half the samples. Score the actual scan at its own time.
                    search = batch.copy()
                    estimates = search[:n * len(x)].reshape(clouds.shape)
                    estimates[missing, ::2, :dims] += ahead[:, None]
                value = sensor.detection_probability(search, pointings) @ worth
                value /= np.maximum(sensor.slew_time(pointings), dt)
                if value.max() > 0:
                    sensor.slew(pointings[value.argmax()], dt)

            track_pd, cell_pd = np.split(sensor.detection_probability(batch), [n * len(x)])
            self.undiscovered *= 1 - cell_pd
            track_pd = track_pd.reshape(-1, n).mean(axis=1)
            P = np.where(track_pd[:, None, None] > sensor.pd / 2, after, P)
