"""Scores a run against ground truth."""

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import chi2


class Metrics:
    def __init__(self, match_distance: float):
        self.match_distance = match_distance
        self.errors: list[float] = []
        self.inside: list[bool] = []
        self.truths = self.missed = self.false = self.id_switches = 0
        self._last_id: dict[int, int] = {}
        self._together: dict[tuple[int, int], int] = {}  # steps that a truth id and a track id were close

    def add(self, truth: dict[int, np.ndarray], tracks: dict[int, np.ndarray],
            covs: dict[int, np.ndarray] | None = None) -> dict[int, int]:
        """Add one time step, given positions by id. Returns the matching track id for each truth id.

        With position covariances by track id, it also checks whether the stated uncertainty is honest.
        """
        t_ids, k_ids = list(truth), list(tracks)
        matched = {}
        if t_ids and k_ids:
            a, b = np.array(list(truth.values())), np.array(list(tracks.values()))
            dist = np.linalg.norm(a[:, None] - b[None], axis=2)
            for i, j in np.argwhere(dist < self.match_distance):
                pair = t_ids[i], k_ids[j]
                self._together[pair] = self._together.get(pair, 0) + 1
            for i, j in zip(*linear_sum_assignment(np.minimum(dist, self.match_distance))):
                if dist[i, j] >= self.match_distance:
                    continue
                matched[t_ids[i]] = k_ids[j]
                self.errors.append(float(dist[i, j]))
                self.id_switches += self._last_id.get(t_ids[i], k_ids[j]) != k_ids[j]
                self._last_id[t_ids[i]] = k_ids[j]
                if covs is not None:
                    off = a[i] - b[j]
                    self.inside.append(off @ np.linalg.solve(covs[k_ids[j]], off) < chi2.ppf(0.95, len(off)))
        self.truths += len(t_ids)
        self.missed += len(t_ids) - len(matched)
        self.false += len(k_ids) - len(matched)
        return matched

    def _identity(self) -> float:
        """IDF1: how much of the time each target is followed by the one track that belongs to it."""
        if not self._together:
            return 0.0
        truths, tracks = (sorted({pair[k] for pair in self._together}) for k in (0, 1))
        table = np.zeros((len(truths), len(tracks)))
        for (t, k), steps in self._together.items():
            table[truths.index(t), tracks.index(k)] = steps
        right = table[linear_sum_assignment(table, maximize=True)].sum()
        found = self.truths - self.missed + self.false
        return float(2 * right / (self.truths + found))

    def summary(self) -> dict[str, float]:
        """
        error: the overall score in metres (GOSPA). The position error per target, where a missed
          target and a false track each cost half the match distance.
        identity: 1 means that every target kept its one id all the time.
        honest: how often the target is inside the 95% region that the tracker states. Ideal is 0.95.
        """
        n = max(self.truths, 1)
        return {
            "error": (sum(self.errors) + self.match_distance / 2 * (self.missed + self.false)) / n,
            "coverage": 1 - self.missed / n,
            "false_rate": self.false / n,
            "rmse": float(np.sqrt(np.mean(np.square(self.errors)))) if self.errors else float("nan"),
            "id_switches": self.id_switches,
            "identity": self._identity(),
        } | ({"honest": float(np.mean(self.inside))} if self.inside else {})
