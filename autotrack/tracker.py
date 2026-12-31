"""Multi-target tracker: data association and track lifecycle."""

from dataclasses import dataclass, field
from functools import cache

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import expit, gamma
from scipy.stats import chi2

from .association import explain, unresolved_groups
from .calibration import Calibration
from .filter import Belief, Kinematic, Switching, correct, mix, project, reweigh, samples
from .returns import FAST, LONGEST, Returns
from .sensors import Sensor

_quantile = cache(chi2.ppf)  # slow, and always asked for the same few values
NEW = 0.05  # how many unexplained detections are new targets, before anything else is known
SURE = 2.0  # log odds, almost 90%: a new id is a smaller mistake than the id of another target
PATHS = 256  # that a lost target may have taken
MAX_MISSED = 1000  # scans to remember for each track; beyond that, every other one has to do
FORGET = 5.0  # times lost_sigma: by then almost any new target would fit


@dataclass(eq=False)
class Track:
    id: int
    belief: Belief
    motion: Kinematic | Switching  # suits its top speed
    last_seen: float
    top_speed: float = 0.0  # so far
    score: float = 0.0  # log-odds that this is a real target and not false alarms
    hits: int = 1
    confirmed: bool = False
    seen_by: dict[Sensor, float] = field(default_factory=dict)  # time of the last detection by each sensor
    born: float = 0.0
    birth_density: float = 0.0  # how likely a new target was to turn up just there, per unit of position
    observed: Belief | None = None  # the estimate when it was last seen
    trust: float = 0.0  # the existence at that time
    missed: list[tuple[float, Sensor]] = field(default_factory=list)  # the scans since then: time, and the view it had

    @property
    def x(self) -> np.ndarray:
        return self.belief.moments()[0]

    @property
    def P(self) -> np.ndarray:
        return self.belief.moments()[1]

    @property
    def position(self) -> np.ndarray:
        return self.x[: self.motion.dims]

    @property
    def velocity(self) -> np.ndarray:
        return self.x[self.motion.dims : 2 * self.motion.dims]

    @property
    def existence(self) -> float:
        """Probability that this is a real target."""
        return float(expit(self.score + np.log(NEW)))

    @property
    def position_sigma(self) -> float:
        """Standard deviation along the most uncertain direction."""
        return float(np.sqrt(np.linalg.eigvalsh(self.P[: self.motion.dims, : self.motion.dims])[-1]))


class Tracker:
    """Feed it one sensor scan at a time, in time order. Read `confirmed` for the result.

    lost_sigma: stop reporting a track once its position is less certain than this. It is still
      remembered for a while, so that the target gets its old id back when it turns up again.
    A scan counts against a track only as far as the sensor should have seen it, so looking
    elsewhere or at an obstacle does not kill tracks. An empty view also says where the target is
    not: a track that should have come out from behind a building is moved back behind it.
    After a long time out of view a target could be in many places, and false alarms among them. One
    detection is then not enough: it starts a new track. Once that is confirmed, it gets the id of the
    lost target, if it is much more likely that this one came here unseen than that a new one turned up.
    returns: knows from experience where fast hidden targets turn up again. Otherwise the motion model decides.
    paths, max_missed: how many paths and past scans to consider when checking a possible return.
    """

    def __init__(
        self, motion: Kinematic | Switching, lost_sigma: float, confirm_score: float = 9.0, confirm_hits: int = 3,
        delete_score: float = -3.0, max_score: float = 12.0, gate_probability: float = 0.999, coast_time: float = 1.0,
        returns: Returns | None = None, paths: int = PATHS, max_missed: int = MAX_MISSED,
    ):
        self.motion = motion
        self.lost_sigma = lost_sigma
        self.confirm_score = confirm_score
        self.confirm_hits = confirm_hits
        self.delete_score = delete_score
        self.max_score = max_score
        self.gate_probability = gate_probability
        self.coast_time = coast_time
        self.returns = returns
        self.paths, self.max_missed = paths, max_missed
        self.calibration = Calibration(float(np.max(motion.prior_sigmas[0])))
        self.tracks: list[Track] = []
        self.time: float | None = None
        self._last_scan: dict[Sensor, float] = {}
        self._next_id = 1

    @property
    def confirmed(self) -> list[Track]:
        return [t for t in self.tracks if t.confirmed and t.position_sigma <= self.lost_sigma]

    def predict(self, time: float) -> None:
        """Advance all tracks to `time`."""
        if self.time is not None and time < self.time:
            raise ValueError(f"scan at t={time} is older than the tracker time t={self.time}")
        dt = 0.0 if self.time is None else time - self.time
        self.time = time
        if dt > 0:
            for t in self.tracks:
                t.belief = t.motion.advance(t.belief, dt)
            self.tracks = [
                t for t in self.tracks if t.position_sigma <= self.lost_sigma * (FORGET if t.confirmed else 1)]

    def update(self, time: float, sensor: Sensor, detections) -> None:
        """Process one scan. Pass an empty list if the sensor looked and saw nothing."""
        self.predict(time)
        dt, self._last_scan[sensor] = time - self._last_scan.get(sensor, time), time
        Z = np.asarray(detections, float).reshape(-1, len(sensor.sigmas))
        if not np.isfinite(Z).all():
            raise ValueError("detections contain NaN or infinity")
        self.calibration.align(time, sensor, Z)
        Z = Z - sensor.bias

        self._check(sensor, dt, silent=not len(Z))
        vague = [t for t in self.tracks if self._is_vague(t, sensor)]
        # An unconfirmed track that could be anywhere says no more than a new detection would.
        self.tracks = [t for t in self.tracks if t.confirmed or t not in vague]
        vague = [t for t in vague if t.confirmed]
        known = {t for t in self.tracks if t.confirmed}
        unexplained, looks, found = self._associate([t for t in self.tracks if t not in vague], sensor, Z)
        sensor.learn(looks * (1 - sensor.dead), found, unexplained.sum())
        free = np.flatnonzero(unexplained > 0.5)
        # A possible return is no evidence against that track. Decide the id only on confirmation.
        possible = self._claims(vague, sensor, Z, free)
        self._associate([t for t in vague if t not in possible.values()], sensor, Z[:0])

        unseen = [t for t in self.tracks if t in known and t.last_seen < time]
        # A camera may have seen one of them again, but cannot tell where it is.
        if unseen and not any(sensor.locate(Z[j]) is None for j in free):
            view = sensor.snapshot()
            for t in unseen:
                t.missed.append((time, view))
                if len(t.missed) > self.max_missed:
                    del t.missed[::2]
        self._take_over_ids(unseen, [t for t in self.tracks if t.confirmed and t not in known])
        self.tracks = [t for t in self.tracks if t.score > self.delete_score]
        for j in free:
            located = sensor.locate(Z[j])
            if located is not None:
                # Convert the density of new detections to one per unit of position.
                scale = np.sqrt(np.linalg.det(sensor.R) / np.linalg.det(located[1]))
                self.tracks.append(Track(
                    self._next_id, self.motion.start(*located), self.motion, time, born=time,
                    birth_density=NEW * sensor.clutter_density * scale))
                self._next_id += 1

    def _is_fresh(self, track: Track) -> bool:
        return self.time - track.last_seen <= self.coast_time

    def _check(self, sensor: Sensor, dt: float, silent: bool) -> None:
        """A sensor that is silent although it should see several targets has probably failed."""
        sensor.dead, before = 0.0, sensor.dead
        by_chance = np.exp(-sensor.false_alarms)
        fresh = [t for t in self.tracks if t.confirmed and self._is_fresh(t)]
        if silent and fresh:
            clouds = samples(*(np.array(a) for a in zip(*(t.belief.moments() for t in fresh))))
            pds = sensor.detection_probability(clouds.reshape(-1, clouds.shape[-1])).reshape(len(fresh), -1)
            by_chance *= np.prod(1 - pds.mean(axis=1))
        sensor.dead = before
        sensor.check(dt, silent, by_chance)

    def _is_vague(self, track: Track, sensor: Sensor) -> bool:
        """Unseen for a while, and spread so wide that false alarms are likely to fall inside."""
        if self._is_fresh(track):
            return False
        S = project(track.x, track.P, sensor)[1]
        k = len(S)
        volume = np.pi ** (k / 2) / gamma(k / 2 + 1) * np.sqrt(np.linalg.det(S) * self._gate(k) ** k)
        return volume * sensor.clutter_density > 0.005

    def _claims(self, vague: list[Track], sensor: Sensor, Z: np.ndarray, free: np.ndarray) -> dict[int, Track]:
        """For each unexplained detection, the vague track that fits it best, if any."""
        if not vague or not len(free):
            return {}
        fit = self._log_likelihood(vague, sensor, Z[free])
        return {j: vague[i] for j, i, best in zip(free, fit.argmax(axis=0), fit.max(axis=0)) if best > -np.inf}

    def _take_over_ids(self, unseen: list[Track], new: list[Track]) -> None:
        """Decide which lost targets the newly confirmed tracks continue, if any.

        scores: log odds that it is the same target and not a new one, beyond what it takes to be sure. The extra
          columns, all 0, stand for a new target.
        """
        d = self.motion.dims
        scores = np.zeros((len(new), len(unseen) + len(new)))
        for i, t in enumerate(new):
            x, P = t.belief.moments()
            prior = self.motion.start(x[:d], P[:d, :d]).moments()[1]
            born = np.log(t.birth_density) + self._fit(x[d:], P[d:, d:] + prior[d:, d:])
            for j, old in enumerate(unseen):
                motion = old.motion
                models = (motion.straight, motion.turning) if isinstance(motion, Switching) else (motion,)
                gap = self.time - old.last_seen
                if t.born - old.last_seen <= self.coast_time:
                    continue
                # It may have flown on or turned, so each model on its own has to explain the whole gap.
                start = old.observed.moments()
                ways = np.log(old.trust * motion.advance(old.observed, gap).weights)
                same = ways + [self._fit(x - mean, cov + P) for mean, cov in (m.predict(*start, gap) for m in models)]
                if self.returns and old.top_speed >= FAST and gap <= LONGEST:
                    # The network knows better how likely this return is. The models only say which way it flew.
                    learned = self.returns.log_density(*start, old.top_speed, gap, x, P)
                    same += np.log(old.trust) + learned - np.logaddexp.reduce(same)
                gone = np.log1p(-old.trust)  # it was no real target, and nothing was there to be seen
                if np.logaddexp.reduce(same) - gone - born <= SURE:
                    continue  # it is too far away, whatever the scans say
                # The scans missed the old target in any case. The question is whether they did on its way to here.
                to_here, anywhere = self._unseen(models, old, t.born, x, P)
                scores[i, j] = (
                    np.logaddexp.reduce(same + to_here) - np.logaddexp.reduce([*(ways + anywhere), gone]) - born - SURE)
        for i, j in zip(*linear_sum_assignment(scores, maximize=True)):
            if scores[i, j] > 0:
                new[i].id = unseen[j].id
                self.tracks.remove(unseen[j])

    def _unseen(self, models, old: Track, until: float, x: np.ndarray, P: np.ndarray) -> np.ndarray:
        """Log probability that all scans since the last sighting missed the target: (2, models).

        First for a target that is now at the state x with covariance P, then for one that may be anywhere.
        Follows many random paths. After each scan, those that it probably would have seen are replaced by
        copies of the others.
        """
        rng = np.random.default_rng(0)  # runs are repeatable
        (start, spread), now, n = old.observed.moments(), old.last_seen, len(x)
        X, total = np.tile(start, (2, len(models), self.paths, 1)), np.zeros((2, len(models)))
        for time, view in old.missed:
            if time >= until:
                break
            if time > now:
                for m, model in enumerate(models):
                    free, Q = model.predict(X[:, m], spread, time - now)
                    # What is still to come says how far the known end pulls the first paths.
                    F, rest = model.predict(np.eye(n), np.zeros((n, n)), self.time - time)  # F is transposed
                    C = Q @ F
                    gain = np.linalg.solve(F.T @ C + rest + P, C.T).T
                    free[0] += (x - free[0] @ F) @ gain.T
                    for k, cov in enumerate((Q - gain @ C.T, Q)):
                        values, axes = np.linalg.eigh(cov)
                        X[k, m] = free[k] + rng.normal(size=(self.paths, n)) * np.sqrt(values.clip(0)) @ axes.T
                now, spread = time, np.zeros((n, n))
            missed = 1 - view.detection_probability(X.reshape(-1, n)).reshape(X.shape[:-1])
            if missed.min() < 1:
                total += np.log(missed.mean(axis=-1))
                for run in np.ndindex(total.shape):
                    X[run] = X[run][rng.choice(self.paths, self.paths, p=missed[run] / missed[run].sum())]
        return total

    @staticmethod
    def _fit(off, S):
        d2 = np.sum(off * np.linalg.solve(S, off[..., None])[..., 0], axis=-1)
        return -(np.linalg.slogdet(2 * np.pi * S)[1] + d2) / 2

    def _gate(self, k: int) -> float:
        return _quantile(self.gate_probability, k)

    def _log_likelihood(self, tracks: list[Track], sensor: Sensor, Z: np.ndarray) -> np.ndarray:
        """(tracks, detections): how well each detection fits each track; -inf outside the gate."""
        weights, x, P = (np.array(a) for a in zip(*(t.belief for t in tracks)))
        z_pred, S, _ = project(x, P, sensor)  # (tracks, modes, ...)
        r = sensor.residual(Z, z_pred[..., None, :])
        d2 = np.sum(r * np.linalg.solve(S, r.mT).mT, axis=-1)
        fit = (np.log(weights) - np.linalg.slogdet(2 * np.pi * S)[1] / 2)[..., None] - d2 / 2
        return np.logaddexp.reduce(np.where(d2 <= self._gate(S.shape[-1]), fit, -np.inf), axis=1)

    def _associate(self, tracks: list[Track], sensor: Sensor, Z: np.ndarray) -> tuple[np.ndarray, float, float]:
        """Update the tracks with one scan.

        Returns how likely each detection shows none of them, how many targets were surely in view,
        and how many of those were detected.

        Close to each other, it is unclear which detection shows which target. So every track is
        corrected with all of them, each weighted by the probability that it shows this track.
        """
        if not tracks:
            return np.ones(len(Z)), 0.0, 0.0
        # Averaged over where the target might be, so it falls off smoothly at the edge of the view.
        beliefs = Belief(*(np.array(a) for a in zip(*(t.belief for t in tracks))))  # of (tracks, modes, ...)
        clouds = samples(beliefs.x, beliefs.P)  # (tracks, modes, samples, state)
        cloud_pds = sensor.detection_probability(clouds.reshape(-1, clouds.shape[-1])).reshape(clouds.shape[:-1])
        pds = np.sum(beliefs.weights * cloud_pds.mean(axis=2), axis=1)
        exists = np.array([t.existence for t in tracks])
        predicted, S, _ = project(np.array([t.x for t in tracks]), np.array([t.P for t in tracks]), sensor)

        # A group is a set of tracks that may give only one detection, which then measures their average.
        member, unresolved = unresolved_groups(predicted, np.diagonal(S - sensor.R, axis1=1, axis2=2), sensor)
        size, first = member.sum(axis=1), predicted[member.argmax(axis=1)]
        offsets = sensor.residual(predicted, first[:, None])
        expected = first + np.sum(offsets * member[:, :, None], axis=1) / size[:, None]
        S_mean = np.tensordot(member / size[:, None] ** 2, S - sensor.R, axes=1)
        S_inv = np.linalg.inv(S_mean + sensor.R)
        residuals = sensor.residual(Z, expected[:, None])
        d2 = np.sum(residuals @ S_inv * residuals, axis=2)
        fit = np.where(d2 <= self._gate(Z.shape[1]),
                       np.sqrt(np.linalg.det(S_inv / (2 * np.pi)))[:, None] * np.exp(-d2 / 2), 0)
        fit[: len(tracks)] = np.exp(self._log_likelihood(tracks, sensor, Z))  # finer, because it knows the modes
        # A detection proves that the target is in view, so only its position matters here, not the
        # small chance that a mostly hidden target had of being seen.
        detected = unresolved * np.where(member, sensor.pd * exists, 1).prod(axis=1) / sensor.clutter_density
        shares = explain(member, detected[:, None] * fit, 1 - exists * pds)

        # Tracks seen a moment ago surely are where they seem to be, so they show how well the sensor sees.
        sure = np.array([t.confirmed and self._is_fresh(t) for t in tracks])
        looks, found = sure @ pds / (sensor.pd * max(1 - sensor.dead, 1e-9)), sure @ (member.T @ shares.sum(axis=1))
        z_modes, S_modes, C_modes = project(beliefs.x, beliefs.P, sensor)
        for i, t in enumerate(tracks):
            seen = shares[member[:, i]].sum()
            missed = max(1 - seen, 1e-9)
            weights, options = [], []
            shift = sensor.residual(z_modes[i], predicted[i])
            own = S_modes[i] - sensor.R
            for k in np.flatnonzero(member[:, i] & (shares.max(axis=1, initial=0) > 1e-3)):
                # That there was only one detection also says that the track is close to the average.
                # Without this, unresolved tracks would drift apart.
                n = size[k]
                mean = S_mean[k] + (own - S[i] + sensor.R) / n**2
                spread = np.diag((max(n - 1, 1) * sensor.resolution * sensor.sigmas) ** 2 / 12)
                both = own / n - mean
                S_both = np.block([[mean + sensor.R, both], [both, own * (1 - 2 / n) + mean + spread]])
                C_both = np.concatenate([C_modes[i] / n, C_modes[i] * (1 - 1 / n)], axis=2)
                to_mean = sensor.residual(expected[k], predicted[i]) - shift * (1 - 1 / n)
                for j in np.flatnonzero(shares[k] > 1e-3):
                    weights.append(shares[k, j])
                    r = np.concatenate([residuals[k, j] - shift / n, to_mean], axis=1)
                    options.append(correct(t.belief, r, S_both, C_both))
            if missed > 1e-3:
                weights.append(missed)
                options.append(
                    reweigh(t.belief, clouds[i], 1 - cloud_pds[i]) if np.ptp(cloud_pds[i]) > 0 else t.belief)
            t.belief = mix(np.array(weights), options)
            # Compared to no such target, it was seen, or it was missed although it exists.
            missed /= 1 - exists[i] * pds[i]
            gain = (seen / exists[i] + missed * (1 - pds[i])) / missed
            t.score = min(self.max_score, t.score + float(np.log(gain)))
            if seen > 0.5:
                t.missed.clear()
                t.hits += shares[i].sum() > 0.5
                if t.confirmed:
                    t.top_speed = max(t.top_speed, float(np.linalg.norm(t.velocity)))
                    t.motion = self.motion.at_speed(t.top_speed)
                t.last_seen = t.seen_by[sensor] = self.time
                t.confirmed |= t.score >= self.confirm_score and t.hits >= self.confirm_hits
                t.observed, t.trust = t.belief, t.existence
        return 1 - shares.sum(axis=0), looks, found
