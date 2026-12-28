"""Finds out how far each sensor is off."""

import numpy as np

from .sensors import Sensor

TYPICAL_BIAS = 3.0  # in sigmas, for a sensor that is not aligned as specified
PRIOR_ODDS = np.log(1e4)  # for "aligned as specified": a wrong correction costs more than a short delay
MEMORY = 1.0  # seconds for which targets are remembered to compare sensors


class Alignment:
    """Joint Kalman filter for the constant error (bias) of every measurement component of every sensor.

    Two sensors that detect the same target disagree by the difference of their errors, plus noise.
    How that looks depends on where the target is, so over time the errors can be told apart. It
    needs no tracks, because badly aligned sensors make separate tracks of the same target.
    The state holds all biases, then the positions of the targets seen within the last moment.
    """

    def __init__(self, typical: float, speed: float):
        self.typical = typical  # expected size of the biases, in sigmas
        self.speed = speed  # typical speed of a target
        self.own: dict[Sensor, slice] = {}  # where the biases of each sensor are in the state
        self.time = 0.0
        self.x, self.P = np.zeros(0), np.zeros((0, 0))
        self.biases = 0  # how many numbers of the state are biases
        self.dims = 0  # of a position
        self.last_seen: list[float] = []  # for each target
        self.fit = 0.0  # log-likelihood of all detections

    def learn(self, time: float, sensor: Sensor, Z: np.ndarray) -> None:
        self._predict(time)
        if sensor not in self.own:
            self._add_sensor(sensor)
        if len(Z):
            known = self._compare(sensor, Z) if self.last_seen else np.zeros(len(Z), bool)
            for z in Z[~known]:
                self._add_target(sensor, z)

    def _predict(self, time: float) -> None:
        """Targets move in an unknown direction. Forget those that nobody saw for a while."""
        old, self.time = self.time, time
        if time == old or not self.last_seen:
            return
        n, seen = self.biases, np.array(self.last_seen)
        keep = time - seen <= MEMORY
        index = np.r_[np.arange(n), n + np.flatnonzero(np.repeat(keep, self.dims))]
        self.x, self.P = self.x[index], self.P[np.ix_(index, index)]
        seen = seen[keep]
        self.last_seen = list(seen)
        places = np.arange(n, len(self.x))
        self.P[places, places] += np.repeat(self.speed**2 * ((time - seen) ** 2 - (old - seen) ** 2), self.dims)

    def _add_sensor(self, sensor: Sensor) -> None:
        n, k = self.biases, len(sensor.sigmas)
        P = np.zeros((len(self.P) + k,) * 2)
        others = np.r_[:n, n + k : len(P)]
        P[np.ix_(others, others)] = self.P
        self.own[sensor], self.biases = slice(n, n + k), n + k
        P[n : n + k, n : n + k] = np.diag((self.typical * sensor.sigmas) ** 2)
        self.x, self.P = np.insert(self.x, [n] * k, 0.0), P

    def _compare(self, sensor: Sensor, Z: np.ndarray) -> np.ndarray:
        """Learn from targets that are known already. Returns which detections are such targets."""
        own, R = self.own[sensor], np.diag(sensor.sigmas**2)
        places = self.x[self.biases :].reshape(-1, self.dims)
        H = np.zeros((len(places), len(R), len(self.x)))
        for i, J in enumerate(jacobians(sensor, places)):
            H[i][:, self.biases + i * self.dims :][:, : self.dims] = J
            H[i][:, own] = np.eye(len(R))
        S = H @ self.P @ H.transpose(0, 2, 1) + R
        r = sensor.residual(Z, (sensor.measure(places) + self.x[own])[:, None])
        d2 = np.einsum("nmi,nij,nmj->nm", r, np.linalg.inv(S), r)
        density = np.exp(-(d2 + np.linalg.slogdet(2 * np.pi * S)[1][:, None]) / 2)
        lo, hi = sensor.view_bounds()
        unknown = 1 / np.prod(hi - lo)  # density of detections that are no known target: anywhere in view
        self.fit += np.log1p(density.sum(axis=0) / unknown).sum()

        # Probability of each pair, given the other pairs that either side could form. Targets close
        # together then teach little until the biases are known, instead of something wrong.
        pairs = density / (unknown + density.sum(axis=0) + density.sum(axis=1, keepdims=True) - density)
        before = self.x
        for i in np.flatnonzero(pairs.sum(axis=1) > 0.01):
            w, total = pairs[i], pairs[i].sum()
            C = self.P @ H[i].T
            K = np.linalg.solve(H[i] @ C + R, C.T).T
            e = r[i] - H[i] @ (self.x - before)
            mean = w @ e
            self.x = self.x + K @ mean
            P = self.P - total * K @ C.T + K @ ((e.T * w) @ e - np.outer(mean, mean)) @ K.T
            self.P = (P + P.T) / 2
            if total > 0.5:
                self.last_seen[i] = self.time
        return pairs.sum(axis=0) > 0.5

    def _add_target(self, sensor: Sensor, z: np.ndarray) -> None:
        own = self.own[sensor]
        located = sensor.locate(z - self.x[own])
        if located is None:
            return
        self.dims = len(located[0])
        J = np.linalg.pinv(jacobians(sensor, located[0][None])[0])
        cross = -J @ self.P[own]
        self.P = np.block([
            [self.P, cross.T], [cross, J @ (self.P[own, own] + np.diag(sensor.sigmas**2)) @ J.T]])
        self.x = np.r_[self.x, located[0]]
        self.last_seen.append(self.time)


def jacobians(sensor: Sensor, places: np.ndarray, step: float = 0.1) -> np.ndarray:
    """Of the measurement with respect to each position, (places, components, dims)."""
    n, dims = places.shape
    shifts = step * np.concatenate([np.eye(dims), -np.eye(dims)])
    z = sensor.measure((places[:, None] + shifts).reshape(-1, dims)).reshape(n, 2 * dims, -1)
    return sensor.residual(z[:, :dims], z[:, dims:]).transpose(0, 2, 1) / (2 * step)


class Calibration:
    """Learns from every scan and corrects what the tracker believes about the sensors.

    The sensors count as aligned as specified until a misalignment explains the detections much better.
    """

    def __init__(self, speed: float):
        self.as_specified, self.misaligned = Alignment(0.0, speed), Alignment(TYPICAL_BIAS, speed)

    def align(self, time: float, sensor: Sensor, Z: np.ndarray) -> None:
        for alignment in (self.as_specified, self.misaligned):
            alignment.learn(time, sensor, Z)
        doubt = self.misaligned.fit - self.as_specified.fit
        best = self.misaligned if doubt > PRIOR_ODDS else self.as_specified
        for s, own in best.own.items():
            s.bias, s.R = best.x[own], np.diag(s.sigmas**2) + best.P[own, own]
