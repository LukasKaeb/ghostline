"""Sensor models. Subclass `Sensor` to add a new kind; the rest of the system needs no change."""

from copy import copy

import numpy as np

from .filter import cubature_points
from .obstacles import Obstacles


def wrap(angle):
    return (np.asarray(angle) + np.pi) % (2 * np.pi) - np.pi


class Sensor:
    """What the tracker needs to know about a sensor.

    sigmas: standard deviation of each measurement component.
    pd: probability of detecting a target that is in view.
    false_alarms: expected number of false detections per scan.
    resolution: targets closer than this many sigmas in every component give only one detection.
    """

    steerable = False
    resolution = 2.0
    EXPERIENCE = 25.0  # looks, or scans
    UPTIME, OUTAGE = 600.0, 30.0  # seconds that a sensor typically works, and then reports nothing

    def __init__(self, sigmas, pd: float, false_alarms: float):
        if not 0 < pd < 1:
            raise ValueError("pd must be strictly between 0 and 1")
        self.sigmas = np.asarray(sigmas, float)
        self.R = np.diag(self.sigmas**2)
        self.pd = pd
        self.false_alarms = false_alarms
        # Running sums behind the two rates, see `learn`. The stated values count like some experience.
        self._found, self._looks = pd * self.EXPERIENCE, self.EXPERIENCE
        self._false, self._scans = false_alarms * self.EXPERIENCE, self.EXPERIENCE
        self._stated = false_alarms
        # What the tracker finds out about it. It adjusts R, too.
        self.bias = np.zeros(len(self.sigmas))
        self.dead = 0.0  # probability that it has failed and reports nothing at all

    def check(self, dt: float, silent: bool, by_chance: float) -> None:
        """Is it still working? `by_chance`: how likely a working sensor would have been silent, too."""
        dead = self.dead * np.exp(-dt / self.OUTAGE) + (1 - self.dead) * -np.expm1(-dt / self.UPTIME)
        self.dead = dead / (dead + (1 - dead) * by_chance) if silent else 0.0

    def learn(self, looks: float, found: float, false: float) -> None:
        """Adjust pd and false_alarms after one scan, because a sensor may be worse than stated, or fail.

        looks: how many targets were surely in view. found: how many of them it detected.
        false: how many detections were false alarms.
        """
        keep_looks, keep_scans = np.exp(-np.array([looks, 1.0]) / (2 * self.EXPERIENCE))
        self._found, self._looks = keep_looks * self._found + found, keep_looks * self._looks + looks
        self._false, self._scans = keep_scans * self._false + false, keep_scans * self._scans + 1
        self.pd = float(np.clip(self._found / self._looks, 0.02, 0.98))
        # Never below the stated rate, or a hidden track would trust a single detection after a quiet minute.
        self.false_alarms = max(self._stated, self._false / self._scans)

    def snapshot(self) -> "Sensor":
        """A copy that keeps the present view while this one moves on."""
        return copy(self)

    def measure(self, X: np.ndarray) -> np.ndarray:
        """Noise-free measurements (m, k) of states (m, n). A state starts with the position."""
        raise NotImplementedError

    def residual(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return a - b

    def in_view(self, X: np.ndarray, pointing=None) -> np.ndarray:
        """Boolean (m,) for the current pointing or a hypothetical one.

        Steerable sensors also accept a stack of pointings (a, k) and then return (a, m).
        """
        raise NotImplementedError

    def locate(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        """Position and covariance implied by one detection, or None if it cannot give one."""
        raise NotImplementedError

    def view_bounds(self) -> np.ndarray:
        """(2, k) limits of the measurements that the current view can produce."""
        raise NotImplementedError

    def possible(self, Z: np.ndarray) -> np.ndarray:
        """Whether each measurement within the view bounds could really occur."""
        return np.ones(len(Z), bool)

    def detection_probability(self, X: np.ndarray, pointing=None) -> np.ndarray:
        return (1 - self.dead) * self.pd * self.in_view(X, pointing)

    @property
    def clutter_density(self) -> float:
        lo, hi = self.view_bounds()
        return max(self.false_alarms, 1e-3) / float(np.prod(hi - lo))


class PositionSensor(Sensor):
    """Reports Cartesian positions inside a box, like GPS reports or an overhead camera."""

    def __init__(self, bounds, sigma: float, pd: float = 0.9, false_alarms: float = 0.0):
        self.bounds = np.asarray(bounds, float)
        self.dims = self.bounds.shape[1]
        super().__init__(np.full(self.dims, sigma), pd, false_alarms)

    def measure(self, X):
        return X[:, : self.dims]

    def in_view(self, X, pointing=None):
        p = X[:, : self.dims]
        return np.all((p >= self.bounds[0]) & (p <= self.bounds[1]), axis=1)

    def locate(self, z):
        return z.copy(), self.R.copy()

    def view_bounds(self):
        return self.bounds


class AngularSensor(Sensor):
    """Steerable sensor that measures [range, azimuth] in 2D or [range, azimuth, elevation] in 3D.

    With range_sigma=None it is a passive camera that measures only the angles. It can refine
    tracks but not start them. Angles are in radians in the world frame. `position` may be
    changed between steps if the sensor sits on a moving platform.
    `fov` is the full viewing angle on each axis, `slew_rate` is in rad/s, and 0 means fixed.
    `obstacles` (3D only) block the view. The tracker knows them, so it does not expect to see a
    target that is behind one.
    """

    def __init__(
        self, position, max_range: float, fov: float, angle_sigma: float,
        range_sigma: float | None = None, slew_rate: float = 0.0, pointing=None,
        pd: float = 0.9, false_alarms: float = 0.0, obstacles: Obstacles | None = None,
    ):
        self.obstacles = obstacles
        self.position = np.asarray(position, float)
        self.dims = len(self.position)
        self.max_range = max_range
        self.fov = fov
        self.slew_rate = slew_rate
        self.measures_range = range_sigma is not None
        angles = self.dims - 1
        self.pointing = np.zeros(angles) if pointing is None else wrap(np.reshape(pointing, angles))
        super().__init__([range_sigma] * self.measures_range + [angle_sigma] * angles, pd, false_alarms)

    @property
    def steerable(self):
        return self.slew_rate > 0

    def snapshot(self):
        view = copy(self)
        view.position, view.pointing = self.position.copy(), self.pointing.copy()
        return view

    def _polar(self, X):
        d = X[:, : self.dims] - self.position
        r = np.linalg.norm(d, axis=1)
        angles = [np.arctan2(d[:, 1], d[:, 0])]
        if self.dims == 3:
            angles.append(np.arctan2(d[:, 2], np.hypot(d[:, 0], d[:, 1])))
        return r, np.stack(angles, axis=1)

    def measure(self, X):
        r, angles = self._polar(X)
        return np.column_stack([r, angles]) if self.measures_range else angles

    def residual(self, a, b):
        d = np.array(a - b)
        k = int(self.measures_range)
        d[..., k:] = wrap(d[..., k:])
        return d

    def in_view(self, X, pointing=None):
        r, angles = self._polar(X)
        pointing = self.pointing if pointing is None else np.asarray(pointing)
        pointing = pointing - self.bias[-(self.dims - 1) :]  # it does not really look where it says
        seen = np.zeros((*pointing.shape[:-1], len(X)), bool)
        # Looking past the obstacles is the slow part, so it only gets the points that need it.
        near = np.flatnonzero(r <= self.max_range)
        if pointing.ndim == 1:
            near = near[self._in_beam(angles[near], pointing)]
        near = near[self.line_of_sight(X[near])]
        seen[..., near] = self._in_beam(angles[near], pointing)
        return seen

    def _in_beam(self, angles, pointing):
        inside = np.ones((*pointing.shape[:-1], len(angles)), bool)
        for axis in range(self.dims - 1):
            off = np.abs(angles[:, axis] - pointing[..., None, axis])
            inside &= (off <= self.fov / 2) | (off >= 2 * np.pi - self.fov / 2)
        return inside

    def line_of_sight(self, X) -> np.ndarray:
        """Whether nothing stands between the sensor and each position, wherever it points."""
        if self.obstacles is None:
            return np.ones(len(X), bool)
        return self.obstacles.clear(self.position, X[:, : self.dims])

    def possible(self, Z):
        return self.line_of_sight(self._cartesian(Z)) if self.measures_range else super().possible(Z)

    def locate(self, z):
        if not self.measures_range:
            return None
        points = self._cartesian(cubature_points(z, self.R))
        mean = points.mean(axis=0)
        return mean, (points - mean).T @ (points - mean) / len(points)

    def _cartesian(self, Z):
        r, az = Z[:, 0], Z[:, 1]
        if self.dims == 2:
            return self.position + np.stack([r * np.cos(az), r * np.sin(az)], axis=1)
        flat = r * np.cos(Z[:, 2])
        return self.position + np.stack([flat * np.cos(az), flat * np.sin(az), r * np.sin(Z[:, 2])], axis=1)

    def view_bounds(self):
        lo, hi = self.pointing - self.fov / 2, self.pointing + self.fov / 2
        if self.measures_range:
            lo, hi = np.r_[0.0, lo], np.r_[self.max_range, hi]
        return np.array([lo, hi])

    def pointing_to(self, points) -> np.ndarray:
        """Pointings (a, k) that centre the view on each of the points (a, dims)."""
        return self._polar(np.asarray(points, float))[1]

    def slew_time(self, pointings) -> np.ndarray:
        return np.max(np.abs(wrap(pointings - self.pointing)), axis=-1) / self.slew_rate

    def slew(self, pointing, dt: float) -> None:
        """Turn towards `pointing`, as far as the slew rate allows in dt."""
        limit = self.slew_rate * dt
        self.pointing = wrap(self.pointing + np.clip(wrap(pointing - self.pointing), -limit, limit))
