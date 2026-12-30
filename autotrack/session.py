"""Runs the 3D scenario step by step and hands out snapshots that a viewer can draw."""

from collections import deque
from collections.abc import Sequence
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context

import numpy as np

from .city import CHALLENGES, DT, Challenge, build_city, make_drone
from .director import Director
from .flight import FlightForces
from .forecast import FORECAST_SECONDS, FORECAST_STEPS, FlightForecast, Paths
from .guard import Guard, GuardFlight, GuardView
from .metrics import Metrics
from .prison import PrisonFlight, PrisonView, Watch
from .tracker import Track


@dataclass(frozen=True)
class TrackView:
    position: np.ndarray
    velocity: np.ndarray
    cov: np.ndarray
    sigma: float
    contact_age: tuple[float, ...]  # seconds since each dish detected it
    blocked_for: frozenset[int]  # dishes that have a building in the way
    unseen: float  # seconds since any dish detected it
    forecast: np.ndarray  # one position per second, starting one second ahead
    paths: Paths  # what else it may do, with probabilities

    @property
    def seen_by(self) -> frozenset[int]:
        return frozenset(i for i, age in enumerate(self.contact_age) if age == 0)


@dataclass(frozen=True)
class Snapshot:
    """Everything visible at one moment. Never changes, so another thread may read it."""

    time: float
    drones: dict[int, tuple[np.ndarray, np.ndarray]]  # positions and attitudes during the step, by id
    tracks: dict[int, TrackView]
    racing: frozenset[int]  # the drones of that type
    detections: np.ndarray
    aims: np.ndarray  # azimuth and elevation of each dish
    scores: dict[str, float]
    forecast_errors: dict[int, float]  # by track id at the time of the forecast
    hidden: int  # drones that no dish can see
    held: int  # times a track survived its drone being hidden from every dish
    lost: int  # times it did not
    forces: dict[int, FlightForces]  # simulator data for the chase camera only
    guard: GuardView | PrisonView | None = None  # only in guard mode and prison mode


class Cover:
    """Counts whether tracks survive while their drone is hidden from every dish."""

    MIN_HIDDEN = 1.0  # seconds; shorter gaps are no challenge
    TIME_TO_FIND = 3.0  # seconds a dish gets to pick the drone up again

    def __init__(self):
        self.held = self.lost = 0
        self._since: dict[int, tuple[float, int]] = {}  # drone -> hidden since, track id at that time
        self._emerged: dict[int, tuple[float, int]] = {}  # drone -> visible since, track id before

    def update(self, time: float, hidden: dict[int, bool], matched: dict[int, int]) -> None:
        for drone, is_hidden in hidden.items():
            if is_hidden:
                if drone in self._emerged:  # hidden again before the verdict: same episode
                    self._since[drone] = (time - self.MIN_HIDDEN, self._emerged.pop(drone)[1])
                elif drone not in self._since and drone in matched:
                    self._since[drone] = (time, matched[drone])
            elif drone in self._since:
                start, track = self._since.pop(drone)
                if time - start >= self.MIN_HIDDEN:
                    self._emerged[drone] = (time, track)
            if drone in self._emerged:
                start, track = self._emerged[drone]
                if time - start >= self.TIME_TO_FIND:
                    del self._emerged[drone]
                    if matched.get(drone) == track:
                        self.held += 1
                    else:
                        self.lost += 1


class Session:
    def __init__(self, seed: int, director_type: type[Director] = Director, challenge: str | Challenge = "city"):
        self.director_type = director_type
        self.restart(seed, challenge)

    def restart(self, seed: int, challenge: str | Challenge) -> None:
        self.challenge = CHALLENGES.get(challenge, challenge)
        self.sim, self.system = build_city(seed, self.director_type, self.challenge)
        self.guard = None
        if isinstance(self.sim, GuardFlight):
            self.guard = Guard(self.sim.building, self.sim.reach)
            self.system.director.priority = self.guard.priority
        self.watch = None
        if isinstance(self.sim, PrisonFlight):
            self.watch = Watch(self.sim.obstacles)
            self.system.director.priority = self.watch.priority
        self.metrics = Metrics(match_distance=30)
        self.cover = Cover()
        self._predictors: dict[Track, FlightForecast] = {}
        self._forecasts = deque(maxlen=FORECAST_STEPS)
        self._error_sum = 0.0
        self._checked = self._expected = 0

    def add_drone(self, racing: bool | None = None) -> None:
        """A new drone flies in from outside. The tracker is not told."""
        if isinstance(self.sim, PrisonFlight):
            self.sim.targets.append(self.sim.newcomer())
            return
        self.sim.targets.append(
            make_drone(len(self.sim.targets) + 1, self.sim.rng, self.sim.obstacles, arriving=True,
                       start=self.sim.time, challenge=self.challenge, racing=racing))

    def step(self, commands: Sequence[tuple] = ()) -> Snapshot:
        """Run commands such as ("add_drone", True) or ("restart", seed, challenge), then one time step."""
        for name, *args in commands:
            getattr(self, name)(*args)
        self.sim.advance(DT)
        time, dishes = self.sim.time, self.system.sensors
        detections = [np.empty((0, 3))]

        def scan(sensor):
            Z = self.sim.scan(sensor)
            detections.extend(sensor.locate(z)[0][None] for z in Z)
            return Z

        asking, busy = {}, None
        if self.guard:
            choice = self.guard.ask(time, DT, self.system.tracker.confirmed, dishes)
            if choice:
                j, track, position, hit = choice
                asking[j], busy = track, dishes[j]
                self.guard.evidence[track].update(time, self.sim.reply(busy, position), hit)
        tracks = self.system.step(time, scan, busy) if busy else self.system.step(time, scan)
        # A track can inherit a lost id. Only uninterrupted estimates share a history.
        self._predictors = {t: self._predictors.get(t) or FlightForecast(self.sim.obstacles, self.sim.flight_box)
                            for t in tracks}

        def view(t):
            ages = tuple(time - t.seen_by.get(dish, -np.inf) for dish in dishes)
            blocked_for = frozenset(i for i, dish in enumerate(dishes)
                                    if ages[i] > 0 and not dish.line_of_sight(t.position[None])[0])
            path, paths = self._predictors[t].predict(t, time)
            return TrackView(t.position.copy(), t.velocity.copy(), t.P[:3, :3].copy(), t.position_sigma,
                             ages, blocked_for, time - t.last_seen, path, paths)

        views = {t.id: view(t) for t in tracks}
        guard = None
        if self.guard:
            identities = self.guard.assess(time, views)
            for track in tracks:
                if identities[track.id].verdict == "threat":
                    self.sim.remove(track.id, views.pop(track.id).position)
                    self.system.tracker.tracks.remove(track)
            tracks = self.system.tracker.confirmed
            guard = self.sim.view(identities, asking, self.guard.decisions)

        truth = {d.id: d.position for d in self.sim.active}
        matched = self.metrics.add(
            truth, {t.id: t.position for t in tracks},
            {t.id: t.P[:3, :3] for t in tracks})
        if self.watch:
            calls = self.watch.assess(time, DT, views, self.sim.patrol)
            self.sim.judge(calls, {track: drone for drone, track in matched.items()})
            guard = self.sim.view(self.watch.identities, self.watch.calls)
        places = np.array([d.position for d in self.sim.active]).reshape(-1, 3)
        hidden = ~np.any([dish.line_of_sight(places) for dish in dishes], axis=0)
        self.cover.update(time, {d.id: bool(h) for d, h in zip(self.sim.active, hidden)}, matched)

        # Keep the original match, even if the tracker loses the drone or changes its id later.
        errors = {}
        if len(self._forecasts) == self._forecasts.maxlen:
            for drone, (track, point, paths) in self._forecasts.popleft().items():
                if drone in truth:
                    errors[track] = float(np.linalg.norm(point - truth[drone]))
                    self._expected += paths.surprise(truth[drone]) <= 0.9
        self._forecasts.append({d: (t, views[t].forecast[-1], views[t].paths) for d, t in matched.items()})
        self._error_sum += sum(errors.values())
        self._checked += len(errors)
        scores = self.metrics.summary()
        scores["forecast_mae"] = self._error_sum / self._checked if self._checked else np.nan
        scores["forecast_honest"] = self._expected / self._checked if self._checked else np.nan
        scores["forecast_count"] = self._checked

        return Snapshot(
            time,
            {d.id: self.sim.poses[d.id] for d in self.sim.active},
            views,
            frozenset(d.id for d in self.sim.active if d.racing),
            np.concatenate(detections),
            np.array([dish.pointing for dish in dishes]),
            scores, errors,
            int(hidden.sum()), self.cover.held, self.cover.lost, self.sim.forces, guard,
        )


_session: Session


def _start(seed: int, challenge: str | Challenge) -> None:
    global _session
    _session = Session(seed, challenge=challenge)


def _step(commands: Sequence[tuple]) -> Snapshot:
    return _session.step(commands)


class RemoteSession:
    """A session in a process of its own, so that it cannot slow down the display."""

    def __init__(self, seed: int, challenge: str | Challenge = "city"):
        self._pool = ProcessPoolExecutor(1, get_context("spawn"), _start, (seed, challenge))

    def step(self, commands: Sequence[tuple] = ()) -> Future:
        return self._pool.submit(_step, commands)

    def close(self) -> None:
        self._pool.shutdown(cancel_futures=True)
