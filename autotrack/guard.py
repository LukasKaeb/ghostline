"""Guard mode: the dishes protect one building and have to find out which drones are a threat to it."""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, ndtr

from .filter import cubature_points
from .flight import Drone, FlightSimulation
from .sensors import AngularSensor
from .tracker import Track

if TYPE_CHECKING:
    from .session import TrackView

Verdict = Literal["unknown", "friend", "threat"]
Reply = Literal["valid", "wrong", "silent"]  # what came back when a dish asked a drone to identify itself


@dataclass(frozen=True)
class Identity:
    """What the system believes about one track. It never sees the truth."""

    verdict: Verdict
    hostile: float  # probability that it is an intruder
    danger: float  # probability that it reaches the building soon, from the forecast paths
    arrival: float  # seconds until it could be there, inf if it is not on its way
    asked: int = 0  # how often a dish asked it
    reply: Reply | None = None  # the last answer


@dataclass(frozen=True)
class Removal:
    """A track was called a threat, so the drone there was taken out of the simulation."""

    time: float
    track: int
    position: np.ndarray
    drone: int | None  # the simulated drone that was there, None if there was none
    friend: bool  # a mistake
    warning: float  # seconds it would still have needed to the building


@dataclass(frozen=True)
class GuardView:
    """The state of guard mode after one step, for the viewer and the scores."""

    building: np.ndarray  # (2, 3): opposite corners of the protected building
    reach: float  # metres from the building at which an intruder has got through
    identities: dict[int, Identity]  # by track id
    asking: dict[int, int]  # by dish number: the track it asks in this step instead of scanning
    intruders: frozenset[int]  # simulated drones, only for scoring and for showing the truth
    removals: tuple[Removal, ...] = ()  # all so far
    breaches: tuple[tuple[float, int], ...] = ()  # time and simulated drone of each intruder that got through
    scores: dict[str, float] = field(default_factory=dict)


# Healthy friend, broken friend, silent intruder, impostor. A drone keeps its
# transponder for the whole flight, so repeated silences are not independent.
BROKEN, IMPOSTOR = 0.10, 0.55
VALID, WRONG = 0.90, 0.12
RATES = {
    "valid": np.array([VALID, 0, 0, 1 - WRONG]),
    "wrong": np.array([0, 0, 0, WRONG]),
    "silent": np.array([1 - VALID, 1, 1, 0]),
}
PRIOR = np.array([1 - BROKEN, BROKEN, 1 - IMPOSTOR, IMPOSTOR]) * [0.6, 0.6, 0.4, 0.4]
RADIUS = 30.0
# The log odds that make a track a threat. Far from the building there is time to
# ask again, so it takes 99%. Just before it arrives, 73% is enough.
CERTAIN, RUSH = 5.0, 4.0


def distance(position, building):
    return np.linalg.norm(position - position.clip(*building), axis=-1)


class GuardFlight(FlightSimulation):
    """The truth side. Only a reply goes back to the decision maker."""

    def __init__(self, *args, seed, building, reach, intruders=None, **kwargs):
        super().__init__(*args, seed=seed, **kwargs)
        self.building, self.reach = building, reach
        self.intruders = frozenset(intruders or (d.id for d in self.targets if d.route))
        self.removals: list[Removal] = []
        self.breaches: list[tuple[float, int]] = []
        self.radio = np.random.default_rng([seed, 3])
        self.transponders = {d.id: self._transponder(d.id) for d in self.targets}

    @property
    def patrol(self) -> np.ndarray | None:
        """Where a drone of the site itself reports to be."""
        return None

    def _transponder(self, id: int) -> int:
        if id in self.intruders:
            return 3 if self.radio.random() < IMPOSTOR else 2
        return 1 if self.radio.random() < BROKEN else 0

    def advance(self, dt: float) -> None:
        super().advance(dt)
        for drone in self.active:
            if drone.id in self.intruders and distance(drone.position, self.building) <= self.reach:
                self.breaches.append((self.time, drone.id))
                self._end(drone)

    def _end(self, drone: Drone) -> None:
        drone.end = np.nextafter(self.time, -np.inf)  # Target.end is inclusive
        self.poses.pop(drone.id, None)
        self.forces.pop(drone.id, None)

    def _nearest(self, position: np.ndarray) -> Drone | None:
        drone = min(self.active, key=lambda d: np.linalg.norm(d.position - position), default=None)
        if drone is not None and np.linalg.norm(drone.position - position) <= RADIUS:
            return drone

    def reply(self, dish: AngularSensor, position: np.ndarray) -> Reply:
        drone = self._nearest(position)
        if drone is None or not self._reality(dish)[0].in_view(drone.position[None])[0]:
            return "silent"
        if drone.id not in self.transponders:  # added by the viewer
            self.transponders[drone.id] = self._transponder(drone.id)
        kind = self.transponders[drone.id]
        draw = self.radio.random()
        if draw < RATES["valid"][kind]:
            return "valid"
        return "wrong" if draw < RATES["valid"][kind] + RATES["wrong"][kind] else "silent"

    def _warning(self, drone: Drone) -> float:
        """Nominal time to the breach along the remaining route, ignoring gusts and braking."""
        length, start = 0.0, drone.position
        for end in drone.route:
            step = end - start
            if distance(end, self.building) <= self.reach:
                fraction = brentq(lambda f: distance(start + f * step, self.building) - self.reach, 0, 1)
                length += fraction * np.linalg.norm(step)
                break
            length += np.linalg.norm(step)
            start = end
        return float(length / drone.cruise)

    def remove(self, track: int, position: np.ndarray) -> None:
        drone = self._nearest(position)
        friend, warning = False, 0.0
        if drone is not None:
            friend = drone.id not in self.intruders
            if not friend:
                warning = self._warning(drone)
            self._end(drone)
        self.removals.append(Removal(self.time, track, position.copy(), drone.id if drone else None, friend, warning))

    def view(self, identities: dict[int, Identity], asking: dict[int, int], decisions: list[float]) -> GuardView:
        warnings = [r.warning for r in self.removals if r.drone is not None and not r.friend]
        scores = dict(stopped=len(warnings), breaches=len(self.breaches),
                      friends_removed=sum(r.friend for r in self.removals),
                      empty_removals=sum(r.drone is None for r in self.removals),
                      warning=float(np.mean(warnings)) if warnings else 0.0,
                      decision=float(np.mean(decisions)) if decisions else 0.0)
        return GuardView(self.building, self.reach, identities, asking, self.intruders,
                         tuple(self.removals), tuple(self.breaches), scores)


def approach(track: "TrackView", building: np.ndarray, reach: float) -> tuple[float, float]:
    """Chance of arrival in six seconds. Continue each two-second path at its mean velocity."""
    paths = track.paths
    velocity = (paths.points[:, -1] - track.position) / 2
    points = np.concatenate([paths.points, track.position + velocity[:, None] * np.arange(3, 7)[None, :, None]], axis=1)
    # Approximate each path's chance by its closest approach in standard deviations.
    sigma = np.sqrt(np.linalg.eigvalsh(paths.covs[:, -1])[:, -1])
    spread = sigma[:, None] * np.arange(1, 7) / 2
    chance = ndtr(((reach - distance(points, building)) / spread).max(axis=1))
    gap = distance(track.position, building) - reach
    closing = (gap + reach - distance(paths.points[:, -1], building)) / 2
    speed = paths.chances @ closing
    arrival = 0.0 if gap <= 0 else gap / speed if speed > 1 else np.inf
    return float(paths.chances @ chance), float(arrival)


@dataclass
class Evidence:
    first: float
    origin: np.ndarray
    weights: np.ndarray = field(default_factory=PRIOR.copy)
    asked: int = 0
    reply: Reply | None = None
    last: float = -np.inf
    decided: bool = False

    def update(self, time: float, reply: Reply, hit: float) -> None:
        likelihood = hit * RATES[reply] + (1 - hit) * (reply == "silent")
        # A nearby drone can answer for the wrong track.
        self.weights *= 0.99 * likelihood + 0.01 * (PRIOR @ likelihood)
        self.weights /= self.weights.sum()
        self.asked += 1
        self.reply, self.last = reply, time

    def behaviour(self, track: "TrackView", building: np.ndarray, danger: float) -> float:
        """One log likelihood ratio from the whole approach. Overlapping scans aren't independent."""
        start = distance(self.origin, building)
        progress = start - distance(track.position, building)
        travel = np.linalg.norm(track.position - self.origin)
        # Long, purposeful approaches are more likely for intruders. A local
        # fly-by, even at speed, is common among friends.
        alignment = progress / max(30, travel)
        climb = abs(track.position[2] - self.origin[2])
        # Wait for 50 m of travel before fully trusting the direction. Each
        # 135 m of progress multiplies the odds by e, up to about fivefold.
        course = np.clip((start - 300) / 150, -2, 1) + 2 * (alignment - 0.7)
        return (min(travel / 50, 1) * course + np.clip(progress / 135, -2, 1.65)
                + 2 * danger - np.clip((climb - 15) / 12, 0, 3))


class Guard:
    """Track evidence and scan choices. Has no access to the simulation or scoring."""

    ask_interval = 1.0

    def __init__(self, building: np.ndarray, reach: float):
        self.building, self.reach = building, reach
        self.evidence: dict[int, Evidence] = {}
        self.identities: dict[int, Identity] = {}
        self.decisions: list[float] = []
        self.policy = "full"

    def priority(self, track: Track) -> float:
        identity = self.identities.get(track.id)
        if identity is None or self.policy == "replies":
            return 1.0
        return 0.6 + 1.2 * (identity.verdict == "unknown") + 3 * identity.danger

    def ask(
        self, time: float, dt: float, tracks: list[Track], dishes: list[AngularSensor],
    ) -> tuple[int, int, np.ndarray, float] | None:
        """Reserve at most one dish already on target. A crowded view is expensive to give up."""
        if self.policy == "behaviour" or not tracks:
            return None
        positions = np.array([t.position + dt * t.velocity for t in tracks])
        visible = np.array([dish.in_view(positions) for dish in dishes])
        best, choice = 0.0, None
        for i, t in enumerate(tracks):
            identity = self.identities.get(t.id)
            if identity is None or time - t.last_seen > 0.75 or t.position_sigma > 10:
                continue
            e = self.evidence[t.id]
            # Once it almost certainly has no working radio, asking again tells little.
            if time - e.last < self.ask_interval or e.weights[1:3].sum() > 0.98:
                continue
            if identity.verdict == "friend" and identity.danger < 0.3:
                continue
            value = (1 + 3 * identity.danger + (identity.verdict == "unknown")) / (1 + e.asked / 5)
            cloud = cubature_points(positions[i], t.P[:3, :3])
            for j in np.flatnonzero(visible[:, i]):
                hit = 0.97 * dishes[j].in_view(cloud).mean()
                gain = hit * value - 0.25 * visible[j].sum()
                if gain > best:
                    best, choice = gain, (j, t.id, positions[i], hit)
        return choice

    def assess(self, time: float, views: dict[int, "TrackView"], patrol: np.ndarray | None = None) -> dict[int, Identity]:
        identities = {}
        for id, track in views.items():
            # A recovered id keeps its radio history and first confirmation time.
            # Only the tracker can reassign an id, after checking the whole gap.
            if id not in self.evidence:
                self.evidence[id] = Evidence(time, track.position)
            e = self.evidence[id]
            danger, arrival = approach(track, self.building, self.reach)
            odds = np.log(e.weights[2:].sum()) - np.log(e.weights[:2].sum())
            if self.policy != "replies":
                odds += e.behaviour(track, self.building, danger)
            hostile = float(expit(odds))
            limit = CERTAIN - RUSH * danger**2 if self.policy != "replies" else np.log(0.96 / 0.04)
            # Only a drone that is seen right now can be taken out.
            threat = odds >= limit and track.unseen == 0
            verdict = "threat" if threat else "friend" if hostile <= 0.10 else "unknown"
            if verdict != "unknown" and not e.decided:
                self.decisions.append(time - e.first)
                e.decided = True
            identities[id] = Identity(verdict, hostile, danger, arrival, e.asked, e.reply)
        self.identities = identities
        return identities
