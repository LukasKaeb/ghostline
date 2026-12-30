"""Prison mode: drones bring parcels to the cell windows at night. Which wing is next, and who is only passing by?

Every drone has a job: it takes off, flies a route, does something there, flies home and lands. The dishes stand
inside the wall, so a drone can come from any side.
"""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from .flight import Drone, FlightSimulation, Leg
from .guard import Verdict
from .obstacles import Obstacles
from .tracker import Track

if TYPE_CHECKING:
    from .session import TrackView

CENTRE = np.array([500.0, 500.0])
WINGS = ("North wing", "East wing", "South wing", "West wing")
WALL = np.array([[350.0, 350, 0], [650, 650, 7]])  # what the prison wall encloses
WING_HEIGHT = 14.0
MAST = 18.0  # height of the dishes
SITES = CENTRE + 110 * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])  # inside the wall, one in each corner
FLIGHT_BOX = np.array([[0.0, 0, 0], [1000, 1000, 90]])
IN_TIME = 10.0  # seconds that officers need to get to the wing before the drone is at the window
MATCH = 30.0  # metres between a track and the drone it stands for


def make_site(rng, houses: int = 24) -> Obstacles:
    """Four wings, the wall around them, and a village in the west and south. The boxes are in this order."""
    long, deep = 45.0, 8.0
    centres = CENTRE + 80 * np.array([[0, 1], [1, 0], [0, -1], [-1, 0]])
    half = np.array([[long, deep], [deep, long], [long, deep], [deep, long]])
    lo, hi = [np.c_[centres - half, np.zeros(4)]], [np.c_[centres + half, np.full(4, WING_HEIGHT)]]
    (x0, y0, _), (x1, y1, top) = WALL
    lo.append([[x0, y0, 0], [x0, y1 - 1.5, 0], [x0, y0, 0], [x1 - 1.5, y0, 0]])
    hi.append([[x1, y0 + 1.5, top], [x1, y1, top], [x0 + 1.5, y1, top], [x1, y1, top]])
    lots = np.stack(np.meshgrid(np.arange(50, 1000, 50), np.arange(50, 1000, 50)), axis=-1).reshape(-1, 2).astype(float)
    on_road = (np.abs(lots[:, :, None] - [100, 300, 700, 900]) < 25).any(axis=(1, 2))
    village = (lots.min(axis=1) < 300) & (np.abs(lots - CENTRE).max(axis=1) > 190)
    lots = lots[village & ~on_road]
    chosen = lots[rng.permutation(len(lots))[:houses]] + rng.uniform(-5, 5, (min(houses, len(lots)), 2))
    size = rng.uniform(5, 9, (len(chosen), 2))
    lo.append(np.c_[chosen - size, np.zeros(len(chosen))])
    hi.append(np.c_[chosen + size, rng.uniform(6, 10, len(chosen))])
    return Obstacles(np.concatenate(lo), np.concatenate(hi))


def outside_wall(points) -> np.ndarray:
    """Metres from the wall on the ground, 0 inside of it."""
    points = np.asarray(points, float)[..., :2]
    return np.linalg.norm(points - points.clip(WALL[0, :2], WALL[1, :2]), axis=-1)


def _around(a: np.ndarray, b: np.ndarray, margin: float) -> list[np.ndarray]:
    """Places to fly through from a to b without crossing the prison. Legal pilots keep out of its airspace.

    They stay `margin` metres away from the wall, or as far as a and b are.
    """
    margin = min(margin, outside_wall(a), outside_wall(b))

    def crosses(p, q):
        return (outside_wall(p + np.linspace(0, 1, 200)[:, None] * (q - p)) < margin - 1).any()

    corners = CENTRE + (150 + margin) * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    if not crosses(a, b):
        return []
    ways = [[c] for c in corners] + [[corners[i], corners[(i + d) % 4]] for i in range(4) for d in (1, -1)]
    ways = [w for w in ways if not any(crosses(p, q) for p, q in zip([a, *w], [*w, b]))]
    return min(ways, key=lambda w: sum(np.linalg.norm(q - p) for p, q in zip([a, *w], [*w, b])))


def _ground(rng, houses: np.ndarray, near: float = 330, far: float = 520, side: float | None = None) -> np.ndarray:
    """Somewhere to take off, not on a house."""
    while True:
        angle = rng.uniform(-np.pi, np.pi) if side is None else side + rng.uniform(-0.6, 0.6)
        place = CENTRE + rng.uniform(near, far) * np.array([np.cos(angle), np.sin(angle)])
        if place.min() > 30 and place.max() < 970 and np.abs(houses - place).max(axis=1).min(initial=99) > 14:
            return place


def _mission(id: int, rng, home, way, job, start: float, height: float, cruise: float) -> Drone:
    """Take off, fly through `way`, do the `job` (legs), and come back the same way."""
    home = np.asarray(home, float)
    up = np.r_[home, height]
    out = [Leg(np.r_[w, height], radius=20) for w in way]
    legs = [Leg(up, radius=8), *out, *job, *out[::-1], Leg(up, radius=8), Leg(np.r_[home, 1.0], radius=2)]
    return Drone(id, np.r_[home, 1.0], np.zeros(3), start=start, cruise=cruise, heading=rng.uniform(-np.pi, np.pi), legs=legs)


def delivery(id: int, rng, houses, start: float, side: float | None = None) -> tuple[Drone, int]:
    """To a cell window and home again, usually not in a straight line. Returns the drone and the wing."""
    home, wing = _ground(rng, houses, side=side), int(rng.integers(4))
    height = rng.uniform(25, 60)
    along, out = np.array([[1, 0], [0, -1], [-1, 0], [0, 1]])[wing], np.array([[0, 1], [1, 0], [0, -1], [-1, 0]])[wing]
    face = rng.choice([-1, 1])  # to the yard or to the wall
    window = CENTRE + 80 * out + rng.uniform(-38, 38) * along + face * (8 + 5) * out
    way = []
    if rng.random() < 0.7:
        straight = window - home
        across = np.array([-straight[1], straight[0]]) / np.linalg.norm(straight)
        way = [home + rng.uniform(0.25, 0.6) * straight + rng.uniform(-120, 120) * across]
        if outside_wall(way[0]) < 40:
            way = []
    job = [Leg(np.r_[window, height], radius=6),
           Leg(np.r_[window, rng.choice([4.0, 7.5, 11.0])], hold=rng.uniform(8, 15), radius=3),
           Leg(np.r_[window, height], radius=8)]
    return _mission(id, rng, home, way, job, start, height, rng.uniform(10, 15)), wing


def parcel(id: int, rng, houses, start: float) -> Drone:
    """From a depot outside the village to a garden and back, around the prison."""
    depot = np.array([rng.uniform(100, 900), rng.choice([15.0, 985.0])])[:: rng.choice([-1, 1])]
    garden = houses[rng.integers(len(houses))] + [0, 16] if len(houses) else _ground(rng, houses)
    height = rng.uniform(25, 60)
    job = [Leg(np.r_[garden, height], radius=6), Leg(np.r_[garden, 10.0], hold=6, radius=3), Leg(np.r_[garden, height], radius=8)]
    return _mission(id, rng, depot, _around(depot, garden, 45), job, start, height, rng.uniform(10, 15))


def visitor(id: int, rng, houses, start: float) -> Drone:
    """A hobby pilot who flies straight up to the wall for a picture, or past it, and goes home."""
    home, height = _ground(rng, houses), rng.uniform(25, 60)
    target = home
    while outside_wall(target) < 25 or np.linalg.norm(target - home) < 100:
        target = CENTRE + rng.uniform(175, 260) * (lambda a: np.array([np.cos(a), np.sin(a)]))(rng.uniform(-np.pi, np.pi))
    job = [Leg(np.r_[target, height], hold=rng.uniform(5, 15), radius=8)]
    return _mission(id, rng, home, _around(home, target, 24), job, start, height, rng.uniform(10, 15))


def patrol(id: int, rng) -> Drone:
    """The drone of the prison itself, along the inside of the wall. It reports where it is."""
    corners = [np.r_[CENTRE + 135 * np.array(c), 35.0] for c in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    home = CENTRE + [-135, -100]
    legs = [Leg(np.r_[home, 35.0], radius=8), *[Leg(c, radius=12) for c in corners * 6], Leg(np.r_[home, 1.0], radius=2)]
    return Drone(id, np.r_[home, 1.0], np.zeros(3), start=2.0, cruise=8.0, legs=legs)


def make_missions(rng, site: Obstacles, deliveries: int, others: int) -> tuple[list[Drone], dict[int, int]]:
    """The drones, and which wing each smuggler flies to. Two of them come at once, from opposite sides."""
    houses = ((site.lo + site.hi) / 2)[8:, :2]
    drones, wings = [patrol(1, rng)], {}
    makers = [parcel, visitor]
    for i in range(others):
        drones.append(makers[i % 2](len(drones) + 1, rng, houses, rng.uniform(0, 70)))
    starts = np.sort(rng.uniform(3, 45, deliveries))
    side = rng.uniform(-np.pi, np.pi)
    pair = rng.integers(max(1, deliveries - 1))
    if deliveries > 1:
        starts[pair + 1] = starts[pair] + rng.uniform(0, 4)
    for i, start in enumerate(starts):
        opposite = {pair: side, pair + 1: side + np.pi}.get(i) if deliveries > 1 else None
        drone, wing = delivery(len(drones) + 1, rng, houses, start, opposite)
        drones.append(drone)
        wings[drone.id] = wing
    # Numbers say nothing about the job.
    names = rng.permutation(len(drones) - 1) + 2
    for drone, name in zip(drones[1:], names):
        if drone.id in wings:
            wings[-int(name)] = wings.pop(drone.id)
        drone.id = int(name)
    return sorted(drones, key=lambda d: d.id), {-k: w for k, w in wings.items()}


@dataclass(frozen=True)
class Intent:
    """What the system believes about one track. It never sees the truth."""

    verdict: Verdict  # a threat has raised an alarm, a friend is the prison's own drone
    hostile: float  # probability that it brings something to a wing
    danger: float  # the same, and more the sooner it arrives
    arrival: float  # seconds until it is over the wall, inf if it is not on its way
    wings: np.ndarray  # (4,): probability per wing. They add up to `hostile`
    origin: np.ndarray  # where it was first seen
    wing: int | None = None  # the wing that was named


@dataclass(frozen=True)
class Call:
    """What the system told the officers, first that a delivery is coming and then to which wing. It cannot take either back."""

    time: float
    track: int
    wing: int | None  # None for the alarm
    position: np.ndarray
    origin: np.ndarray


@dataclass(frozen=True)
class Outcome:
    """What a delivery or an alarm turned out to be, known only to the simulation."""

    time: float
    kind: str  # "in time", "late", "wrong wing", "missed" or "false alarm"
    drone: int | None
    wing: int | None  # where the drone went
    lead: float  # seconds from naming the wing until the drone was at the window
    position: np.ndarray


@dataclass(frozen=True)
class PrisonView:
    """The state of prison mode after one step, for the viewer and the scores."""

    building: np.ndarray  # what the wall encloses
    identities: dict[int, Intent]  # by track id
    intruders: frozenset[int]  # simulated drones, only for scoring and for showing the truth
    calls: tuple[Call, ...] = ()
    outcomes: tuple[Outcome, ...] = ()
    scores: dict[str, float] = field(default_factory=dict)
    asking: dict[int, int] = field(default_factory=dict)  # nobody answers here
    reach: float = 0.0  # the wall itself is the limit


class PrisonFlight(FlightSimulation):
    """The truth side: missions, landings, and what became of each call."""

    def __init__(self, *args, wings: dict[int, int], **kwargs):
        super().__init__(*args, **kwargs)
        self.building = WALL
        self.wings, self.intruders = wings, frozenset(wings)
        self.homes = {d.id: d.position[:2].copy() for d in self.targets}
        self.alarms: dict[int, Call] = {}  # by drone, only the first counts
        self.named: dict[int, Call] = {}
        self.outcomes: list[Outcome] = []
        self.crossed: dict[int, float] = {}  # when each smuggler came over the wall
        self.served: set[int] = set()  # smugglers that have been at their window

    @property
    def patrol(self) -> np.ndarray | None:
        """The prison's own drone reports its position."""
        return next((d.position for d in self.active if d.id == 1), None)

    def newcomer(self) -> Drone:
        houses = ((self.obstacles.lo + self.obstacles.hi) / 2)[8:, :2]
        drone = parcel(len(self.targets) + 1, self.rng, houses, self.time)
        self.homes[drone.id] = drone.position[:2].copy()
        return drone

    def advance(self, dt: float) -> None:
        super().advance(dt)
        for d in self.active:
            if d.id in self.intruders:
                if outside_wall(d.position) == 0:
                    self.crossed.setdefault(d.id, self.time)
                if d.id not in self.served and d.legs[0].hold and np.isfinite(d.arrived):
                    self.served.add(d.id)
                    self._deliver(d)
            if len(d.legs) == 1 and np.linalg.norm(d.position - d.legs[0].place) < 2.5:  # landed
                d.end = np.nextafter(self.time, -np.inf)
                self.poses.pop(d.id, None)
                self.forces.pop(d.id, None)

    def _deliver(self, drone: Drone) -> None:
        call, wing = self.named.get(drone.id), self.wings[drone.id]
        lead = drone.arrived - call.time if call else 0.0
        kind = ("missed" if call is None else "wrong wing" if call.wing != wing
                else "in time" if lead >= IN_TIME else "late")
        self.outcomes.append(Outcome(self.time, kind, drone.id, wing, lead, drone.position.copy()))

    def judge(self, calls: list[Call], owners: dict[int, int]) -> None:
        """`owners` says which drone each track follows. A second track of one drone belongs to the nearest."""
        for call in calls:
            id = owners.get(call.track)
            if id is None:
                gaps = {d.id: np.linalg.norm(d.position - call.position) for d in self.active}
                id = min(gaps, key=gaps.get, default=None)
                if id is not None and gaps[id] > MATCH:
                    id = None
            if id is None:
                wrong = call.wing is None  # the alarm of this track has been judged before
            else:
                # Tracks can swap their drones. Then the name of the wing is the first alarm for this drone.
                wrong = id not in self.alarms and id not in self.intruders
                self.alarms.setdefault(id, call)
                if call.wing is not None:
                    self.named.setdefault(id, call)
            if wrong:
                self.outcomes.append(Outcome(self.time, "false alarm", id, None, 0.0, call.position))

    def view(self, identities: dict[int, Intent], calls: list[Call]) -> PrisonView:
        kinds = [o.kind for o in self.outcomes]
        leads = [o.lead for o in self.outcomes if o.kind in ("in time", "late")]
        warnings = [max(0.0, time - self.alarms[id].time) if id in self.alarms else 0.0 for id, time in self.crossed.items()]
        launch = [np.linalg.norm(c.origin[:2] - self.homes[id]) for id, c in self.alarms.items() if id in self.intruders]
        scores = dict(
            deliveries=len(self.served), in_time=kinds.count("in time"), late=kinds.count("late"),
            wrong_wing=kinds.count("wrong wing"), missed=kinds.count("missed"), false_alarms=kinds.count("false alarm"),
            warning=float(np.mean(warnings)) if warnings else np.nan, lead=float(np.mean(leads)) if leads else np.nan,
            launch=float(np.median(launch)) if launch else np.nan)
        return PrisonView(self.building, identities, self.intruders, tuple(calls), tuple(self.outcomes), scores)


# How well the course of a drone fits a goal. Each second it adds up to FOCUS * (cos(angle to the goal) - 1).
FOCUS = 12.0
MEMORY = 0.97  # per second. Drones do not always fly straight
DELIVERY = 0.3  # share of drones that bring something, before anything is known
BRAKING = 5.0  # m/s^2, twice what drones use before they stop. So a drone d metres from its goal flies sqrt(5 d) at most
STEADY = 3.0  # m/s by which the speed may differ from that
DETOUR = 0.5  # legal pilots fly around the prison. So a goal behind it is this much less likely
ALARM = 0.75  # probability of a delivery that raises an alarm
NAME = 0.95  # share of that in one wing that names it


class Watch:
    """Reads the goal of each track from its course. Has the map and the tracks, but no access to the simulation."""

    def __init__(self, site: Obstacles):
        lo, hi = site.lo[:4], site.hi[:4]
        self.boxes = lo[:, :2], hi[:, :2]
        spots = np.linspace(0.1, 0.9, 5)
        goals = []
        for a, b in zip(lo[:, :2], hi[:, :2]):
            axis = int(np.argmax(b - a))
            for face in (a[1 - axis] - 5, b[1 - axis] + 5):
                place = np.empty((5, 2))
                place[:, axis], place[:, 1 - axis] = a[axis] + spots * (b - a)[axis], face
                goals.append(place)
        # Anybody else flies to some place outside the wall, or off the map.
        grid = np.stack(np.meshgrid(np.arange(-150, 1200, 50), np.arange(-150, 1200, 50)), axis=-1).reshape(-1, 2)
        grid = grid[outside_wall(grid) > 0]
        self.compound = Obstacles(*WALL)
        self.goals = np.concatenate([*goals, grid])
        self.wing = np.r_[np.repeat(np.arange(4), 10), np.full(len(grid), -1)]
        self.prior = np.log(np.where(self.wing >= 0, DELIVERY / 40, (1 - DELIVERY) / len(grid)))
        self.fits: dict[int, np.ndarray] = {}
        self.origins: dict[int, np.ndarray] = {}
        self.alarms: set[int] = set()
        self.named: dict[int, int] = {}
        self.fastest: dict[int, float] = {}
        self.calls: list[Call] = []
        self.identities: dict[int, Intent] = {}
        self.policy = "goals"

    def priority(self, track: Track) -> float:
        """Look more often at drones that may be on their way to a wing, until it is called."""
        intent = self.identities.get(track.id)
        if intent is None or self.policy != "goals":
            return 1.0
        return 0.3 if intent.verdict == "friend" else 0.7 + 2.5 * intent.danger * (intent.wing is None)

    def _straight(self, position, velocity) -> np.ndarray:
        """The simple rule to compare with: the first wing on a straight line, if it gets there soon."""
        wings = np.zeros(4)
        lo, hi = self.boxes
        step = np.where(np.abs(velocity) < 1e-6, 1e-6, velocity)
        a, b = (lo - position) / step, (hi - position) / step
        enter, leave = np.minimum(a, b).max(axis=1), np.maximum(a, b).min(axis=1)
        enter = np.where((enter <= leave) & (leave > 0), enter, np.inf)
        if np.isfinite(enter.min()):
            wings[enter.argmin()] = 1.0
        return wings

    def _nearest(self, position) -> np.ndarray:
        """The other simple rule: wait until it is over the wall, then name the wing next to it."""
        lo, hi = self.boxes
        near = np.linalg.norm(position - position.clip(lo, hi), axis=1).argmin()
        return np.eye(4)[near] * (outside_wall(position) == 0)

    def assess(self, time: float, dt: float, views: dict[int, "TrackView"], patrol: np.ndarray | None) -> list[Call]:
        """Update every track, and return the new calls."""
        new, self.identities = [], {}
        for id, track in views.items():
            position, velocity = track.position[:2], track.velocity[:2]
            origin = self.origins.setdefault(id, track.position)
            speed = np.linalg.norm(velocity)
            way = self.goals - position
            distance = np.linalg.norm(way, axis=1)
            # A goal that it has reached says nothing about where it goes next, and neither does hovering.
            aligned = np.where(distance > 25, way @ velocity / np.maximum(distance * speed, 1e-6), 1.0)
            fit = self.fits.get(id, np.zeros(len(self.goals)))
            fit = MEMORY**dt * fit + FOCUS * dt * min(1, speed / 8) * (aligned - 1)
            top = self.fastest[id] = max(speed, self.fastest.get(id, 0.0))
            # It brakes for its goal, and only there.
            fit -= dt * np.minimum(((speed - np.minimum(top, np.sqrt(BRAKING * distance))) / STEADY) ** 2 / 2, 4)
            self.fits[id] = fit
            score = self.prior + fit
            around = ~self.compound.clear(np.r_[position, 1.0], np.c_[self.goals, np.ones(len(self.goals))])
            score[around & (self.wing < 0)] += np.log(DETOUR)
            chance = np.exp(score - score.max())
            chance /= chance.sum()
            wings = np.bincount(self.wing[:40], chance[:40], minlength=4)
            if self.policy != "goals":
                wings = self._straight(position, velocity) if self.policy == "straight" else self._nearest(position)
            hostile = float(wings.sum())
            gap = outside_wall(position)
            nearest = position.clip(WALL[0, :2], WALL[1, :2])
            closing = velocity @ (nearest - position) / max(gap, 1e-6)
            arrival = 0.0 if gap == 0 else float(gap / closing) if closing > 1 else np.inf
            ours = patrol is not None and np.linalg.norm(track.position - patrol) < MATCH
            named = self.named.get(id)

            def call(wing):
                new.append(Call(time, id, wing, track.position.copy(), origin))

            if not ours:
                if id not in self.alarms and (hostile >= ALARM and (self.policy == "goals" or arrival < 15)):
                    self.alarms.add(id)
                    call(None)
                if self.policy == "waiting":  # until it stops over a wing
                    sure = gap == 0 and speed < 4
                else:
                    sure = wings.max() >= NAME * hostile
                if id in self.alarms and named is None and sure:
                    named = self.named[id] = int(wings.argmax())
                    call(named)
            verdict = "friend" if ours else "threat" if id in self.alarms else "unknown"
            danger = hostile * float(np.clip(1.5 - arrival / 40, 0, 1))
            self.identities[id] = Intent(verdict, 0.0 if ours else hostile, danger, arrival, wings, origin, named)
        self.calls += new
        return new
