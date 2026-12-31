"""Prison mode: drones bring parcels to the cell windows at night. The dishes find them and have them taken out.

Every drone has a job: it takes off, flies a route, does something there, flies home and lands. The dishes stand
inside the wall, so a drone can come from any side.
"""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
from scipy.special import expit, logit

from .flight import Drone, FlightSimulation, Leg
from .guard import Evidence, Guard, GuardFlight, GuardView, Identity, approach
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
MATCH = 30.0  # metres between a track and the drone it stands for


KINDS = ("wing", "wall", "tower", "block", "deck", "pillar", "bridge", "tree")


class Site(Obstacles):
    """The prison and the city around it. All boxes are solid for drones and dishes alike.

    kinds: one of KINDS per box. The four wings come first, then the four walls. Towers are high and blocks low.
    A deck is a piece of the elevated railway on its pillars, and a bridge joins two buildings high up, so drones
    can fly below both. A tree is its crown.
    """

    def __init__(self, lo, hi, kinds: tuple[str, ...]):
        super().__init__(lo, hi)
        self.kinds = tuple(kinds)


def make_site(rng, houses: int = 24) -> Site:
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
    return Site(np.concatenate(lo), np.concatenate(hi), ("wing",) * 4 + ("wall",) * 4 + ("block",) * len(chosen))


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
class Intent(Identity):
    """What the system believes about one track. A friend is legal. It never sees the truth."""

    wings: np.ndarray = field(default_factory=lambda: np.zeros(4))  # probability per wing. They add up to `hostile`
    origin: np.ndarray = field(default_factory=lambda: np.zeros(3))  # where it was first seen
    ours: bool = False  # the prison's own drone


@dataclass(frozen=True)
class PrisonView(GuardView):
    """The state of prison mode after one step. A breach is a parcel at a window."""

    launches: dict[int, np.ndarray] = field(default_factory=dict)  # by track of a stopped smuggler: where it was first seen
    gaps: dict[int, float] = field(default_factory=dict)  # by track of a stopped smuggler: metres from the wall, in truth
    wings: dict[int, int] = field(default_factory=dict)  # by drone that got through: where it went


class PrisonFlight(GuardFlight):
    """The truth side: missions, landings, removals and deliveries."""

    def __init__(self, *args, wings: dict[int, int], **kwargs):
        super().__init__(*args, building=WALL, reach=0.0, intruders=wings, **kwargs)
        self.wings = wings
        self.homes = {d.id: d.position[:2].copy() for d in self.targets}
        self.launches: dict[int, np.ndarray] = {}
        self.gaps: dict[int, float] = {}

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
        FlightSimulation.advance(self, dt)
        served = {id for _, id in self.breaches}
        for d in self.active:
            if d.id in self.intruders - served and d.legs[0].hold and np.isfinite(d.arrived):
                self.breaches.append((self.time, d.id))
            if len(d.legs) == 1 and np.linalg.norm(d.position - d.legs[0].place) < 2.5:  # landed
                self._end(d)

    def _warning(self, drone: Drone) -> float:
        """Seconds to the wall at its cruising speed."""
        return float(outside_wall(drone.position) / drone.cruise)

    def remove(self, track: int, position: np.ndarray) -> None:
        drone = self._nearest(position)
        if drone is not None and drone.id in self.intruders - {id for _, id in self.breaches}:
            self.gaps[track] = float(outside_wall(drone.position))
        super().remove(track, position)

    def view(self, identities: dict[int, Intent], asking: dict[int, int], decisions: list[float]) -> PrisonView:
        caught = [r for r in self.removals if r.track in self.gaps]
        self.launches |= {r.track: identities[r.track].origin for r in caught if r.track not in self.launches}
        served, gaps = {id for _, id in self.breaches}, list(self.gaps.values())
        launch = [np.linalg.norm(self.launches[r.track][:2] - self.homes[r.drone]) for r in caught]
        scores = dict(
            stopped=len(caught), outside=sum(gap > 0 for gap in gaps), breaches=len(served),
            friends_removed=sum(r.friend for r in self.removals),
            empty_removals=sum(r.drone is None for r in self.removals),
            gap=float(np.mean(gaps)) if gaps else np.nan,
            warning=float(np.mean([r.warning for r in caught])) if caught else np.nan,
            launch=float(np.median(launch)) if launch else np.nan,
            decision=float(np.mean(decisions)) if decisions else np.nan)
        return PrisonView(self.building, self.reach, identities, asking, self.intruders, tuple(self.removals),
                          tuple(self.breaches), scores, dict(self.launches), dict(self.gaps), {id: self.wings[id] for id in served})


# How well the course of a drone fits a goal. Each second it adds up to FOCUS * (cos(angle to the goal) - 1).
FOCUS = 12.0
MEMORY = 0.97  # per second. Drones do not always fly straight
DELIVERY = 0.3  # share of drones that bring something, before anything is known
BRAKING = 5.0  # m/s^2, twice what drones use before they stop. So a drone d metres from its goal flies sqrt(5 d) at most
STEADY = 3.0  # m/s by which the speed may differ from that
DETOUR = 0.5  # legal pilots fly around the prison. So a goal behind it is this much less likely
LIMITS = -5.0, 4.0  # the log odds that the course can add
CERTAIN = 3.2  # log odds that make a track a threat, 96%
STOPPING = 2.5  # m/s^2, how hard a drone brakes. Whoever can no longer stop outside the wall is a threat
OVERSHOOT = 2.0  # metres inside the wall that its way must reach until then
AIRSPACE = np.array([WALL[0], [*WALL[1, :2], FLIGHT_BOX[1, 2]]])


class Watch(Guard):
    """Asks drones who they are, and reads where they fly from their course. Has the map, but no access to the simulation."""

    def __init__(self, site: Obstacles):
        super().__init__(AIRSPACE, 0.0)
        lo, hi = site.lo[:4], site.hi[:4]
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
        self.forbidden = Obstacles(WALL[0] + [OVERSHOOT, OVERSHOOT, 0], WALL[1] - [OVERSHOOT, OVERSHOOT, 0])
        self.goals = np.concatenate([*goals, grid])
        self.wing = np.r_[np.repeat(np.arange(4), 10), np.full(len(grid), -1)]
        self.prior = np.log(np.where(self.wing >= 0, DELIVERY / 40, (1 - DELIVERY) / len(grid)))
        self.fits: dict[int, np.ndarray] = {}
        self.fastest: dict[int, float] = {}

    def priority(self, track: Track) -> float:
        """Look more often at drones that may be on their way to a wing."""
        intent = self.identities.get(track.id)
        if intent is None or self.policy == "replies":
            return 1.0
        if intent.ours:
            return 0.3
        return 0.7 + 2.5 * intent.hostile * float(np.clip(1.5 - intent.arrival / 40, 0, 1))

    def course(self, id: int, track: "TrackView", dt: float = 0.25) -> np.ndarray:
        """The probability of each wing as the goal, from the course alone."""
        position, velocity = track.position[:2], track.velocity[:2]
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
        return np.bincount(self.wing[:40], chance[:40], minlength=4) / chance.sum()

    def assess(self, time: float, views: dict[int, "TrackView"], patrol: np.ndarray | None = None) -> dict[int, Intent]:
        gaps = {id: np.linalg.norm(t.position - patrol) for id, t in views.items()} if patrol is not None else {}
        ours = min(gaps, key=gaps.get, default=None)
        if ours is not None and gaps[ours] > MATCH:
            ours = None
        self.identities = {}
        for id, track in views.items():
            e = self.evidence.setdefault(id, Evidence(time, track.position))
            wings = self.course(id, track)
            likely = float(np.clip(wings.sum(), 1e-9, 1 - 1e-9))
            danger = 0.0 if id == ours else approach(track, self.building, self.reach)[0]
            position, velocity = track.position[:2], track.velocity[:2]
            gap = outside_wall(position)
            closing = velocity @ (position.clip(WALL[0, :2], WALL[1, :2]) - position) / max(gap, 1e-6)
            arrival = 0.0 if gap == 0 else float(gap / closing) if closing > 1 else np.inf
            odds = np.log(e.weights[2:].sum()) - np.log(e.weights[:2].sum())
            if self.policy != "replies":
                odds += np.clip(logit(likely) - logit(DELIVERY), *LIMITS)
                stop = position + velocity * np.linalg.norm(velocity) / (2 * STOPPING)
                if gap == 0 or not self.forbidden.clear(np.r_[position, 1.0], np.r_[stop, 1.0][None])[0]:
                    odds = max(odds, 2 * CERTAIN)  # nobody else may fly there
            hostile = 0.0 if id == ours else float(expit(odds))
            # Only a drone that is seen right now can be taken out, and never next to the prison's own.
            threat = gaps.get(id, np.inf) > MATCH and odds >= CERTAIN and track.unseen == 0
            verdict = "threat" if threat else "friend" if hostile <= 0.10 else "unknown"
            if verdict != "unknown" and not e.decided:
                self.decisions.append(time - e.first)
                e.decided = True
            self.identities[id] = Intent(
                verdict, hostile, danger, arrival, e.asked, e.reply,
                hostile * wings / likely, e.origin, id == ours)
        return self.identities
