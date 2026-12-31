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
MAST = 45.0  # height of the dishes
SITES = CENTRE + 140 * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])  # inside the wall, one in each corner
FLIGHT_BOX = np.array([[0.0, 0, 0], [1000, 1000, 90]])
MATCH = 30.0  # metres between a track and the drone it stands for


KINDS = ("wing", "wall", "tower", "block", "deck", "pillar", "bridge", "tree",
         "road", "roof", "mast", "sign", "crane", "canopy")


class Site(Obstacles):
    """The prison and the city around it. All boxes are solid for drones and dishes alike.

    kinds: one of KINDS per box. The four wings come first, then the four walls. Towers are high and blocks low.
    A deck is a piece of the elevated railway on its pillars, and a bridge joins two buildings high up, so drones
    can fly below both. A tree is its crown.
    """

    def __init__(self, lo, hi, kinds: tuple[str, ...]):
        super().__init__(lo, hi)
        self.kinds = tuple(kinds)


PITCH = 1000 / 15  # a five-block square for the prison leaves a street along each wall
LOTS = 15**2 - 5**2
VIADUCTS = (3, 12)  # streets occupied by trains or the expressway


def make_site(rng) -> Site:
    """Straight streets through the whole district, with the prison in the middle."""
    long, deep = 45.0, 8.0
    centres = CENTRE + 80 * np.array([[0, 1], [1, 0], [0, -1], [-1, 0]])
    half = np.array([[long, deep], [deep, long], [long, deep], [deep, long]])
    lo, hi = list(np.c_[centres - half, np.zeros(4)]), list(np.c_[centres + half, np.full(4, WING_HEIGHT)])
    (x0, y0, _), (x1, y1, top) = WALL
    lo.extend([[x0, y0, 0], [x0, y1 - 1.5, 0], [x0, y0, 0], [x1 - 1.5, y0, 0]])
    hi.extend([[x1, y0 + 1.5, top], [x1, y1, top], [x0 + 1.5, y1, top], [x1, y1, top]])
    kinds = ["wing"] * 4 + ["wall"] * 4

    def add(kind, a, b):
        kinds.append(kind)
        lo.append(a)
        hi.append(b)

    def span(kind, axis, start, end, across, half_width, bottom, top):
        a, b = [start, across - half_width], [end, across + half_width]
        if axis == 1:
            a.reverse()
            b.reverse()
        add(kind, [*a, bottom], [*b, top])

    # The rail yard is low and broad. The old town has courtyards, the business district towers.
    towers = {}
    for i, j in np.ndindex(15, 15):
        if 5 <= i < 10 and 5 <= j < 10:
            continue
        x, y = PITCH * (np.array([i, j]) + 0.5)
        yard = (i in (2, 3) or j in (2, 3)) and i + j < 12
        old = i > 9 and j < 8
        w, d = rng.uniform(14, 23, 2)
        lot = rng.random()
        if lot < 0.05:  # an open square
            for dx in (-15, 0, 15):
                add("tree", [x + dx - 4, y - 4, 3], [x + dx + 4, y + 4, rng.uniform(9, 17)])
            continue
        if lot < (0.13 if yard else 0.24 if old else 0.67):
            podium = rng.uniform(14, 35)
            add("tower", [x - w, y - d, 0], [x + w, y + d, podium])
            tall = rng.uniform(75, 190) + (100 if lot < 0.085 else 0)
            if w > 19 and rng.random() < 0.35:
                for side in (-1, 1):
                    a = x + side * w / 2
                    add("tower", [a - 7, y - d + 3, podium], [a + 7, y + d - 3, tall])
                    tall *= 0.72
                continue
            levels = np.linspace(podium, tall, rng.integers(2, 5))
            for z, top in zip(levels, levels[1:]):
                w, d = w - rng.uniform(1, 3), d - rng.uniform(1, 3)
                add("tower", [x - w, y - d, z], [x + w, y + d, top])
            towers[i, j] = len(lo) - 1
            if rng.random() < 0.55:
                add("mast", [x - 0.8, y - 0.8, tall], [x + 0.8, y + 0.8, tall + rng.uniform(8, 35)])
            continue

        height = rng.uniform(10, 23 if yard else 41)
        if yard or (lot < 0.77 and not old):
            add("block", [x - w, y - d, 0], [x + w, y + d, height])
            if rng.random() < 0.55:
                add("roof", [x - 8, y - 9, height], [x + 1, y - 2, height + rng.uniform(3, 8)])
            else:
                add("sign", [x - 11, y + d - 1, height], [x + 11, y + d, height + 10])
        else:
            # Leave a lane through the middle, sometimes closed at the far end.
            end = 12 if rng.random() < 0.55 else 22
            add("block", [x - 22, y - 22, 0], [x + end, y - 9, height])
            if end == 12:
                add("block", [x + end, y - 22, 0], [x + 22, y + 22, height + 5])
            if end == 22 or rng.random() < 0.75:
                add("block", [x - 22, y + 9, 0], [x + end, y + 22, height * 0.8])

        if rng.random() < 0.07:
            add("mast", [x - 2, y - 2, 0], [x + 2, y + 2, 68])
            left = x - (16 if i >= 10 else 42)
            span("crane", 0, left, left + 58, y, 2, 68, 71)
        if j not in (3, 12) and rng.random() < 0.25:
            curb = y - PITCH / 2 + 8
            add("tree", [x - 3, curb - 3, 2], [x + 3, curb + 3, rng.uniform(7, 11)])

    for (i, j), tower in towers.items():
        for axis, neighbour in enumerate(((i + 1, j), (i, j + 1))):
            a, b = tower, towers.get(neighbour)
            if b is None or rng.random() > 0.65:
                continue
            z = rng.uniform(60, min(hi[a][2], hi[b][2]) - 5)
            along = ((i, j)[1 - axis] + 0.5) * PITCH
            # Find the setbacks at the height of the walkway.
            while lo[a][2] > z:
                a -= 1
            while lo[b][2] > z:
                b -= 1
            span("bridge", axis, hi[a][axis], lo[b][axis], along, 3, z, z + 5)

    lines = (("deck", 0, 3, 19, 6, 6), ("deck", 1, 3, 28, 6, 6), ("road", 0, 12, 36, 8, 2))
    for kind, axis, street, z, width, depth in lines:
        y = street * PITCH
        for i in range(15):
            x = (i + 0.5) * PITCH
            span(kind, axis, i * PITCH, (i + 1) * PITCH, y, width, z, z + depth)
            span("pillar", axis, x - 2, x + 2, y, 2, 0, z)

    for j in (2, 5, 7, 9):
        for i in (11, 12, 13):
            x, y = (i + 0.5) * PITCH, j * PITCH
            add("canopy", [x - 18, y - 12, 5], [x + 18, y + 12, 6])
    return Site(lo, hi, tuple(kinds))


def outside_wall(points) -> np.ndarray:
    """Metres from the wall on the ground, 0 inside of it."""
    points = np.asarray(points, float)[..., :2]
    return np.linalg.norm(points - points.clip(WALL[0, :2], WALL[1, :2]), axis=-1)


def _streets(rng, side: int) -> np.ndarray:
    """Cross two rows of canyons on the way in. Keep turns off the viaducts."""
    gate = rng.integers(6, 10)
    streets = np.array([i for i in range(1, 15) if i not in VIADUCTS])

    def turn(start):
        gap = np.abs(streets - start)
        return rng.choice(streets[(gap >= 2) & (gap <= 4)])

    across = turn(gate)
    launch = turn(across)
    outer = rng.integers(1, 3)
    points = PITCH * np.array([[launch, outer], [across, outer], [across, 4], [gate, 4], [gate, 5]])
    return CENTRE + (points - CENTRE) @ np.linalg.matrix_power([[0, 1], [-1, 0]], side)


def _mission(id, rng, site, start, streets, height, cruise, wing=None, courier=False) -> Drone:
    """Both kinds of pilot use the same streets, below the trains or above the line."""
    home = np.r_[streets[0], 1.0]
    # Allow for rotor lag at right angles. Switching at full speed cuts through the next building.
    way = [Leg(np.r_[p, height], hold=1.2, radius=2.5) for p in streets[:-1]]
    if rng.random() < 0.45:
        if height > 30:
            roofs = (site.lo + site.hi) / 2
            near = np.linalg.norm(roofs[:, :2] - home[:2], axis=1) < PITCH
            pads = np.flatnonzero(near & (site.hi[:, 2] < height - 8) & (np.array(site.kinds) == "block"))
            places = np.c_[roofs[pads, :2], site.hi[pads, 2] + 1]
        else:
            places = home + PITCH * np.array([[i, j, 0] for i in (-0.5, 0.5) for j in (-0.5, 0.5)])
        free = site.inflated(5)
        for pad in rng.permutation(places):
            up = np.r_[pad[:2], height]
            corner = np.r_[home[0], pad[1], height]
            if not free.clear(way[0].place, corner[None])[0] or not free.clear(corner, up[None])[0]:
                continue
            if not free.clear(up, np.r_[pad[:2], pad[2] + 5][None])[0]:
                continue
            home = pad
            way[:0] = [Leg(p, hold=1.2, radius=2.5) for p in (up, corner)]
            break

    gate = streets[-1]
    inward = (gate - streets[-2]) / np.linalg.norm(gate - streets[-2])
    if wing is not None:
        # Climb clear of the wings before turning across the yard.
        high = max(23, height)
        way.append(Leg(np.r_[gate + 45 * inward, high], hold=1.0, radius=3))
        out = np.array([[0, 1], [1, 0], [0, -1], [-1, 0]])[wing]
        window = CENTRE + (80 + rng.choice([-13, 13])) * out + rng.uniform(-38, 38) * out[::-1]
        job = [Leg(np.r_[window, high], hold=1.0, radius=2.5),
               Leg(np.r_[window, rng.choice([4.0, 7.5, 11.0])], hold=rng.uniform(8, 15), radius=3),
               Leg(np.r_[window, high], radius=4)]
    elif courier:
        way.append(Leg(np.r_[gate, height], hold=1.2, radius=2.5))
        door = gate + rng.choice([-2, -1, 1, 2]) * PITCH * inward[::-1]
        job = [Leg(np.r_[door, height], hold=1.0, radius=3), Leg(np.r_[door, 4.0], hold=6, radius=3),
               Leg(np.r_[door, height], radius=4)]
    else:
        photo = gate + rng.uniform(0, 9) * inward
        job = [Leg(np.r_[photo, height], hold=rng.uniform(5, 15), radius=3)]
    legs = [*way, *job, *way[::-1], Leg(home, radius=2)]
    return Drone(id, home, np.zeros(3), start=start, cruise=cruise, agility=7.0, heading=rng.uniform(-np.pi, np.pi), legs=legs)


def _height(rng):
    return rng.uniform(12, 14) if rng.random() < 0.6 else rng.uniform(45, 53)


def patrol(id: int, rng) -> Drone:
    """The drone of the prison itself, along the inside of the wall. It reports where it is."""
    corners = [np.r_[CENTRE + 135 * np.array(c), 35.0] for c in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    home = CENTRE + [-135, -100]
    legs = [Leg(np.r_[home, 35.0], radius=8), *[Leg(c, radius=12) for c in corners * 6], Leg(np.r_[home, 1.0], radius=2)]
    return Drone(id, np.r_[home, 1.0], np.zeros(3), start=2.0, cruise=8.0, legs=legs)


def make_missions(rng, site: Site, deliveries: int, others: int) -> tuple[list[Drone], dict[int, int]]:
    """One pair comes from opposite sides. A courier meets one of them in the outer streets."""
    drones, wings = [patrol(1, rng)], {}
    side = rng.integers(4)
    start = rng.uniform(2, 17)
    for i in range(deliveries):
        if i == 1:
            side = (side + 2) % 4
        elif i > 1:
            side, start = rng.integers(4), rng.uniform(2, 19)
        streets = _streets(rng, side)
        height, cruise = _height(rng), rng.uniform(14, 23)
        id = len(drones) + 1
        wings[id] = int(rng.integers(4))
        drones.append(_mission(id, rng, site, start, streets, height, cruise, wings[id]))
        if i == 0 and others:
            cross = streets.copy()
            cross[[0, 1]] = streets[[1, 0]]
            cross[2] += cross[1] - streets[1]
            drones.append(_mission(id + 1, rng, site, start, cross, height - 2, cruise, courier=True))
            others -= 1
        if i == 0:
            start += rng.uniform(0, 4)
    for i in range(others):
        drones.append(_mission(len(drones) + 1, rng, site, rng.uniform(0, 45), _streets(rng, rng.integers(4)),
                               _height(rng), rng.uniform(14, 23), courier=bool(i % 2)))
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
        drone = _mission(len(self.targets) + 1, self.rng, self.obstacles, self.time, _streets(self.rng, self.rng.integers(4)),
                         _height(self.rng), self.rng.uniform(14, 23), courier=True)
        self.homes[drone.id] = drone.position[:2].copy()
        return drone

    def advance(self, dt: float) -> None:
        FlightSimulation.advance(self, dt)
        served = {id for _, id in self.breaches}
        for d in self.active:
            leg = d.legs[0]
            if (d.id in self.intruders - served and np.isfinite(d.arrived)
                    and leg.place[2] < WING_HEIGHT and outside_wall(leg.place) == 0):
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
MEMORY = 0.75  # per second. A turn in a canyon quickly changes the apparent destination
DELIVERY = 0.3  # share of drones that bring something, before anything is known
BRAKING = 5.0  # m/s^2, twice what drones use before they stop. So a drone d metres from its goal flies sqrt(5 d) at most
STEADY = 3.0  # m/s by which the speed may differ from that
DETOUR = 0.5  # legal pilots fly around the prison. So a goal behind it is this much less likely
# A course along a street fits many jobs. Even silence may just mean a broken radio.
LIMITS = -1.5, 1.8  # log odds contributed by the course
CERTAIN = 3.2  # log odds that make a track a threat, 96%
STOPPING = 5.5  # m/s^2. Allow for hard braking that a smoothed velocity has yet to show
OVERSHOOT = 4.0  # metres beyond the wall, plus twice the uncertainty in position
AIRSPACE = np.array([WALL[0], [*WALL[1, :2], FLIGHT_BOX[1, 2]]])


class Watch(Guard):
    """Asks drones who they are, and reads where they fly from their course. Has the map, but no access to the simulation."""

    ask_interval = 0.5  # get a second answer before it disappears behind the next block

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
                # Only the component towards the wall needs to brake. A fly-by may still be fast.
                stop = position + velocity * max(0, closing) / (2 * STOPPING)
                margin = OVERSHOOT + 2 * track.sigma
                if gap == 0 or np.all((WALL[0, :2] + margin < stop) & (stop < WALL[1, :2] - margin)):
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
