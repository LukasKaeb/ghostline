"""The 3D scenario: drones fly among tall buildings, watched by four dishes at the corners.

Each challenge adds one thing that makes tracking hard. The tracker is never told which one it faces.
"""

from dataclasses import dataclass
from math import floor

import numpy as np
from scipy.sparse.csgraph import dijkstra

from .director import Director
from .filter import Kinematic, Switching, Wandering
from .flight import CLEARANCE, Drone, FlightSimulation
from . import prison
from .guard import GuardFlight
from .obstacles import Obstacles
from .placement import place_dishes
from .returns import Returns
from .sensors import AngularSensor
from .sim import Flaws
from .system import TrackingSystem
from .tracker import Tracker

SIZE, HEIGHT = 1000.0, 400.0
DT = 0.25  # time between scans
DISH_HEIGHT = 35.0
FLIGHT_BOX = np.array([[80, 80, 40], [920, 920, 240]], float)


@dataclass(frozen=True)
class Challenge:
    """What the simulation is like. The window can change some of it."""

    title: str
    drones: int = 6
    arrivals: int = 2
    formation: str | None = None  # "pairs" weave around each other, a "swarm" stays close together
    cruise: tuple[float, float] = (8.0, 16.0)
    patience: float = np.inf  # seconds until a drone changes course on the way
    agility: float = 5.0
    racing: float = 0.0  # share of racing drones. The rest are camera drones, and the three lines above are about them
    buildings: int = 11
    building_heights: tuple[float, float] = (90.0, 250.0)
    ceiling: float = FLIGHT_BOX[1, 2]
    wind: float = 4.0  # m/s, plus gusts
    dishes: int = 4
    placed: bool = False  # the dishes stand where they see the most, and not at the corners
    flaws: Flaws = Flaws()
    intruders: int = 0
    reach: float = 0.0
    deliveries: int = 0  # drones that bring parcels to a prison. Then `drones` are the others
    seconds: float = 70.0  # how long a run takes in the benchmark


RACING = {"cruise": (20.0, 40.0), "patience": 6.0, "agility": 14.0}
CHALLENGES = {
    "city": Challenge("Normal flight"),
    "maze": Challenge("Low flight among more buildings", buildings=15, building_heights=(150, 250), ceiling=100),
    "crossing": Challenge("Pairs that keep crossing", arrivals=0, formation="pairs", flaws=Flaws(merge=2)),
    "swarm": Challenge("Swarm in close formation", arrivals=0, formation="swarm", flaws=Flaws(merge=2)),
    "evasive": Challenge("Fast drones that dodge", cruise=(14, 20), patience=2.5, agility=8.0),
    "fast": Challenge("Fast racing drones", racing=1),
    "crowd": Challenge("Twenty drones", drones=16, arrivals=4),
    "clutter": Challenge("Ten times the false alarms", flaws=Flaws(false_alarms=3)),
    "weak": Challenge("Dishes miss half of the drones", flaws=Flaws(pd=0.45)),
    "glint": Challenge("Every seventh reading is far off", flaws=Flaws(glint=0.15)),
    "misaligned": Challenge("Dishes that point slightly wrong", flaws=Flaws(bias=2.5)),
    "outage": Challenge("Dishes that fail unnoticed", flaws=Flaws(outages=((0, 15, 45), (2, 40, 70)))),
    "guard": Challenge("Guard a building", drones=4, arrivals=1, racing=0.5, placed=True, intruders=6, reach=40),
    "prison": Challenge("Prison at night", drones=6, arrivals=0, buildings=prison.LOTS, deliveries=4, seconds=140, flaws=Flaws(low=0.4)),
    "storm": Challenge(
        "A bit of everything", drones=8, arrivals=2, formation="pairs", cruise=(12, 20), patience=8,
        flaws=Flaws(pd=0.7, false_alarms=1, bias=1.2, glint=0.05, merge=2, outages=((1, 25, 45),))),
}


def make_buildings(rng, count: int = 11, heights: tuple[float, float] = (90, 250)) -> Obstacles:
    """Buildings on a street grid, with some lots left empty."""
    lots = np.stack(np.meshgrid([200, 400, 600, 800], [200, 400, 600, 800]), axis=-1).reshape(-1, 2)
    centres = lots[rng.permutation(len(lots))[:count]] + rng.uniform(-12, 12, (count, 2))
    half = rng.uniform(30, 48, (count, 2))
    return Obstacles(np.c_[centres - half, np.zeros(count)], np.c_[centres + half, rng.uniform(*heights, count)])


def make_drone(
    id: int, rng, buildings: Obstacles, arriving: bool = False, start: float = 0.0, challenge: Challenge = CHALLENGES["city"],
    racing: bool | None = None,
) -> Drone:
    """Starts hovering inside the city, or outside it if the drone is `arriving`. The challenge decides the type if `racing` is None."""
    if racing is None:
        racing = floor(id * challenge.racing) > floor((id - 1) * challenge.racing)  # spreads them evenly
    skill = RACING if racing else {name: getattr(challenge, name) for name in RACING}
    keep_out = buildings.inflated(CLEARANCE)
    while True:
        position = rng.uniform(FLIGHT_BOX[0], [*FLIGHT_BOX[1, :2], challenge.ceiling])
        if arriving:
            side = rng.integers(2)
            position[side] = rng.choice([-60.0, SIZE + 60.0])
        if not keep_out.contains(position[None])[0]:
            break
    return Drone(id, position, np.zeros(3), start=start, cruise=rng.uniform(*skill["cruise"]),
                 heading=rng.uniform(-np.pi, np.pi), patience=skill["patience"], agility=skill["agility"], racing=racing)


def form_up(drones: list[Drone], formation: str, rng) -> None:
    """Pairs: the second drone swings from side to side of the first. Swarm: a grid 14 m apart."""
    leaders = drones[::2] if formation == "pairs" else drones[:1]
    for i, drone in enumerate(drones):
        if any(drone is leader for leader in leaders):
            continue
        if formation == "pairs":
            leader = drones[i - 1]
            across, phase, rate = rng.uniform(-np.pi, np.pi), rng.uniform(-np.pi, np.pi), rng.uniform(0.4, 0.7)

            def offset(time, across=across, phase=phase, rate=rate):
                return np.array([*(35 * np.sin(rate * time + phase) * np.array([np.cos(across), np.sin(across)])), 4.0])
        else:
            leader = drones[0]
            place = 14.0 * np.array([-(i // 2 + i % 2) / 2, (i // 2) * (-1) ** i, i % 2 * 0.5])

            def offset(time, place=place):
                return place
        drone.leader, drone.offset = leader, offset
        drone.cruise = 1.3 * leader.cruise
        drone.position = leader.position + offset(0.0)


def protected(buildings: Obstacles) -> int:
    centres = (buildings.lo[:, :2] + buildings.hi[:, :2]) / 2
    return int(np.argmin(np.linalg.norm(centres - SIZE / 2, axis=1)))


def add_intruders(drones: list[Drone], rng, buildings: Obstacles, challenge: Challenge) -> None:
    """Route incoming drones through the street intersections to the central building."""
    goal = protected(buildings)
    centre = (buildings.lo[goal] + buildings.hi[goal]) / 2
    others = np.arange(len(buildings.lo)) != goal
    walls = Obstacles(buildings.lo[others], buildings.hi[others]).inflated(CLEARANCE)
    streets = np.arange(100, SIZE, 200)
    corners = np.stack(np.meshgrid(streets, streets), axis=-1).reshape(-1, 2)
    for i in range(challenge.intruders):
        drone = make_drone(len(drones) + 1, rng, buildings, arriving=True, challenge=challenge, racing=True)
        # Some stay low, others approach just above the roof line.
        z = rng.uniform(FLIGHT_BOX[0, 2] + 5, min(challenge.ceiling, buildings.hi[goal, 2] + 20))
        drone.position[2] = z
        points = np.vstack([drone.position, np.c_[corners, np.full(len(corners), z)], [*centre[:2], z]])
        distances = np.linalg.norm(points[:, None] - points, axis=2)
        clear = np.array([walls.clear(p, points) for p in points])
        length, previous = dijkstra(distances * clear, indices=0, return_predecessors=True)
        j = len(points) - 1
        while j:
            drone.route.insert(0, points[j])
            j = previous[j]
        # Spread arrivals through the run, leaving time to brake at corners.
        drone.cruise = max(rng.uniform(15, 34), length[-1] / 48)
        travel = length[-1] / drone.cruise + 3 * (len(drone.route) - 1)
        drone.start = max(0, 27 + 37 * i / max(1, challenge.intruders - 1) - travel)
        drones.append(drone)


def _city(rng, c: Challenge) -> tuple[Obstacles, list[Drone]]:
    buildings = make_buildings(rng, max(1, c.buildings) if c.intruders else c.buildings, c.building_heights)
    drones = [make_drone(i + 1, rng, buildings, challenge=c) for i in range(c.drones)]
    if c.formation:
        form_up(drones, c.formation, rng)
    drones += [
        make_drone(c.drones + 1 + i, rng, buildings, arriving=True, start=20.0 + 15 * i, challenge=c)
        for i in range(c.arrivals)]
    if c.intruders:
        add_intruders(drones, rng, buildings, c)
    return buildings, drones


def build_city(
    seed: int, director_type: type[Director] = Director, challenge: str | Challenge = "city",
) -> tuple[FlightSimulation, TrackingSystem]:
    rng, c = np.random.default_rng(seed), CHALLENGES.get(challenge, challenge)
    if c.deliveries:
        buildings = prison.make_site(rng)
        drones, wings = prison.make_missions(rng, buildings, c.deliveries, c.drones)
    else:
        buildings, drones = _city(rng, c)
    flight_box = prison.FLIGHT_BOX if c.deliveries else [FLIGHT_BOX[0], [*FLIGHT_BOX[1, :2], c.ceiling]]
    sites = ((0, 0, 0.8), (SIZE, 0, 2.4), (SIZE, SIZE, -2.4), (0, SIZE, -0.8))[: c.dishes]
    height = DISH_HEIGHT
    if c.deliveries:  # they start by looking away from each other
        height = prison.MAST
        sites = [(x, y, np.arctan2(y - SIZE / 2, x - SIZE / 2)) for x, y in prison.SITES[: c.dishes]]
    elif c.placed or c.intruders:  # they start by looking at the centre
        sites = [(x, y, np.arctan2(SIZE / 2 - y, SIZE / 2 - x))
                 for x, y in place_dishes(c.dishes, buildings, SIZE, DISH_HEIGHT, flight_box)]
    dishes = [
        AngularSensor(
            (x, y, height), max_range=1300, fov=np.radians(30), range_sigma=3, angle_sigma=np.radians(0.5),
            slew_rate=np.radians(90), pointing=(azimuth, 0.2), pd=0.9, false_alarms=0.3, obstacles=buildings)
        for x, y, azimuth in sites
    ]
    # Drones climb slowly. Gusts hardly move them off a straight course, but a turn soon changes all of the velocity.
    speed = (10.0, 10.0, 3.0)
    returns = Returns(buildings, flight_box)
    if c.deliveries:
        # Frequent corners shorten the straight runs. Several drones may reappear in the same scan,
        # so bound the work of replaying each gap.
        director = director_type(flight_box, cells=8, aims=5, lookahead=1.5, arrival_rate=0.4)
        motion = Switching(Kinematic(3, 1.5, (speed,)), Wandering(3, (5.0, 5.0, 2.0), (speed,), memory=4.0), times=(5.0, 4.0))
        tracker = Tracker(motion, lost_sigma=40, confirm_hits=2, coast_time=3.0, returns=returns, paths=32, max_missed=24)
    else:
        director = director_type([[0, 0, 0], [SIZE, SIZE, 300]], cells=12, aims=5)
        motion = Switching(Kinematic(3, 0.5, (speed,)), Wandering(3, (7.0, 7.0, 2.0), (speed,), memory=4.0))
        tracker = Tracker(motion, lost_sigma=40, returns=returns)
    wind = c.wind * np.array([1, 0.375, 0])
    if c.deliveries:
        for dish in dishes:
            buildings.index(dish.position)
        sim = prison.PrisonFlight(drones, buildings, flight_box, seed=seed, wind=wind, flaws=c.flaws, wings=wings)
    elif c.intruders:
        goal = protected(buildings)
        building = np.array([buildings.lo[goal], buildings.hi[goal]])
        sim = GuardFlight(drones, buildings, flight_box, seed=seed, wind=wind, flaws=c.flaws, building=building, reach=c.reach)
    else:
        sim = FlightSimulation(drones, buildings, flight_box, seed, wind, flaws=c.flaws)
    return sim, TrackingSystem(tracker, dishes, director)
