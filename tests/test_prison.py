import csv

import numpy as np
import pytest

from autotrack import AngularSensor, benchmark
from autotrack.city import DT, build_city
from autotrack.prison import IN_TIME, WING_HEIGHT, Call, Watch, _around, make_site, outside_wall
from autotrack.session import Session, TrackView
from autotrack.sim import Flaws, Simulation, Target


def seen(position, velocity) -> TrackView:
    return TrackView(np.array(position, float), np.array(velocity, float), np.eye(3), 1, (), frozenset(), 0, None, None)


def fly(watch, start, end, speed=12.0, seconds=60.0, id=1):
    """Show the watch a drone on a straight line that brakes at the end. Returns the calls."""
    p, end = np.array(start, float), np.array(end, float)
    for step in range(round(seconds / DT)):
        gap = end - p
        distance = np.linalg.norm(gap)
        v = gap / max(distance, 1e-6) * min(speed, np.sqrt(2.5 * distance), distance / DT)
        watch.assess(step * DT, DT, {id: seen(p, v)}, None)
        p = p + v * DT
    return watch.calls


@pytest.fixture
def watch():
    return Watch(make_site(np.random.default_rng(1)))


@pytest.mark.parametrize("seed", [800, 7, 12])
def test_every_drone_does_its_job_and_lands_where_it_took_off(seed):
    world, _ = build_city(seed, challenge="prison")
    assert len(world.targets) == 11 and len(world.intruders) == 4
    starts = {d.id: d.position[:2].copy() for d in world.targets}
    visited = {d.id: False for d in world.targets}
    for _ in range(round(260 / DT)):
        world.advance(DT)
        for d in world.active:
            visited[d.id] |= bool(outside_wall(d.position) == 0)
            assert not world.obstacles.contains(d.position[None]).any()
    assert {id for id, inside in visited.items() if inside} == world.intruders | {1}  # 1 is the patrol
    assert world.served == world.intruders and {d.id for d in world.active} == {1}
    for d in world.targets[1:]:
        assert np.linalg.norm(d.position[:2] - starts[d.id]) < 5 and d.position[2] < 5


def test_roles_cannot_change_what_the_system_believes():
    a, b = Session(801, challenge="prison"), Session(801, challenge="prison")
    b.sim.intruders = frozenset(range(2, 12)) - b.sim.intruders
    b.sim.wings = {id: 0 for id in b.sim.intruders}
    for _ in range(round(40 / DT)):
        left, right = a.step(), b.step()
        assert left.guard.intruders != right.guard.intruders
        np.testing.assert_array_equal(left.aims, right.aims)
        assert left.guard.identities.keys() == right.guard.identities.keys()
        for id, intent in left.guard.identities.items():
            assert (intent.verdict, intent.hostile, intent.wing) == tuple(
                getattr(right.guard.identities[id], name) for name in ("verdict", "hostile", "wing"))
    assert [(c.time, c.track, c.wing) for c in a.watch.calls] == [(c.time, c.track, c.wing) for c in b.watch.calls] != []


def test_every_delivery_and_every_wrong_alarm_is_counted_once():
    s = Session(802, challenge="prison")
    for _ in range(round(90 / DT)):
        prison = s.step().guard
    scores, kinds = prison.scores, [o.kind for o in prison.outcomes]
    served = [o.drone for o in prison.outcomes if o.kind != "false alarm"]
    assert len(served) == len(set(served)) == scores["deliveries"] == 4 and set(served) == prison.intruders
    assert sum(scores[k] for k in ("in_time", "late", "wrong_wing", "missed")) == 4
    assert scores["false_alarms"] == kinds.count("false alarm")
    assert scores["in_time"] >= 2 and scores["warning"] > 5
    for o in prison.outcomes:
        assert (o.kind == "in time") <= (o.lead >= IN_TIME)
    alarms = [c.track for c in prison.calls if c.wing is None]
    named = [c.track for c in prison.calls if c.wing is not None]
    assert len(alarms) == len(set(alarms)) and len(named) == len(set(named)) and set(named) <= set(alarms)


def test_a_drone_that_flies_to_a_window_raises_an_alarm_and_then_names_the_wing(watch):
    calls = fly(watch, [500, 950, 40], [500, 593, 40])
    assert [c.wing for c in calls] == [None, 0]
    assert outside_wall(calls[0].position) > 30 and calls[0].time < calls[1].time
    np.testing.assert_array_equal(calls[0].origin, [500, 950, 40])


@pytest.mark.parametrize("start, end", [
    ([100, 720, 40], [900, 720, 40]),  # past the wall
    ([100, 100, 40], [250, 450, 40]),  # stops well before it
])
def test_a_drone_that_passes_or_stops_outside_raises_no_alarm(watch, start, end):
    assert fly(watch, start, end) == []


def test_the_patrol_is_known_by_its_reported_position(watch):
    inside = seen([500, 593, 35], [8, 0, 0])
    for step in range(80):
        watch.assess(step * DT, DT, {1: inside, 2: inside}, None if step > 40 else np.array([505, 593, 35]))
        if step <= 40:
            assert watch.identities[1].verdict == "friend" and not watch.calls
    assert watch.identities[1].verdict != "friend"


def test_simple_rules_name_the_wing_ahead_or_wait_until_it_stops(watch):
    watch.policy = "straight"
    watch.assess(0, DT, {1: seen([500, 750, 40], [0, -12, 0])}, None)
    assert [c.wing for c in watch.calls] == [None, 0]
    other = Watch(make_site(np.random.default_rng(1)))
    other.policy = "waiting"
    other.assess(0, DT, {1: seen([500, 660, 40], [0, -12, 0])}, None)
    assert other.calls == []
    other.assess(1, DT, {1: seen([500, 640, 40], [0, -12, 0])}, None)
    other.assess(2, DT, {1: seen([500, 593, 40], [0, -1, 0])}, None)
    assert [c.wing for c in other.calls] == [None, 0]


def test_calls_are_judged_by_the_wing_and_by_the_time_left():
    sim, _ = build_city(803, challenge="prison")
    sim.time = 100.0
    smugglers, other = sorted(sim.intruders), next(d for d in sim.targets if d.id not in sim.intruders and d.id != 1)
    drones = {d.id: d for d in sim.targets}
    for i, d in enumerate(sim.targets):
        d.position = np.array([80.0 * i, 0, 50])

    def call(id, time, wing):
        return Call(time, id, wing, drones[id].position, drones[id].position)

    a, b, c, d = smugglers
    owners = {id: id for id in drones}
    sim.judge([call(id, 80, None) for id in smugglers[:2]] + [call(other.id, 80, None), call(other.id, 81, None)], owners)
    sim.judge([call(a, 99.8 - IN_TIME, sim.wings[a]), call(b, 100 - IN_TIME, sim.wings[b])], owners)
    sim.judge([call(c, 80, (sim.wings[c] + 1) % 4)], owners)  # its first alarm went to another drone
    sim.judge([Call(90, 99, None, np.array([500.0, 500, 300]), np.zeros(3))], owners)  # nothing is there
    for id in smugglers:
        drones[id].arrived = 99.9  # between two steps
        sim._deliver(drones[id])
    assert [o.kind for o in sim.outcomes] == ["false alarm"] * 2 + ["in time", "late", "wrong wing", "missed"]
    assert sim.alarms.keys() == {a, b, c, other.id}
    scores = sim.view({}, []).scores
    assert [scores[k] for k in ("false_alarms", "in_time", "late", "wrong_wing", "missed")] == [2, 1, 1, 1, 1]


def test_calls_go_to_the_drone_that_the_track_follows():
    sim, _ = build_city(803, challenge="prison")
    a, b = sorted(sim.intruders)[:2]
    drones = {d.id: d for d in sim.targets}
    for d in sim.targets:
        d.start, d.position = 0.0, np.array([900.0, 80 * d.id, 50])
    drones[a].position, drones[b].position = np.array([400.0, 0, 50]), np.array([410.0, 0, 50])
    places = {21: np.array([401.0, 0, 50]), 22: np.array([404.0, 0, 50])}  # both are nearest to the first drone
    sim.judge([Call(0, track, None, p, p) for track, p in places.items()], {21: a, 22: b})
    assert sim.alarms.keys() == {a, b} and not sim.outcomes
    sim.judge([Call(0, 23, None, places[21], places[21])], {21: a, 22: b})  # a ghost of a known drone
    assert not sim.outcomes


@pytest.mark.parametrize("a, b", [([500, 100], [500, 680]), ([667, 670], [100, 500]), ([200, 900], [670, 667])])
def test_legal_pilots_keep_out_of_the_prison(a, b):
    a, b = np.array(a, float), np.array(b, float)
    way = [a, *_around(a, b, 45), b]
    flown = np.concatenate([p + np.linspace(0, 1, 500)[:, None] * (q - p) for p, q in zip(way, way[1:])])
    assert outside_wall(flown).min() > min(45, outside_wall(a), outside_wall(b)) - 2


def test_drones_near_the_ground_or_a_wall_are_harder_to_see():
    def share(position, low):
        sim = Simulation([Target(1, np.array(position, float), np.zeros(3))], seed=1, flaws=Flaws(low=low))
        site = make_site(np.random.default_rng(1))
        dish = AngularSensor((390, 390, 18), 1300, 1.0, 0.01, pd=0.9, obstacles=site, range_sigma=3, false_alarms=0)
        way = np.array(position) - dish.position
        dish.pointing[:] = np.arctan2(way[1], way[0]), np.arctan2(way[2], np.hypot(*way[:2]))
        hits = 0
        for _ in range(1500):
            hits += len(sim.scan(dish))
            sim.advance(0.25)
        return hits / 1500

    away, wall, ground = [450, 450, 40], [500, 436, WING_HEIGHT], [450, 450, 5]
    assert share(away, 0.4) == share(away, 0)
    for place in (wall, ground):
        assert share(place, 0.4) == pytest.approx(0.6 * share(place, 0), abs=0.05)


def test_prison_benchmark_saves_its_scores(tmp_path):
    jobs = [("prison", 800)]
    scores = benchmark.run(jobs[0], prison_policy="waiting", duration=70)
    assert scores["deliveries"] > 0 and scores["warning"] == 0
    path = tmp_path / "prison.csv"
    benchmark.save_scores(path, jobs, [scores], "director", prison_policy="waiting")
    with path.open() as file:
        row, = csv.DictReader(file)
    assert row["policy"] == "director-waiting"
    for key in benchmark.PRISON_COLUMNS:
        assert float(row[key]) == scores[key]
