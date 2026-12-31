import csv
from dataclasses import replace

import numpy as np
import pytest

from autotrack import AngularSensor, benchmark
from autotrack.city import DT, build_city
from autotrack.forecast import Paths, surroundings
from autotrack.obstacles import Obstacles
from autotrack.prison import KINDS, WING_HEIGHT, Watch, make_site, outside_wall
from autotrack.returns import outlook
from autotrack.session import Session, TrackView
from autotrack.sim import Flaws, Simulation, Target


def seen(position, velocity) -> TrackView:
    p, v = np.array(position, float), np.array(velocity, float)
    points = p + np.array([[1], [2]]) * v
    paths = Paths(np.ones(1), points[None], np.tile(np.eye(3), (1, 2, 1, 1)))
    return TrackView(p, v, np.eye(3), 1, (), frozenset(), 0, points, paths)


def fly(watch, start, end, speed=12.0, seconds=60.0, reply=None):
    """Show the watch a drone on a straight line that brakes at the end. Returns where it became a threat, if at all."""
    p, end = np.array(start, float), np.array(end, float)
    for step in range(round(seconds / DT)):
        gap = end - p
        distance = np.linalg.norm(gap)
        v = gap / max(distance, 1e-6) * min(speed, np.sqrt(2.5 * distance), distance / DT)
        if watch.assess(step * DT, {1: seen(p, v)})[1].verdict == "threat":
            return p
        if reply and step % 8 == 0:
            watch.evidence[1].update(step * DT, reply, 1)
        p = p + v * DT


@pytest.fixture
def watch():
    return Watch(make_site(np.random.default_rng(1)))


def test_all_the_boxes_are_real_and_the_bearing_index_misses_none():
    world, system = build_city(7, challenge="prison")
    site = world.obstacles
    assert len(site.kinds) == len(site.lo) == len(site.hi)
    assert site.kinds[:8] == ("wing",) * 4 + ("wall",) * 4
    assert set(site.kinds) == set(KINDS) and np.all(site.lo < site.hi)
    points = np.random.default_rng(10).uniform(*world.flight_box, (500, 3))
    for dish in system.sensors:
        rays = np.vstack([points, site.lo, site.hi])
        expected = np.isinf(site.first_hit(dish.position, rays))
        np.testing.assert_array_equal(dish.line_of_sight(rays), expected)


@pytest.mark.parametrize("seed", [7, 12])
def test_every_drone_does_its_job_and_lands_where_it_took_off(seed):
    world, system = build_city(seed, challenge="prison")
    assert len(world.targets) == 11 and len(world.intruders) == 4
    starts = {d.id: d.position.copy() for d in world.targets}
    flights = {d.id: [] for d in world.targets}
    for _ in range(round(270 / DT)):
        world.advance(DT)
        for id, (positions, _) in world.poses.items():
            flights[id].append(positions)
    assert {id for _, id in world.breaches} == world.intruders and {d.id for d in world.active} == {1}
    assert max(t for t, _ in world.breaches) < 140
    returns = 0
    for d in world.targets:
        flown = np.concatenate(flights[d.id])
        assert not world.obstacles.contains(flown).any()
        if d.id == 1:
            continue
        assert np.linalg.norm(d.position - starts[d.id]) < 3
        gap = outside_wall(flown)
        if d.id not in world.intruders:
            assert 0 < gap.min() < 20
            continue
        approach = flown[:np.argmax(gap == 0):5]
        visible = np.any([dish.line_of_sight(approach) for dish in system.sensors], axis=0)
        edges = np.diff(np.r_[False, ~visible, False].astype(int))
        start, end = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
        returns += np.sum((start > 0) & (end < len(visible)) & ((end - start) * DT >= 1))
    assert returns >= 6


def test_both_networks_see_the_open_air_under_a_bridge():
    bridge = Obstacles([520, 485, 20], [530, 515, 25])
    box = np.array([[0, 0, 0], [1000, 1000, 90]])
    p = np.array([[500, 500, z] for z in (12, 22, 32)])
    v = np.tile([20.0, 0, 0], (3, 1))
    ahead = surroundings(p, v, bridge, box)[:, 0]
    assert ahead == pytest.approx([1, 20 / 150, 1])
    blocked, _ = outlook(np.c_[p, v], np.ones((3, 6)), np.full(3, 20), np.ones(3), bridge, box)
    assert blocked.any(axis=1).tolist() == [False, True, False]


def test_recovered_id_keeps_its_radio_evidence(watch):
    _, system = build_city(5, challenge="prison")
    tracker = system.tracker
    wall = Obstacles([200, 420, 0], [210, 580, 100])
    sensor = AngularSensor((0, 500, 45), 1300, 2.5, 0.005, range_sigma=2, false_alarms=0.3, obstacles=wall)
    dropped = False
    for i in range(120):
        time = (i + 1) * DT
        point = np.array([[800 / 3, 275 + 15 * time, 45]])
        tracker.update(time, sensor, sensor.measure(point[sensor.in_view(point)]))
        views = {t.id: seen(t.position, t.velocity) for t in tracker.confirmed}
        identities = watch.assess(time, views)
        if i == 20:
            first, = views
            watch.evidence[first].update(time, "valid", 1)
        if i > 20 and not views:
            dropped = True
    assert dropped and list(identities) == [first]
    assert identities[first].reply == "valid" and identities[first].asked == 1


def test_roles_cannot_change_what_the_system_believes_or_asks():
    a, b = Session(1, challenge="prison"), Session(1, challenge="prison")
    b.sim.intruders = frozenset(range(2, 12)) - b.sim.intruders
    asked = 0
    for _ in range(round(30 / DT)):
        left, right = a.step(), b.step()
        assert left.guard.intruders != right.guard.intruders and left.guard.asking == right.guard.asking
        np.testing.assert_array_equal(left.aims, right.aims)
        assert left.guard.identities.keys() == right.guard.identities.keys()
        for id, intent in left.guard.identities.items():
            other = right.guard.identities[id]
            assert (intent.verdict, intent.hostile, intent.reply) == (other.verdict, other.hostile, other.reply)
        asked += len(left.guard.asking)
    assert asked


def test_smugglers_are_taken_out_and_each_is_counted_once():
    s, outside = Session(2, challenge="prison"), 0
    for _ in range(round(140 / DT)):
        snap, flying = s.step(), {d.id: d.position for d in s.sim.targets}
        prison = snap.guard
        assert not {r.track for r in prison.removals} & snap.tracks.keys()
        for r in prison.removals:
            if r.time == snap.time and r.drone in prison.intruders:
                outside += outside_wall(flying[r.drone]) > 0
    scores, caught = prison.scores, [r.drone for r in prison.removals if not r.friend and r.drone]
    assert len(caught) == len(set(caught)) == scores["stopped"] and set(caught) <= prison.intruders
    through = {id for _, id in prison.breaches}
    assert set(caught) | through == prison.intruders and scores["breaches"] == len(through)
    assert scores["outside"] == outside >= 3
    assert prison.launches.keys() == prison.gaps.keys() == {r.track for r in prison.removals if r.drone in caught}


def test_deliveries_and_mistakes_are_counted():
    sim, _ = build_city(3, challenge="prison")
    a, b, c, _ = sorted(sim.intruders)
    other = next(d.id for d in sim.targets if d.id not in sim.intruders and d.id != 1)
    drones = {d.id: d for d in sim.targets}
    for d in sim.targets:
        d.start, d.position = 0.0, np.array([80.0 * d.id, 0, 50])
    drones[a].position, drones[b].position = np.array([500.0, 651, 40]), np.array([500.0, 351, 40])
    sim.breaches.append((0.0, c))
    identities = Watch(sim.obstacles).assess(0, {id: seen(drones[id].position, [0, 0, 0]) for id in (a, b, c, other)})
    for id in (a, b, c, other):
        sim.remove(id, drones[id].position + [0, -2, 0])  # tracks are not exact. These two are on the other side of the wall
    view = sim.view(identities, {}, [])
    scores = view.scores
    assert view.gaps == {a: 1, b: 0} and view.launches.keys() == {a, b}
    assert [scores[k] for k in ("stopped", "outside", "breaches", "friends_removed")] == [2, 1, 1, 1]


def test_a_drone_that_cannot_stop_before_the_wall_is_a_threat_whatever_it_answers(watch):
    place = fly(watch, [500, 950, 40], [500, 593, 40], reply="valid")
    assert 0 < outside_wall(place) < 40


@pytest.mark.parametrize("position, velocity, verdict", [
    ([648, 660, 40], [9, -9, 0], "unknown"),  # passes the corner
    ([500, 680, 40], [10, -21, 0], "threat"),  # comes in at an angle
    ([500, 680, 40], [10, -11, 0], "unknown"),  # can still brake
    ([500, 680, 40], [5, -5, 0], "unknown"),
])
def test_the_whole_way_until_it_stops_counts(watch, position, velocity, verdict):
    assert (watch.assess(0, {1: seen(position, velocity)})[1].verdict == "threat") == (verdict == "threat")


def test_silence_alone_cannot_tell_a_broken_transponder_from_a_smuggler(watch):
    assert fly(watch, [500, 950, 40], [500, 660, 40], reply="silent") is None


def test_a_wrong_reply_can_stop_a_smuggler_in_a_brief_sighting(watch):
    assert outside_wall(fly(watch, [500, 950, 40], [500, 593, 40], seconds=1, reply="wrong")) > 250


@pytest.mark.parametrize("start, end", [
    ([100, 720, 40], [900, 720, 40]),  # past the wall
    ([100, 100, 40], [250, 450, 40]),  # stops well before it
    ([500, 950, 40], [500, 676, 40]),  # flies straight up to it for a picture
])
def test_a_harmless_drone_that_answers_is_left_alone(watch, start, end):
    assert fly(watch, start, end, reply="valid") is None


def test_the_patrol_and_whatever_is_next_to_it_are_not_shot_at(watch):
    patrol = np.array([500.0, 593, 35])
    views = {1: seen(patrol + [2, 0, 0], [8, 0, 0]), 2: seen(patrol + [20, 0, 0], [8, 0, 0]), 3: seen(patrol + [50, 0, 0], [8, 0, 0])}
    found = watch.assess(0, views, patrol)
    assert [found[i].verdict for i in (1, 2, 3)] == ["friend", "unknown", "threat"]
    assert [found[i].ours for i in (1, 2, 3)] == [True, False, False]
    assert watch.assess(1, views, None)[1].verdict == "threat"


def test_only_a_drone_that_is_seen_can_be_taken_out(watch):
    inside = seen([500, 593, 35], [0, 0, 0])
    found = watch.assess(0, {1: inside, 2: replace(inside, unseen=0.25)})
    assert [found[i].verdict for i in (1, 2)] == ["threat", "unknown"]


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
    jobs = [("prison", 2)]
    scores = benchmark.run(jobs[0], guard_policy="behaviour", duration=85)
    assert scores["stopped"] > 0
    path = tmp_path / "prison.csv"
    benchmark.save_scores(path, jobs, [scores], "director", "behaviour")
    with path.open() as file:
        row, = csv.DictReader(file)
    assert row["policy"] == "director-behaviour"
    for key in benchmark.PRISON_COLUMNS:
        assert float(row[key]) == scores[key]
