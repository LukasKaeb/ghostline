import csv
from dataclasses import replace

import numpy as np
import pytest

from autotrack import AngularSensor, Obstacles
from autotrack import benchmark
from autotrack.city import DT, build_city
from autotrack.forecast import Paths
from autotrack.guard import Evidence, Guard, distance
from autotrack.session import Session, TrackView


def test_intruders_take_different_routes_and_breach_without_intervention():
    world, system = build_city(800, challenge="guard")
    centres = (world.obstacles.lo + world.obstacles.hi) / 2
    nearest = np.linalg.norm(centres[:, :2] - 500, axis=1).argmin()
    np.testing.assert_array_equal(world.building.mean(axis=0), centres[nearest])
    assert any(0 < s.position[0] < 1000 or 0 < s.position[1] < 1000 for s in system.sensors)
    incoming = [d for d in world.targets if d.id in world.intruders]
    assert len(incoming) == 6 and len(world.targets) == 11
    assert all(np.any((d.position[:2] < 0) | (d.position[:2] > 1000)) for d in incoming)
    assert len({len(d.route) for d in incoming}) > 1
    assert max(d.start for d in incoming) > 30
    for _ in range(round(70 / DT)):
        world.advance(DT)
        assert not world.obstacles.contains([d.position for d in world.active]).any()
    assert {id for _, id in world.breaches} == world.intruders
    assert all(distance(d.position, world.building) <= world.reach for d in incoming)
    assert all(d.id not in world.intruders for d in world.active)


def test_roles_cannot_change_tracking_steering_or_identity_given_the_same_replies():
    a, b = Session(800, challenge="guard"), Session(800, challenge="guard")
    # Swap the roles, leaving the flight paths and transponders untouched.
    b.sim.intruders = b.sim.intruders ^ {1, 6}
    asked = 0
    for _ in range(16):
        left, right = a.step(), b.step()
        assert left.guard.intruders != right.guard.intruders
        assert left.guard.identities == right.guard.identities
        assert left.guard.asking == right.guard.asking
        np.testing.assert_array_equal(left.aims, right.aims)
        np.testing.assert_array_equal(left.detections, right.detections)
        asked += len(left.guard.asking)
        for j in left.guard.asking:
            assert all(j not in t.seen_by for t in left.tracks.values())
            assert a.system.tracker._last_scan[a.system.sensors[j]] < left.time
    assert asked and left.guard.identities


def test_reply_requires_nearest_drone_in_beam_and_clear_sight():
    sim, _ = build_city(801, challenge="guard")
    drone, other = sim.active[:2]
    drone.position, other.position = np.array([100., 0, 100]), np.array([105., 0, 100])
    sim.transponders[drone.id], sim.transponders[other.id] = 3, 1
    dish = AngularSensor((0, 0, 100), 200, 0.3, 0.01)
    assert sim.reply(dish, drone.position) in ("valid", "wrong")
    assert sim.reply(dish, other.position) == "silent"
    assert sim.reply(dish, drone.position - [31, 0, 0]) == "silent"
    dish.pointing[0] = 1
    assert sim.reply(dish, drone.position) == "silent"
    wall = Obstacles([[40, -2, 0]], [[50, 2, 120]])
    blocked = AngularSensor((0, 0, 100), 200, 0.3, 0.01, obstacles=wall)
    assert sim.reply(blocked, drone.position) == "silent"


def test_repeated_silence_cannot_rule_out_a_broken_transponder():
    e = Evidence(0, np.zeros(3))
    prior = e.weights.copy()
    e.update(1, "silent", 0)
    np.testing.assert_allclose(e.weights, prior)
    for t in range(2, 12):
        e.update(t, "silent", 1)
    assert 0.70 < e.weights[2:].sum() < 0.80


def test_path_probability_and_radio_history_survive_a_gap():
    guard = Guard(np.array([[100, -20, 0], [130, 20, 100]]), 20)
    p = np.array([30., 0, 50])
    steps = np.array([[[15, 0, 0], [30, 0, 0]], [[0, 15, 0], [0, 30, 0]]])
    paths = Paths(np.array([0.75, 0.25]), p + steps, np.tile(np.eye(3), (2, 2, 1, 1)))
    view = TrackView(p, steps[0, 0], np.eye(3), 1, (), frozenset(), 0, paths.points[0], paths)
    initial = guard.assess(1, {7: view})[7]
    assert initial.danger == pytest.approx(0.75, abs=0.01)
    assert 3 < initial.arrival < 6
    guard.evidence[7].update(2, "wrong", 1)
    guard.assess(3, {})
    recovered = guard.assess(6, {7: replace(view), 8: view})
    assert recovered[7].verdict == "threat" and recovered[7].asked == 1
    assert recovered[8] == initial
    assert guard.decisions == [5]


def test_threat_ends_track_even_on_a_mistake_and_added_drone_gets_a_new_id(monkeypatch):
    s = Session(800, challenge="guard")
    monkeypatch.setattr(s.sim, "reply", lambda dish, position: "wrong")
    for _ in range(30):
        snap = s.step()
        if snap.guard.scores["friends_removed"]:
            break
    assert snap.guard.scores["friends_removed"] == 1
    for r in snap.guard.removals:
        assert r.drone not in snap.drones and r.track not in snap.tracks
        assert all(t.id != r.track for t in s.system.tracker.tracks)
    s.sim.remove(99, np.full(3, -3000))
    next_step = s.step([("add_drone", True)])
    assert next_step.guard.scores["empty_removals"] == 1
    assert 12 in next_step.drones and 12 not in next_step.guard.intruders
    s.restart(800, "city")
    assert s.step().guard is None


def test_guard_benchmark_only_extends_guard_csv(tmp_path, monkeypatch):
    monkeypatch.setattr(benchmark, "DURATION", 25)
    jobs = [("guard", 800)]
    scores = benchmark.run(jobs[0])
    assert scores["stopped"] > 0 and scores["warning"] > 0 and scores["decision"] > 0
    path = tmp_path / "guard.csv"
    benchmark.save_scores(path, jobs, [scores], "director")
    with path.open() as file:
        row, = csv.DictReader(file)
    assert row["policy"] == "director-full"
    for key in benchmark.GUARD_COLUMNS:
        assert float(row[key]) == scores[key]
    benchmark.save_scores(path, [("city", 800)], [{}], "director")
    with path.open() as file:
        assert set(benchmark.GUARD_COLUMNS).isdisjoint(csv.DictReader(file).fieldnames)


def test_a_threat_needs_less_certainty_when_it_is_about_to_arrive(monkeypatch):
    guard = Guard(np.array([[100, -20, 0], [130, 20, 100]]), 20)
    p = np.array([30., 0, 50])
    points = p + np.array([[[15., 0, 0], [30, 0, 0]]])
    view = TrackView(p, points[0, 0] - p, np.eye(3), 1, (), frozenset(), 0,
                     points[0], Paths(np.ones(1), points, np.tile(np.eye(3), (1, 2, 1, 1))))
    monkeypatch.setattr(Evidence, "behaviour", lambda *args: 2.5)  # it adds to even odds before any reply
    guard.evidence = {id: Evidence(0, p, np.full(4, 0.25)) for id in (1, 2, 3)}
    away = replace(view, paths=Paths(np.ones(1), 2 * p - points, view.paths.covs))
    seen = guard.assess(1, {1: view, 2: away, 3: replace(view, unseen=0.25)})
    assert seen[1].hostile == seen[2].hostile == seen[3].hostile == pytest.approx(0.924, abs=0.001)
    assert seen[1].danger > 0.99 and seen[2].danger < 0.01
    assert [seen[i].verdict for i in (1, 2, 3)] == ["threat", "unknown", "unknown"]


def test_every_intruder_is_counted_once():
    s = Session(5, challenge="guard")
    for _ in range(280):
        guard = s.step().guard
    stopped = {r.drone for r in guard.removals if r.drone in guard.intruders}
    through = {drone for _, drone in guard.breaches}
    assert stopped | through == guard.intruders and not stopped & through
    friends = [r.drone for r in guard.removals if r.friend]
    assert (guard.scores["stopped"], guard.scores["breaches"]) == (len(stopped), len(through))
    assert guard.scores["friends_removed"] == len(friends) and not guard.intruders & set(friends)
    for r in guard.removals:
        assert (r.warning > 0) == (r.drone in guard.intruders)
