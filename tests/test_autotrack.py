from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from autotrack import (
    AngularSensor, Director, Kinematic, Obstacles, PositionSensor, Switching, Tracker, TrackingSystem, Wandering,
    flight)
from autotrack.association import explain
from autotrack.city import CHALLENGES, DT, FLIGHT_BOX, build_city
from autotrack.demo import Sweep, run
from autotrack.filter import Belief, correct, project
from autotrack.flight import Drone, FlightSimulation
from autotrack.forecast import _AXES, _ORDER, Paths, surroundings
from autotrack.metrics import Metrics
from autotrack.returns import FAST, Returns
from autotrack.sensors import wrap
from autotrack.session import Session
from autotrack.sim import Flaws, Simulation, Target
from autotrack.tracker import Track

BOX = [[0, 0], [1000, 1000]]


def target(id, position, velocity, **kw):
    return Target(id, np.array(position, float), np.array(velocity, float), **kw)


def track(sim, tracker, sensors, steps, dt=0.5):
    """Run without a director; returns confirmed tracks as {id: position} per step."""
    history = []
    for _ in range(steps):
        sim.advance(dt)
        for s in sensors:
            tracker.update(sim.time, s, sim.scan(s))
        history.append({t.id: t.position.copy() for t in tracker.confirmed})
    return history


@pytest.mark.parametrize("prior", [(10.0,), (10.0, 2.0)])
def test_filter_uncertainty_is_honest(prior):
    """Normalised squared error must average the state size when truth follows the model."""
    rng = np.random.default_rng(1)
    motion = Kinematic(2, 1.0, prior)
    sensor = AngularSensor((0, 0), 5000, 2 * np.pi, 0.005, range_sigma=2)
    n = 2 * (motion.order + 1)
    nees = []
    for _ in range(150):
        x, P = motion.initial(np.array([800.0, 600.0]), 25 * np.eye(2))
        truth = rng.multivariate_normal(x, P)
        for _ in range(15):
            mean, _ = motion.predict(truth, P, 0.5)
            truth = rng.multivariate_normal(mean, motion.predict(x, np.zeros((n, n)), 0.5)[1])
            x, P = motion.predict(x, P, 0.5)
            z = sensor.measure(truth[None])[0] + rng.normal(0, sensor.sigmas)
            z_pred, S, C = project(x[None], P[None], sensor)
            _, [x], [P] = correct(Belief(np.ones(1), x[None], P[None]), sensor.residual(z, z_pred), S, C)
        nees.append((truth - x) @ np.linalg.solve(P, truth - x))
    assert np.mean(nees) == pytest.approx(n, rel=0.25)


def test_two_half_steps_predict_the_same_as_one_step():
    motion = Kinematic(3, 2.0, (5.0, 1.0))
    x, P = motion.initial(np.ones(3), np.eye(3))
    x = x + np.arange(9)
    once = motion.predict(x, P, 1.0)
    twice = motion.predict(*motion.predict(x, P, 0.5), 0.5)
    np.testing.assert_allclose(once[0], twice[0])
    np.testing.assert_allclose(once[1], twice[1])


SWITCHING = Switching(Kinematic(2, 0.3, (20.0,)), Wandering(2, 14.0, (20.0,), memory=4.0))


def test_switching_beats_each_of_its_models():
    """The target flies straight, turns sharply every 20 s, and flies straight again."""
    def rmse(motion):
        errors = []
        for seed in range(5):
            def turn(time, position, velocity):
                return 0.6 * np.array([-velocity[1], velocity[0]]) * (time % 20 > 17)

            sim = Simulation([target(1, (500, 500), (15, 0), acceleration=turn)], seed)
            tracker, sensor = Tracker(motion, lost_sigma=100), PositionSensor(BOX, 5)
            for _ in range(320):
                sim.advance(0.25)
                tracker.update(sim.time, sensor, sim.scan(sensor))
                if tracker.confirmed:
                    errors.append(np.linalg.norm(tracker.confirmed[0].position - sim.targets[0].position))
        return np.sqrt(np.mean(np.square(errors)))

    assert rmse(SWITCHING) < 0.9 * min(rmse(SWITCHING.straight), rmse(SWITCHING.turning))


def test_switching_keeps_the_speed_of_an_unseen_target_bounded():
    belief = SWITCHING.start(np.zeros(2), np.eye(2))
    for _ in range(1200):
        belief = SWITCHING.advance(belief, 0.25)
    assert np.sqrt(belief.moments()[1][2, 2]) < 25
    assert belief.weights == pytest.approx([20 / 24, 4 / 24])


def test_fast_targets_may_turn_harder():
    usual = SWITCHING.turning.agility
    assert SWITCHING.at_speed(10).turning.agility == (usual, usual)
    assert SWITCHING.at_speed(56).turning.agility == pytest.approx((2 * usual, 2 * usual))
    assert SWITCHING.at_speed(56).straight == SWITCHING.straight


def test_bearing_wraparound():
    """The target crosses the +-180 degree line of the sensor."""
    sim = Simulation([target(1, (-300, -40), (0, 8))], seed=2)
    sensor = AngularSensor((0, 0), 1000, 2 * np.pi, 0.005, range_sigma=2, pd=0.95)
    history = track(sim, Tracker(Kinematic(), lost_sigma=50), [sensor], 20)
    assert len({i for h in history for i in h}) == 1
    assert np.linalg.norm(next(iter(history[-1].values())) - sim.targets[0].position) < 8


def test_crossing_targets_keep_their_ids():
    sim = Simulation([target(1, (100, 480), (20, 1)), target(2, (900, 520), (-20, -1))], seed=3)
    tracker = Tracker(Kinematic(agility=0.5), lost_sigma=50)
    history = track(sim, tracker, [PositionSensor(BOX, 3, pd=0.95, false_alarms=2)], 80)
    before, after = history[10], history[-1]
    assert len(before) == len(after) == 2 and before.keys() == after.keys()
    left = min(before, key=lambda i: before[i][0])
    assert after[left][0] > 800


def test_explanations_match_a_full_enumeration():
    rng = np.random.default_rng(0)
    member = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 1, 1]], bool)
    odds, missed = rng.uniform(0.1, 5, (5, 3)), np.array([0.1, 0.5, 0.9])
    best = {}  # the best explanation for each choice of detections and of tracks that they show
    for shown in product(range(-1, 5), repeat=3):  # the group that each detection shows, -1 for a false alarm
        hits = [(g, j) for j, g in enumerate(shown) if g >= 0]
        times = sum((member[g].astype(int) for g, _ in hits), np.zeros(3, int))
        if times.max() <= 1:
            weight = np.prod([odds[h] for h in hits]) * np.prod(missed[times == 0])
            key = tuple(j for _, j in hits), tuple(times)
            best[key] = max(best.get(key, (0,)), (weight, hits))
    expected = np.zeros((5, 3))
    for weight, hits in best.values():
        for h in hits:
            expected[h] += weight / sum(w for w, _ in best.values())
    np.testing.assert_allclose(explain(member, odds, missed), expected)


@pytest.mark.parametrize("seed", range(4))
def test_targets_that_the_sensor_cannot_tell_apart_keep_their_tracks(seed):
    """They fly side by side for 40 scans, close enough to give only one detection, then part again."""
    def meet(side):
        return lambda time, position, velocity: np.array(
            [0, side * (0.5 if 5 < time <= 10 or 30 < time <= 35 else -0.5 if 10 < time <= 15 or 35 < time <= 40 else 0)])

    sim = Simulation([target(1, (100, 512.5), (10, 0), acceleration=meet(-1)),
                      target(2, (100, 487.5), (10, 0), acceleration=meet(1))], seed, Flaws(merge=2))
    history = track(sim, Tracker(Kinematic(agility=0.5), lost_sigma=50), [PositionSensor(BOX, 3, pd=0.95)], 80)
    assert all(len(h) == 2 for h in history[10:]) and history[10].keys() == history[-1].keys()


@pytest.mark.parametrize("seed", range(4))
def test_false_alarms_do_not_become_tracks(seed):
    sim = Simulation([], seed)
    history = track(sim, Tracker(Kinematic(), lost_sigma=50), [PositionSensor(BOX, 3, false_alarms=10)], 300)
    assert sum(map(len, history)) == 0


@pytest.mark.parametrize("bias", [0.0, 3.0])
def test_finds_out_how_far_each_sensor_is_off(bias):
    starts = [((200, 200), (10, 5)), ((800, 300), (-8, 6)), ((500, 800), (3, -12)), ((700, 700), (-6, -9))]
    sim = Simulation([target(i, *s) for i, s in enumerate(starts)], seed=9, flaws=Flaws(bias=bias))
    sensors = [AngularSensor(p, 1500, 2 * np.pi, 0.01, range_sigma=3, false_alarms=0.3)
               for p in ((0, 0), (1000, 0), (1000, 1000))]
    tracker = Tracker(Kinematic(), lost_sigma=50)
    history = track(sim, tracker, sensors, 60)
    assert len(history[-1]) == 4
    if not bias:
        assert not any(s.bias.any() for s in sensors)
    for s in sensors:
        true = sim._reality(s)[1]
        assert np.all(np.abs(s.bias - true) < 0.7 * s.sigmas)


def test_finds_out_how_reliable_a_sensor_is():
    sim = Simulation([target(1, (200, 200), (3, 2)), target(2, (800, 700), (-2, -3))], seed=10,
                     flaws=Flaws(pd=0.6, false_alarms=2))
    sensor = PositionSensor(BOX, 3, pd=0.9, false_alarms=0.2)
    rates = []
    for _ in range(4):
        track(sim, Tracker(Kinematic(), lost_sigma=100), [sensor], 100)
        rates.append((sensor.pd, sensor.false_alarms))
    assert np.mean(rates, axis=0) == pytest.approx([0.6, 2], rel=0.15)


def test_a_dead_sensor_does_not_drop_its_tracks():
    starts = [((200, 200), (3, 2)), ((800, 700), (-2, -3)), ((300, 800), (4, 0))]
    sim = Simulation([target(i, *s) for i, s in enumerate(starts)], seed=11, flaws=Flaws(outages=((0, 20, 26),)))
    sensor = PositionSensor(BOX, 3)
    tracker = Tracker(Kinematic(), lost_sigma=100)
    history = track(sim, tracker, [sensor], 61)
    assert len(history[38]) == 3 and history[38].keys() == history[50].keys() == history[60].keys()


def confirmed_tracker(sensor):
    sim = Simulation([target(1, (500, 0), (0, 0))], seed=5)
    tracker = Tracker(Kinematic(agility=0.2), lost_sigma=50)
    track(sim, tracker, [sensor], 20)
    assert len(tracker.confirmed) == 1
    return sim, tracker


def test_looking_away_keeps_a_track_but_an_empty_view_drops_it():
    sensor = AngularSensor((0, 0), 1000, 0.5, 0.005, range_sigma=2, slew_rate=10)
    sim, tracker = confirmed_tracker(sensor)
    sensor.pointing = np.array([2.0])
    for _ in range(10):
        sim.advance(0.5)
        tracker.update(sim.time, sensor, [])
    assert len(tracker.confirmed) == 1
    sensor.pointing = np.array([0.0])
    for _ in range(10):
        sim.advance(0.5)
        tracker.update(sim.time, sensor, [])
    assert not tracker.confirmed


def test_unobserved_track_expires():
    sim, tracker = confirmed_tracker(AngularSensor((0, 0), 1000, 0.5, 0.005, range_sigma=2))
    tracker.predict(sim.time + 300)
    assert not tracker.tracks


def test_passive_cameras_refine_but_do_not_start_tracks():
    cameras = [AngularSensor(p, 2000, 2 * np.pi, 0.001) for p in ((0, 0), (1000, 0))]
    sim = Simulation([target(1, (500, 500), (3, 0))], seed=6)
    tracker = Tracker(Kinematic(agility=0.2), lost_sigma=100)
    track(sim, tracker, cameras, 10)
    assert not tracker.tracks
    track(sim, tracker, [PositionSensor(BOX, 20), *cameras], 30)
    [t] = tracker.confirmed
    assert t.position_sigma < 1
    assert np.linalg.norm(t.position - sim.targets[0].position) < 3


def test_autonomous_3d_search_and_track():
    """Nothing tells the system where the targets are; it must search, find and hold both."""
    box = [[0, 0, 0], [600, 600, 300]]
    sim = Simulation([target(1, (450, 150, 100), (-4, 5, 1)), target(2, (150, 450, 200), (5, -3, -1))], seed=7)
    sensors = [
        AngularSensor(p, 1200, np.radians(30), 0.005, range_sigma=2, slew_rate=np.radians(90), pd=0.95)
        for p in ((0, 0, 0), (600, 600, 0))
    ]
    system = TrackingSystem(Tracker(Kinematic(3, 1.0), lost_sigma=60), sensors, Director(box, cells=10, aims=4))
    metrics = Metrics(match_distance=30)
    for _ in range(100):
        sim.advance(0.5)
        tracks = system.step(sim.time, sim.scan)
        if sim.time > 15:
            metrics.add({t.id: t.position for t in sim.active}, {t.id: t.position for t in tracks})
    result = metrics.summary()
    assert result["coverage"] > 0.95 and result["false_rate"] < 0.05 and result["rmse"] < 5


def test_dishes_do_not_chase_false_alarms():
    """Few targets are left to find, so a new track among many false alarms is hardly worth a look."""
    sensor = AngularSensor((0, 0), 1000, 0.5, 0.005, range_sigma=2, slew_rate=2.0)
    _, tracker = confirmed_tracker(sensor)
    director = Director(BOX, search_weight=0)
    sensor.false_alarms = 3
    for _ in range(20):
        director.aim(tracker, [sensor], 0.5)
    sensor.pointing = np.array([1.0])
    tracker.update(tracker.time, sensor, [[500, 1.0]])
    assert len(tracker.tracks) == 2
    sensor.pointing = np.array([0.5])
    director.aim(tracker, [sensor], 0.5)
    assert sensor.pointing[0] < 0.25


def test_slew_respects_rate_and_takes_the_short_way():
    sensor = AngularSensor((0, 0), 100, 1, 0.01, slew_rate=1.0, pointing=[3.0])
    sensor.slew(np.array([-3.0]), 0.1)
    assert sensor.pointing[0] == pytest.approx(wrap(3.1))
    sensor.slew(np.array([-3.0]), 10)
    assert sensor.pointing[0] == pytest.approx(-3.0)


def test_rejects_bad_input():
    tracker, sensor = Tracker(Kinematic(), lost_sigma=50), PositionSensor(BOX, 3)
    tracker.update(5.0, sensor, [[1, 2]])
    with pytest.raises(ValueError, match="older"):
        tracker.update(4.0, sensor, [])
    with pytest.raises(ValueError, match="NaN"):
        tracker.update(6.0, sensor, [[np.nan, 2]])


@pytest.mark.parametrize("seed", [0, 1])
def test_autonomous_aiming_beats_a_sweep(seed):
    auto, sweep = run(seed)[0], run(seed, Sweep)[0]
    assert auto["coverage"] > 0.9 > sweep["coverage"]
    assert auto["rmse"] < sweep["rmse"]
    assert auto["false_rate"] < 0.05


def test_runs_are_reproducible():
    assert run(0, duration=20) == run(0, duration=20)


def test_line_of_sight():
    boxes = Obstacles([[10, -5, 0]], [[20, 5, 30]])
    points = np.array([[30, 0, 10], [5, 0, 10], [30, 0, 80], [30, 20, 10], [15, 0, 10], [-30, 0, 10]], float)
    assert boxes.clear(np.array([0.0, 0, 10]), points).tolist() == [False, True, True, True, False, True]
    assert boxes.first_hit(np.array([0.0, 0, 10]), points[:1])[0] == pytest.approx(1 / 3)
    assert boxes.contains(points).tolist() == [False, False, False, False, True, False]


def test_track_survives_a_stop_behind_a_building():
    """The target stops out of sight for 10 s. Because it does not come out on the other side, the
    tracker has to conclude that it is still there. False alarms can still fool it now and then."""
    wall = Obstacles([[250, -60, 0]], [[270, 60, 200]])

    def stop_and_go(time, position, velocity):
        wanted = 0.0 if 8 < time < 18 else 20.0
        return np.array([0, wanted - velocity[1], 0])

    kept = 0
    for seed in range(10):
        sensor = AngularSensor((0, 0, 50), 2000, 1.5, 0.005, range_sigma=2, false_alarms=0.3, obstacles=wall)
        sim = Simulation([target(1, (400, -170, 60), (0, 20, 0), acceleration=stop_and_go)], seed)
        history = track(sim, Tracker(Wandering(3, 3.0, (15.0,), 15.0), lost_sigma=100), [sensor], 112, dt=0.25)
        near = 1 in history[-1] and np.linalg.norm(history[-1][1] - sim.targets[0].position) < 10
        kept += near and len(history[-1]) == 1
    assert kept >= 8


def test_id_returns_after_a_long_time_out_of_view():
    """In between, the position is too uncertain to be reported."""
    wall = Obstacles([[250, -100, 0]], [[270, 100, 200]])
    sensor = AngularSensor((0, 0, 50), 2000, 2.5, 0.005, range_sigma=2, obstacles=wall)
    sim = Simulation([target(1, (400, -400, 60), (0, 20, 0))], seed=8)
    tracker = Tracker(Wandering(3, 3.0, (15.0,), 15.0), lost_sigma=40)
    history = track(sim, tracker, [sensor], 170, dt=0.25)
    reported = [list(step) for step in history[10:]]
    assert [] in reported and reported[-1] == [1]
    assert all(step in ([], [1]) for step in reported)


CITY_MOTION = Switching(Kinematic(3, 0.5, ((10.0, 10.0, 3.0),)), Wandering(3, (7.0, 7.0, 2.0), ((10.0, 10.0, 3.0),), 4.0))


def test_id_returns_after_reversing_behind_a_building():
    wall = Obstacles([[250, -60, 0]], [[270, 60, 200]])
    sensor = AngularSensor((0, 0, 50), 1300, 0.8, 0.009, range_sigma=2, false_alarms=0.3, obstacles=wall)
    tracker = Tracker(CITY_MOTION, lost_sigma=40)
    for time in np.arange(0.25, 16.25, 0.25):
        # Approach at 18 m/s, brake and reverse over four seconds, then retrace the same path.
        dt = abs(time - 8)
        y = -160 + 18 * (8 - dt) - 4.5 * max(2 - dt, 0)**2
        point = np.array([[400, y, 80]])
        tracker.update(time, sensor, sensor.measure(point[sensor.in_view(point)]))
    [track] = tracker.confirmed
    assert track.id == 1 and track.last_seen == time


def test_id_stays_with_a_hidden_target_when_another_one_comes_out_nearby():
    """To be the hidden one, it would have had to cross the open space between the two buildings, in full view."""
    walls = Obstacles([[250, -60, 0], [250, 90, 0]], [[270, 40, 200], [270, 190, 200]])
    sensor = AngularSensor((0, 0, 50), 1300, 1.8, 0.009, range_sigma=2, false_alarms=1, obstacles=walls)
    tracker = Tracker(CITY_MOTION, lost_sigma=40)
    for time in np.arange(0.25, 34.25, 0.25):
        hides = -200 + 12 * min(time, 16)  # stops at y = -8, behind the first building
        comes_out = 200 + 12 * max(time - 22, 0)  # was behind the second one from the start
        bystander = -350  # shows that the sensor still works
        points = np.array([[400, y, 80] for y in (bystander, hides, comes_out)])
        tracker.update(time, sensor, sensor.measure(points[sensor.in_view(points)]))
    ids = [t.id for t in tracker.tracks if t.last_seen == time]
    assert len(ids) == 2 and 2 not in ids


def test_expected_returns_turn_with_the_city():
    corners = np.array([[[300, 420], [380, 500]], [[600, 300], [690, 380]]], float)
    turn = np.array([[0.0, -1], [1, 0]])
    x, end = np.array([350.0, 380, 90, 18, 3, 0]), np.array([420.0, 460, 95, 2, 16, 0])
    P, here, there = np.diag([9.0, 9, 4, 16, 16, 1]), [], []
    for places, axes, found in ((corners, np.eye(2), here), (corners @ turn.T, turn, there)):
        lo, hi = places.min(axis=1), places.max(axis=1)
        box = np.sort(np.array([[80.0, 80], [920, 920]]) @ axes.T, axis=0)
        returns = Returns(Obstacles(np.c_[lo, [0, 0]], np.c_[hi, [200, 200]]), np.c_[box, [40, 240]])
        whole = np.zeros((6, 6))
        whole[:2, :2] = whole[3:5, 3:5] = axes
        whole[2, 2] = whole[5, 5] = 1
        found.extend(returns.log_density(whole @ x, P, 25, gap, whole @ end, P) for gap in (2.0, 6.0, 15.0))
    assert there == pytest.approx(here, abs=1e-3)


def test_expected_returns_fit_new_flights_better_than_the_motion_model():
    """After 3 to 8 seconds out of sight, among racing drones in a city that the network never saw."""
    sim, system = build_city(11, challenge="fast")
    motion, returns, flights = system.tracker.motion, system.tracker.returns, []
    for _ in range(240):
        sim.advance(DT)
        flights.append({d.id: np.r_[d.position, d.velocity] for d in sim.active})
    P, gain = np.diag([9.0, 9, 4, 9, 9, 1]), []
    for start, steps in product(range(60, 200, 10), (12, 20, 32)):
        for drone in flights[start].keys() & flights[start + steps].keys():
            x, end = flights[start][drone], flights[start + steps][drone]
            top, gap = max(np.linalg.norm(f[drone][3:]) for f in flights[:start + 1] if drone in f), steps * DT
            fast = motion.at_speed(top)
            belief = fast.advance(Belief(np.array([0.5, 0.5]), np.array([x, x]), np.array([P, P])), gap)
            usual = [np.log(w) + Tracker._fit(end - m, c + P) for w, m, c in zip(*belief)]
            gain.append(returns.log_density(x, P, top, gap, end, P) - np.logaddexp.reduce(usual))
    assert np.mean(gain) > 0.5


def test_only_fast_drones_use_the_expected_returns(monkeypatch):
    speeds, usual = [], Returns.log_density

    def log_density(self, start, spread, top_speed, *rest):
        speeds.append(top_speed)
        return usual(self, start, spread, top_speed, *rest)

    monkeypatch.setattr(Returns, "log_density", log_density)
    for challenge in ("city", "fast"):
        sim, system = build_city(11, challenge=challenge)
        before = len(speeds)
        for _ in range(200):
            sim.advance(DT)
            system.step(sim.time, sim.scan)
        assert (len(speeds) > before) == (challenge == "fast")
    assert min(speeds) >= FAST


def test_one_false_alarm_does_not_move_a_hidden_track():
    wall = Obstacles([[250, -60, 0]], [[270, 60, 200]])
    sensor = AngularSensor((0, 0, 50), 2000, 1.5, 0.005, range_sigma=2, false_alarms=0.3, obstacles=wall)
    sim = Simulation([target(1, (400, -170, 60), (0, 20, 0))], seed=8)
    tracker = Tracker(Wandering(3, 3.0, (15.0,), 15.0), lost_sigma=100)
    for step in range(52):  # until it has been hidden for some seconds
        sim.advance(0.25)
        tracker.update(sim.time, sensor, sim.scan(sensor))
    [t] = tracker.confirmed
    before = t.position.copy()
    false_alarm = sensor.measure(np.array([[400.0, before[1] + 60, 60]]))
    tracker.update(sim.time + 0.25, sensor, false_alarm)
    assert np.linalg.norm(t.position - before) < 10


def fly(drone, seconds, wind=(0.0, 0, 0), gusts=0.0):
    sim = FlightSimulation([drone], Obstacles([], []), FLIGHT_BOX, wind=wind, gusts=gusts)
    for _ in range(round(seconds / 0.25)):
        sim.advance(0.25)
    return drone


def test_drone_hovers_and_holds_against_wind():
    # Cruise speed 0 makes the drone hold still. Wind may push it slowly, but not carry it along.
    drone = Drone(1, np.array([0.0, 0, 100]), np.zeros(3), cruise=0.0, waypoint=np.array([500.0, 0, 100]))
    fly(drone, 20, wind=(6.0, 0, 0), gusts=1.5)
    assert drone.rotors.sum() == pytest.approx(flight.MASS * flight.GRAVITY, rel=0.05)
    assert np.linalg.norm(drone.velocity) < 1
    assert drone.position[2] == pytest.approx(100, abs=2)


def test_cruising_tilt_matches_the_drag():
    """At constant speed the sideways part of the thrust must equal the drag."""
    drone = fly(Drone(1, np.array([0.0, 0, 100]), np.zeros(3), cruise=15.0, waypoint=np.array([5000.0, 0, 100])), 20)
    speed = np.linalg.norm(drone.velocity)
    up = flight.rotation_matrix(drone.attitude[None])[0][:, 2]
    assert speed == pytest.approx(15, abs=0.2) and abs(drone.velocity[2]) < 0.1
    assert up[0] / up[2] == pytest.approx(flight.DRAG * speed**2 / (flight.MASS * flight.GRAVITY), rel=0.02)


def test_drone_needs_time_to_react():
    """It must tilt before it can accelerate, so it cannot jump to full acceleration."""
    drone = Drone(1, np.array([0.0, 0, 100]), np.zeros(3), cruise=15.0, waypoint=np.array([5000.0, 0, 100]))
    fly(drone, 0.25)
    assert np.linalg.norm(drone.velocity) < 0.7 * 5 * 0.25


def test_force_samples_match_the_integrator_and_display_poses():
    drone = Drone(1, np.array([0., 0, 100]), np.zeros(3), cruise=0, waypoint=np.array([500., 0, 100]))
    sim = FlightSimulation([drone], Obstacles([], []), FLIGHT_BOX, wind=(0, 0, 0), gusts=0)
    sim.advance(DT)
    hover = sim.forces[1]
    assert len(hover.thrust) == len(sim.poses[1][0]) == 5
    np.testing.assert_allclose(hover.thrust + flight.WEIGHT, 0, atol=1e-10)
    np.testing.assert_allclose(hover.drag, 0, atol=1e-10)

    sim.wind = np.array([6., 0, 0])
    sim.advance(DT)
    moving = sim.forces[1]
    assert moving.drag[0, 0] > 0  # tailwind pushes a hovering drone forward
    np.testing.assert_allclose(moving.rotors[-1], drone.rotors)
    np.testing.assert_allclose(np.linalg.norm(moving.thrust, axis=1), moving.rotors.sum(axis=1))
    np.testing.assert_allclose(moving.wind[-1], sim.wind)
    np.testing.assert_allclose(hover.drag, 0, atol=1e-10)  # previous snapshots stay frozen


@pytest.mark.parametrize("seed", [0, 4])
def test_city(seed):
    session = Session(seed)
    for _ in range(280):
        snapshot = session.step()
        flown = np.concatenate([positions for positions, _ in snapshot.drones.values()])
        assert not session.sim.obstacles.contains(flown).any()
        assert flown[:, 2].min() > 20
    assert snapshot.held >= 1 and snapshot.lost <= 1
    assert snapshot.scores["identity"] > 0.85 and snapshot.scores["error"] < 7.5


def test_placed_dishes_leave_far_less_airspace_unseen():
    """In a low maze the corner dishes cannot see more than a third of it."""
    unseen = {}
    for placed in (False, True):
        shares = []
        for seed in range(5):
            sim, system = build_city(seed, challenge=replace(CHALLENGES["maze"], placed=placed))
            air = np.random.default_rng(seed).uniform(*sim.flight_box, (2000, 3))
            air = air[~sim.obstacles.contains(air)]
            shares.append(1 - np.any([dish.line_of_sight(air) for dish in system.sensors], axis=0).mean())
            places = np.array([dish.position for dish in system.sensors])
            assert np.all(np.any((places[:, :2] == 0) | (places[:, :2] == 1000), axis=1))
            assert len(np.unique(places, axis=0)) == 4
        unseen[placed] = np.mean(shares)
    assert unseen[False] > 0.33 and unseen[True] < 0.06


@pytest.mark.parametrize("buildings", [0, 1, 2])
def test_placed_dishes_stand_apart_in_an_open_city(buildings):
    for seed in range(5):
        sensors = build_city(seed, challenge=replace(CHALLENGES["city"], placed=True, buildings=buildings))[1].sensors
        places = np.array([dish.position for dish in sensors])
        assert min(np.linalg.norm(a - b) for i, a in enumerate(places) for b in places[:i]) >= 200


def test_placed_dishes_do_not_change_the_flights():
    corners, placed = (build_city(3, challenge=replace(CHALLENGES["fast"], placed=p))[0] for p in (False, True))
    for sim in (corners, placed):
        for _ in range(40):
            sim.advance(DT)
    for a, b in zip(corners.active, placed.active, strict=True):
        np.testing.assert_array_equal(a.position, b.position)


def test_racing_drones_are_fast_and_still_tracked():
    """Without expecting harder turns from faster drones, the tracker scored an identity of about 0.8."""
    session, speeds = Session(1, challenge="fast"), []
    for _ in range(200):
        snapshot = session.step()
        assert not session.sim.obstacles.contains(np.concatenate([p for p, _ in snapshot.drones.values()])).any()
        speeds += [np.linalg.norm(d.velocity) for d in session.sim.active]
    assert np.mean(speeds) > 20 and np.max(speeds) > 35
    assert snapshot.scores["error"] < 8 and snapshot.scores["identity"] > 0.8
    assert snapshot.scores["forecast_mae"] < 25  # 26.0 m without the history of the turn


def test_two_second_forecast_improves_on_a_city_outside_training():
    session = Session(41, challenge="fast")
    for _ in range(round(70 / DT)):
        snapshot = session.step()
    assert snapshot.scores["forecast_count"] == 1746
    assert snapshot.scores["forecast_mae"] < 22  # 23.63 m with the previous correction


@pytest.mark.parametrize("challenge, error, identity", [
    ("misaligned", 6, 0.9), ("weak", 7, 0.85), ("crossing", 5, 0.9), ("clutter", 6, 0.9)])
def test_challenges(challenge, error, identity):
    """The tracker is not told what is wrong. Before it could handle these, it scored about 23, 9, 7 and 9."""
    session = Session(1, challenge=challenge)
    for _ in range(200):
        snapshot = session.step()
    assert snapshot.scores["error"] < error and snapshot.scores["identity"] > identity


def test_settings_choose_the_drone_types():
    session = Session(0, challenge=replace(CHALLENGES["city"], racing=0.5, drones=6, dishes=2, buildings=0))
    assert len(session.system.sensors) == 2
    assert session.step().racing == {2, 4, 6}
    session.add_drone(racing=False)
    session.add_drone(racing=True)
    snapshot = session.step()
    assert len(snapshot.drones) == 8 and len(snapshot.racing) == 4


def test_forecast_recovers_from_a_single_speed_spike_and_starts_fresh_after_reacquisition(monkeypatch):
    session = Session(0, challenge=replace(CHALLENGES["city"], buildings=0))
    motion = Kinematic(3)

    def fly(speeds, track=None):
        track = track or Track(1, motion.start(np.array([300., 500., 150.]), np.eye(3)), motion, 0)
        monkeypatch.setattr(session.system, "step", lambda time, scan: [track])
        ahead = []
        for speed in speeds:
            track.belief.x[0, 0] += 10 * DT  # it really flies at 10 m/s
            track.belief.x[0, 3] = speed
            track.born, track.last_seen = min(track.born, session.sim.time), session.sim.time + DT
            estimate = session.step().tracks[1]
            ahead.append(estimate.forecast[-1] - estimate.position)
        return np.array(ahead)

    session.restart(0, session.challenge)
    steady = fly([10] * 24)
    session.restart(0, session.challenge)
    spiked = fly([10] * 11 + [30] + [10] * 12)
    np.testing.assert_array_equal(spiked[:11], steady[:11])
    assert np.linalg.norm(spiked[-1] - steady[-1]) < 3
    # The network keeps its state with the track object, so a new track under an old number has none.
    track = Track(1, motion.start(np.array([300., 500., 150.]), np.eye(3)), motion, 0)
    session.restart(0, session.challenge)
    first = fly([10] * 12, track)[0]
    session.restart(0, session.challenge)
    np.testing.assert_array_equal(fly([10], replace(track, belief=motion.start(np.array([300., 500., 150.]), np.eye(3))))[0], first)


def forecasts_for(session, place, monkeypatch) -> np.ndarray:
    """The forecasts for a made-up track that turns, whatever the real drones do."""
    motion = session.system.tracker.motion
    track = Track(1, motion.start(np.array(place, float), np.eye(3)), motion, 0)
    monkeypatch.setattr(session.system, "step", lambda time, scan: [track])
    forecasts = []
    for step in range(12):
        track.belief.x[:, 3:] = [30, step, 0]
        track.belief.x[:, :3] += DT * track.belief.x[:, 3:]
        track.last_seen = (step + 1) * DT
        x = track.x.copy()
        forecasts.append(session.step().tracks[1].forecast)
        np.testing.assert_array_equal(track.x, x)
    return np.array(forecasts)


def test_forecast_depends_on_the_estimate_and_the_map_only(monkeypatch):
    """Different drones, wind and readings above the same buildings must not matter. The buildings must."""
    a, b = Session(31, challenge="fast"), Session(91, challenge="city")
    c = Session(91, challenge="city")
    b.sim.obstacles = a.sim.obstacles
    left, right, other = (forecasts_for(session, (300, 500, 60), monkeypatch) for session in (a, b, c))
    np.testing.assert_array_equal(left, right)
    assert a.sim.active[0].position[0] != b.sim.active[0].position[0]
    assert not np.array_equal(right, other)


def test_forecast_turns_with_the_city():
    """A rotated or mirrored city gives the rotated or mirrored inputs, so training on one covers all eight."""
    rng = np.random.default_rng(0)
    box = np.array([[-420, -420, 40], [420, 420, 240]], float)
    lo = np.c_[rng.uniform(-400, 300, (11, 2)), np.zeros(11)]
    hi = lo + np.c_[rng.uniform(60, 100, (11, 2)), rng.uniform(90, 250, 11)]
    p, v = rng.uniform(*box, (50, 3)), rng.normal(0, 20, (50, 3))
    plain = surroundings(p, v, Obstacles(lo, hi), box)
    for axes, order in zip(_AXES.astype(float), _ORDER):
        corners = np.sort([lo @ axes, hi @ axes], axis=0)
        turned = surroundings(p @ axes, v @ axes, Obstacles(*corners), box)
        np.testing.assert_allclose(turned, plain[:, order], atol=1e-5)


def test_paths_say_how_surprising_a_position_is():
    """Two equally likely ways around a building, and nothing in between."""
    ends = np.array([[-50., 0, 100], [50, 0, 100]])
    paths = Paths(np.array([0.5, 0.5]), np.stack((ends / 2, ends), axis=1), np.tile(np.eye(3) * 25, (2, 2, 1, 1)))
    assert paths.surprise(ends[0]) < 0.05 and paths.surprise(ends[1]) < 0.05
    assert paths.surprise(ends.mean(axis=0)) == 1
    rng = np.random.default_rng(1)
    drawn = ends[rng.integers(2, size=400)] + 5 * rng.normal(size=(400, 3))
    levels = np.array([paths.surprise(place) for place in drawn])
    assert np.mean(levels <= 0.5) == pytest.approx(0.5, abs=0.07)
    assert np.mean(levels <= 0.9) == pytest.approx(0.9, abs=0.05)


@pytest.mark.parametrize("challenge", ["city", "fast"])
def test_stated_regions_hold_most_drones(challenge):
    """Regions that should hold 90% of the drones in two seconds."""
    session = Session(41, challenge=challenge)
    for _ in range(240):
        snapshot = session.step()
    assert 0.8 < snapshot.scores["forecast_honest"] < 0.99


def test_forecast_is_scored_against_the_original_drone_even_after_track_loss(monkeypatch):
    scenario = replace(CHALLENGES["city"], buildings=0, drones=1, arrivals=0)
    session = Session(0, challenge=scenario)
    for _ in range(20):
        first = session.step()
        if first.tracks:
            break
    (track_id, track), = first.tracks.items()
    assert track.forecast.shape == (2, 3)
    assert track.paths.points.shape[1:] == (2, 3)
    assert track.paths.chances.sum() == pytest.approx(1)
    assert np.linalg.eigvalsh(track.paths.covs).min() > 0

    monkeypatch.setattr(session.system, "step", lambda time, scan: [])
    for _ in range(round(2 / DT) - 1):
        assert not session.step().forecast_errors
    due = session.step()
    assert due.time == first.time + 2 and not due.tracks
    actual = due.drones[1][0][-1]
    error = np.linalg.norm(actual - track.forecast[-1])
    assert due.forecast_errors == {track_id: pytest.approx(error)}
    assert due.scores["forecast_mae"] == pytest.approx(error)
    assert session.step().scores["forecast_count"] == 1

    session.restart(0, scenario)
    assert np.isnan(session.step().scores["forecast_mae"])
    for _ in range(round(2 / DT)):
        assert not session.step().forecast_errors


def test_city_needs_the_autonomous_aiming():
    results = []
    for director_type in (Director, Sweep):
        session = Session(0, director_type)
        for _ in range(160):
            snapshot = session.step()
        results.append(snapshot.scores)
    auto, sweep = results
    assert auto["coverage"] > 0.9 > sweep["coverage"] and auto["rmse"] < sweep["rmse"]


def test_session_picks_up_an_added_drone_and_restarts():
    session = Session(seed=0)
    for _ in range(4):
        session.step()
    session.add_drone()
    for _ in range(60):
        snapshot = session.step()
    assert len(snapshot.drones) == 7
    assert 9 in session.metrics._last_id
    session.restart(0, "city")
    assert session.step().time == 0.25
