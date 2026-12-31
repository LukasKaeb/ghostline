"""Drives the real viewer without a window. Needs a GPU, or a software Vulkan driver."""

from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("pygfx")
import wgpu
from rendercanvas.offscreen import RenderCanvas

from autotrack.city import CHALLENGES
from autotrack.guard import GuardView, Identity, Removal
from autotrack.models import CONTACT, FRIEND, VERDICTS, WHITE, TrackMarker, WindStreaks
from autotrack.obstacles import Obstacles
from autotrack.prison import Site
from autotrack.skyline import Skyline, free_lanes
from autotrack.viewer import Viewer, direction, project

THREAT = VERDICTS["threat"]


@pytest.fixture
def viewer():
    try:
        wgpu.gpu.request_adapter_sync()
    except Exception as error:
        pytest.skip(f"no GPU: {error}")
    viewer = Viewer(RenderCanvas(size=(1200, 800)), seed=0)
    viewer.speed = 5.0
    yield viewer
    viewer.close()


def play(viewer, frames):
    for _ in range(frames):
        viewer.upcoming.result()
        viewer.last_frame -= 0.05  # one simulation step per frame at speed 5
        viewer.canvas.draw()


def send(viewer, type, **event):
    viewer.canvas.submit_event({"event_type": type, "modifiers": [], "buttons": [], "timestamp": 0, **event})
    viewer.canvas._process_events()
    viewer.canvas.draw()


def click(viewer, x, y):
    mouse = {"x": x, "y": y, "ntouches": 0, "touches": {}}
    send(viewer, "pointer_move", button=0, **mouse)
    send(viewer, "pointer_down", button=1, **mouse)
    send(viewer, "pointer_up", button=1, **mouse)


class Guard:
    """Stands in for the engine of guard mode, which is built elsewhere: a plausible GuardView on every snapshot of a run.

    Dishes ask the tracks that could arrive first. Friends mostly answer, intruders do not. Whatever is called a threat
    disappears from the snapshots that follow, and so does an intruder that reaches the building.
    """

    def __init__(self, viewer, intruders=(2, 5, 7), reach=60.0, seed=0):
        i = np.argmin(np.linalg.norm((viewer.buildings.lo + viewer.buildings.hi)[:, :2] / 2 - 500, axis=1))
        self.building, self.reach = np.array([viewer.buildings.lo[i], viewer.buildings.hi[i]]), reach
        self.intruders, self.rng, self.steps = frozenset(intruders), np.random.default_rng(seed), 0
        self.hostile, self.asked, self.replies, self.first, self.decided = {}, {}, {}, {}, {}
        self.gone, self.dead, self.removals, self.breaches = set(), set(), [], []  # drones and tracks that were removed
        step = viewer.session.step
        viewer.session.step = lambda commands=(): Later(step(commands), self)
        viewer.upcoming = Later(viewer.upcoming, self)

    def gap(self, point) -> float:
        """Metres from the building."""
        return float(np.linalg.norm(np.maximum(0, np.maximum(self.building[0] - point, point - self.building[1]))))

    def __call__(self, s):
        self.steps += 1
        places = {id: poses[0][-1] for id, poses in s.drones.items()}
        self.owner = owner = {}  # the simulated drone under each track
        arrival = {}
        for id, track in s.tracks.items():
            near = min(places, key=lambda drone: np.linalg.norm(places[drone] - track.position), default=None)
            owner[id] = near if near is not None and np.linalg.norm(places[near] - track.position) < 30 else None
            to = self.building.mean(axis=0) - track.position
            closing = track.velocity @ to / np.linalg.norm(to)
            arrival[id] = max(self.gap(track.position) - self.reach, 0) / closing if closing > 3 else np.inf

        def left() -> list[int]:
            return [id for id in s.tracks if id not in self.dead and owner[id] not in self.gone]

        asking = {}
        open = sorted((id for id in left() if 0.12 < self.hostile.get(id, 0.5) < 0.9), key=arrival.get)
        for dish in ((self.steps // 2 + i) % len(s.aims) for i in range(2 * (self.steps % 2))):  # two dishes, every other step
            ask = [id for id in open if dish not in s.tracks[id].blocked_for and id not in asking.values()]
            asking.update({dish: id for id in ask[:1]})
        for id in asking.values():
            chances = {None: (0, 0, 1), True: (0.1, 0.5, 0.4), False: (0.8, 0, 0.2)}[owner[id] and owner[id] in self.intruders]
            self.replies[id] = str(self.rng.choice(["valid", "wrong", "silent"], p=chances))
            self.asked[id] = self.asked.get(id, 0) + 1
            h = self.hostile.get(id, 0.5)
            self.hostile[id] = {"valid": 0.6 * h, "wrong": 1 - 0.3 * (1 - h), "silent": 1 - 0.75 * (1 - h)}[self.replies[id]]
        identities = {}
        for id in left():
            h = self.hostile.get(id, 0.5)
            verdict = "friend" if h <= 0.12 else "threat" if h >= 0.9 else "unknown"
            danger = float(np.clip(1 - arrival[id] / 20, 0, 1))
            identities[id] = Identity(verdict, h, danger, arrival[id], self.asked.get(id, 0), self.replies.get(id))
            start = self.first.setdefault(id, s.time)
            if verdict != "unknown":
                self.decided.setdefault(id, s.time - start)
            if verdict == "threat":  # the drone there is taken out at once
                drone = owner[id]
                self.removals.append(Removal(
                    s.time, id, s.tracks[id].position, drone, drone is not None and drone not in self.intruders, arrival[id]))
                self.dead.add(id)
                self.gone |= {drone} - {None}
        for drone in self.intruders & places.keys() - self.gone:
            if self.gap(places[drone]) < self.reach:
                self.breaches.append((s.time, drone))
                self.gone.add(drone)
        stopped = [r.warning for r in self.removals if r.drone in self.intruders]
        scores = {
            "stopped": len(stopped), "breaches": len(self.breaches), "friends_removed": sum(r.friend for r in self.removals),
            "empty_removals": sum(r.drone is None for r in self.removals),
            "warning": np.mean([w for w in stopped if np.isfinite(w)] or [np.nan]),
            "decision": np.mean([*self.decided.values()] or [np.nan])}
        return replace(
            s, drones={id: poses for id, poses in s.drones.items() if id not in self.gone},
            tracks={id: s.tracks[id] for id in left()}, racing=s.racing - self.gone,
            guard=GuardView(
                self.building, self.reach, {id: identities[id] for id in left()},
                {dish: id for dish, id in asking.items() if id in left()}, self.intruders,
                tuple(self.removals), tuple(self.breaches), scores))


class Later:
    """A snapshot that is still being computed, with guard mode added once it is there."""

    def __init__(self, future, change):
        self.future, self.change, self.value = future, change, None

    def done(self):
        return self.future.done()

    def result(self):
        if self.value is None:
            self.value = self.change(self.future.result())
        return self.value


def test_viewer_controls(viewer):
    play(viewer, 30)
    assert viewer.canvas.draw()[..., :3].std() > 10  # something is on screen
    assert viewer.markers.keys() == viewer.after.tracks.keys()

    count = len(viewer.after.drones)
    send(viewer, "key_down", key="n")
    play(viewer, 3)
    assert len(viewer.after.drones) == count + 1

    send(viewer, "key_down", key=" ")
    before = viewer.after
    viewer.last_frame -= 0.1
    viewer.canvas.draw()
    assert viewer.paused and viewer.after is before
    send(viewer, "key_down", key=" ")

    click(viewer, 60, 294)  # first row of the track table
    assert viewer.follow == next(iter(viewer.after.tracks))
    play(viewer, 60)
    gap = np.linalg.norm(viewer.camera.local.position - viewer._track_position(viewer.follow))
    assert 200 < gap < 400

    send(viewer, "pointer_move", button=0, x=600, y=500, ntouches=0, touches={})
    send(viewer, "wheel", dx=0, dy=-500, x=600, y=500)
    play(viewer, 20)
    assert np.linalg.norm(viewer.camera.local.position - viewer._track_position(viewer.follow)) < 0.8 * gap

    send(viewer, "key_down", key="r")
    play(viewer, 5)
    assert viewer.after.time < 3 and viewer.follow is None


def test_settings_start_a_new_simulation(viewer):
    play(viewer, 5)
    click(viewer, 118, 158)  # the settings
    viewer.setup = replace(viewer.setup, racing=0.5, drones=4, arrivals=0, buildings=3, dishes=2)
    viewer.canvas.draw()
    viewer.canvas.draw()
    click(viewer, 150, 490)  # start
    play(viewer, 5)
    assert viewer.after.time < 3
    assert len(viewer.after.drones) == 4 and viewer.after.racing == {2, 4}
    assert {id for id, drone in viewer.drones.items() if drone.racing} == {2, 4}
    assert len(viewer.blocks) == 3 and len(viewer.stations) == len(viewer._thumbnails()) == 2


def test_chase_camera_stays_behind_the_drone(viewer):
    play(viewer, 30)
    send(viewer, "key_down", key="c")
    first = viewer.chase
    for _ in range(2):
        play(viewer, 20)
        position = viewer._drone_pose(viewer.chase)[0]
        ahead = position - viewer.camera.local.position
        velocity = np.ptp(viewer.after.drones[viewer.chase][0], axis=0)
        assert 20 < np.linalg.norm(ahead) < 40 and np.linalg.norm(velocity) > 0
        assert ahead @ viewer.camera.world.forward > 0
        send(viewer, "key_down", key="c")
        assert viewer.chase != first
    viewer.course = np.array([0.1, 0, 6.0])  # like at take-off
    viewer.canvas.draw()
    assert abs(viewer.camera.world.forward[2]) < 0.6
    send(viewer, "key_down", key="Escape")
    assert viewer.chase is None
    for _ in range(40):
        play(viewer, 1)
    offset = viewer.camera.world.position - viewer.controller.target  # above the houses again, wherever it was
    assert offset[2] > 0.35 * np.linalg.norm(offset)
    np.testing.assert_allclose(viewer.camera.world.forward, -offset / np.linalg.norm(offset), atol=0.02)


def test_wind_tracers_move_downwind_and_rewind_with_simulation_time():
    wind = np.array([4.0, 1.5, 0.0])
    streaks = WindStreaks(wind)
    streaks.update(0)
    start = streaks.geometry.positions.data.copy()
    streaks.update(0.25)
    moved = streaks.geometry.positions.data
    clear = np.all(start[1::2, :2] < 980, axis=1)  # skip tracers that wrap to the other edge
    np.testing.assert_allclose(moved[1::2][clear], start[1::2][clear] + 2 * wind, atol=1e-4)
    assert np.all((moved[1::2] - moved[::2]) @ wind > 0)
    streaks.update(0)
    np.testing.assert_array_equal(streaks.geometry.positions.data, start)


def test_spectator_physics_keeps_the_orbit_and_inspects_one_visible_drone(viewer):
    play(viewer, 3)
    viewer.paused = True
    viewer.show["Predictions"] = True
    viewer.goal_distance = None
    viewer.buildings = Obstacles([], [])
    viewer.blend = 1.0
    # Two well separated drones and no others visible in the viewport.
    poses = {id: (p.copy(), q) for id, (p, q) in viewer.after.drones.items()}
    viewer.after = replace(viewer.after, drones=poses)
    for i, (positions, _) in enumerate(poses.values()):
        positions[-1] = (360 + i * 280 if i < 2 else -2000, 500, 140)
    first, second = list(poses)[:2]
    camera = viewer.camera.world.matrix.copy()
    send(viewer, "key_down", key="f")
    assert viewer.show["Physics"] and viewer.chase is None and viewer.controller.enabled
    np.testing.assert_allclose(viewer.camera.world.matrix, camera)
    assert viewer.wind.visible and viewer.streaks.visible and not viewer.sight.visible
    assert viewer.inspected in (first, second)
    frozen = viewer.wind.geometry.positions.data.copy()
    for id in (first, second):
        [(x, y)], _ = project(viewer.camera, (0, 0, 1200, 800), poses[id][0][-1])
        send(viewer, "pointer_move", button=0, x=x, y=y, ntouches=0, touches={})
        assert viewer.inspected == id
        # Only the inspected drone has a violet weight vector.
        rgb = viewer.canvas.draw()[100:680, 315:910, :3].astype(int)
        violet = np.all(np.abs(rgb - [191, 175, 255]) < 20, axis=2)
        assert violet.sum() > 15 and np.max(np.abs(np.where(violet)[1] + 315 - x)) < 22
    np.testing.assert_array_equal(viewer.wind.geometry.positions.data, frozen)
    # A building in front of the second drone prevents hovering it through the wall.
    point = poses[second][0][-1]
    viewer.buildings = Obstacles([point - 10], [point + 10])
    viewer.canvas.draw()
    assert viewer.inspected == first
    send(viewer, "key_down", key="f")
    assert viewer.chase is None and not viewer.wind.visible and viewer.glow.visible
    np.testing.assert_allclose(viewer.camera.world.matrix, camera)
    send(viewer, "key_down", key="f")
    send(viewer, "key_down", key="c")
    assert viewer.chase == first and viewer.show["Physics"] and not viewer.wind.visible


def test_physics_is_a_single_drone_view_and_preserves_display_settings(viewer):
    play(viewer, 3)
    viewer.paused = True
    viewer.show["Predictions"] = True
    settings = viewer.show.copy()
    snapshot = viewer.after
    assert not viewer.show["Physics"]
    send(viewer, "key_down", key="c")
    send(viewer, "key_down", key="f")
    first = viewer.chase
    assert viewer.show["Physics"] and first in snapshot.drones
    assert not viewer.sight.visible and not viewer.glow.visible
    assert not any(station.beam.visible for station in viewer.stations)
    # In the main view the weight vector extends straight down from the chased drone.
    rgb = viewer.canvas.draw()[420:500, 598:602, :3].astype(int)
    assert np.count_nonzero(np.all(np.abs(rgb - [191, 175, 255]) < 20, axis=2)) > 60
    viewer.blend = 0.0
    np.testing.assert_allclose(viewer._drone_forces(first).drag, viewer.before.forces[first].drag[-1])
    viewer.blend = 0.1  # halfway between the preceding step and the first pose
    forces = viewer._drone_forces(first)
    expected = (viewer.before.forces[first].thrust[-1] + snapshot.forces[first].thrust[0]) / 2
    np.testing.assert_allclose(forces.thrust, expected)
    send(viewer, "key_down", key="c")
    assert viewer.chase != first and viewer.show["Physics"]
    send(viewer, "key_down", key="f")
    assert viewer.show == settings and viewer.glow.visible
    assert viewer.after is snapshot
    send(viewer, "key_down", key="f")
    send(viewer, "key_down", key="Escape")
    assert viewer.chase is None and viewer.show == settings


def test_physics_display_control_never_draws_in_a_dish_or_with_truth_hidden(viewer):
    play(viewer, 3)
    viewer.paused = True
    click(viewer, 194, 158)  # Display
    click(viewer, 162, 326)  # Physics
    viewer.canvas.draw()  # apply the checkbox change to the scene and release keyboard focus
    assert viewer.show["Physics"] and not viewer.sight.visible
    send(viewer, "key_down", key="1")
    assert viewer.pov == 0 and not viewer.show["Physics"] and not viewer.wind.visible
    send(viewer, "key_down", key="f")
    assert viewer.pov is None and viewer.show["Physics"]
    click(viewer, 162, 227)  # True drones
    assert not viewer.show["True drones"] and not viewer.show["Physics"]
    send(viewer, "key_down", key="f")
    assert not viewer.show["Physics"]


def test_dish_cameras(viewer):
    play(viewer, 30)
    x, y, w, h = viewer._thumbnails()[1]
    click(viewer, x + w / 2, y + h / 2)
    assert viewer.pov == 1
    viewer.paused = True  # the dishes hold still, and each frame renews one of the small pictures
    for _ in viewer.dishes:
        viewer.canvas.draw()
    cameras = [*zip(viewer.dish_cameras, range(4)), (viewer.pov_camera, 1)]
    for camera, i in cameras:
        np.testing.assert_allclose(camera.world.position, viewer.dishes[i].position)
        np.testing.assert_allclose(camera.world.forward, direction(*viewer.gaze[i]), atol=1e-5)
    send(viewer, "key_down", key="3")
    assert viewer.pov == 2
    send(viewer, "key_down", key="Escape")
    assert viewer.pov is None


def test_dish_sight_lines_point_only_to_local_contacts(viewer):
    play(viewer, 15)
    viewer.paused, viewer.pov, viewer.blend = True, 0, 1
    viewer.buildings = Obstacles([], [])
    viewer.show["True drones"] = False
    viewer.gaze[0] = (np.pi / 4, 0)
    origin = viewer.dishes[0].position
    track = next(iter(viewer.after.tracks.values()))
    local = replace(track, position=origin + (500, 350, 0), blocked_for=frozenset(),
                    contact_age=(0, np.inf, np.inf, np.inf))
    other = replace(local, position=origin + (350, 500, 0), contact_age=(np.inf, 0, np.inf, np.inf))
    viewer.after = replace(viewer.after, tracks={1: local, 2: other}, aims=viewer.gaze.copy())
    for _ in viewer.dishes:
        viewer.canvas.draw()
    on = viewer.canvas.draw().copy()
    viewer.show["Sight lines"] = False
    off = viewer.canvas.draw()
    changed = np.any(on[..., :3] != off[..., :3], axis=2)

    for camera, rect in ((viewer.pov_camera, (0, 0, *viewer.canvas.get_logical_size())),
                         (viewer.dish_cameras[0], viewer._thumbnails()[0])):
        x, y, w, h = rect
        tips, _ = project(camera, rect, [local.position, other.position])
        for index, (px, py) in enumerate(np.rint((tips + (x + w / 2, y + h)) / 2).astype(int)):
            assert changed[py - 3:py + 4, px - 3:px + 4].any() == (index == 0)

    # The thumbnail keeps its own overlay until its next turn to render.
    if viewer.next_picture == 0:
        viewer.canvas.draw()
    viewer.after = replace(viewer.after, tracks={2: other})
    viewer.canvas.draw()
    assert 1 in viewer.picture_frames[0].lines and 1 not in viewer.dish_frames[0].lines
    for _ in viewer.dishes:
        viewer.canvas.draw()
    assert 1 not in viewer.picture_frames[0].lines


def test_predictions_toggle_in_a_paused_scene(viewer):
    play(viewer, 20)
    viewer.paused = True
    snapshot = viewer.after
    assert not viewer.show["Predictions"]
    send(viewer, "key_down", key="p")
    assert viewer.glow.visible and viewer.after is snapshot
    assert snapshot.scores["forecast_count"] > 0
    viewer._look(next(iter(snapshot.tracks)))
    viewer.canvas.draw()
    send(viewer, "key_down", key="1")
    assert not viewer.glow.visible
    send(viewer, "key_down", key="Escape")
    click(viewer, 194, 158)  # Display
    click(viewer, 30, 326)  # Predictions
    viewer.canvas.draw()
    assert not viewer.show["Predictions"] and not viewer.glow.visible


def test_contact_beam_follows_the_displayed_track_and_stops_at_walls(viewer):
    play(viewer, 15)
    viewer.show["Predictions"] = True
    origin = viewer.dishes[0].position
    start = replace(next(iter(viewer.after.tracks.values())), position=origin + (100, 0, 0),
                    contact_age=(0, np.inf, np.inf, np.inf), blocked_for=frozenset())
    end = replace(start, position=origin + (120, 0, 0), contact_age=(0.25, np.inf, np.inf, np.inf))
    viewer.before = replace(viewer.before, tracks={1: start})
    viewer.after = replace(viewer.after, tracks={1: end})
    viewer.blend = 0.5
    viewer._update_sight_lines()
    np.testing.assert_allclose(viewer.sight.geometry.positions.data[-1], origin + (110, 0, 0))
    assert 0 < viewer.sight.geometry.colors.data[-1, 3] < 1
    tip, _, opacity = viewer.dish_frames[0].lines[1]
    np.testing.assert_allclose(tip, origin + (110, 0, 0))
    assert 0 < opacity < 1

    viewer.buildings = Obstacles([origin + (50, -10, -10)], [origin + (60, 10, 10)])
    viewer._update_sight_lines()
    np.testing.assert_allclose(viewer.sight.geometry.positions.data[-1], origin + (50, 0, 0))
    np.testing.assert_allclose(viewer.dish_frames[0].lines[1][0], origin + (50, 0, 0))
    viewer.after = replace(viewer.after, tracks={1: replace(end, contact_age=(1,) * 4)})
    viewer.blend = 1
    viewer._update_sight_lines()
    assert not np.isfinite(viewer.sight.geometry.positions.data).any()
    assert not viewer.dish_frames[0].lines


def in_guard_mode(viewer, identities=None, asking=None, intruders=(), removals=(), breaches=(), scores=None):
    """Put the snapshot on screen in guard mode, with the first building as the one to protect. Returns the picture."""
    building = np.array([viewer.buildings.lo[0], viewer.buildings.hi[0]])
    guard = GuardView(building, 60.0, identities or {}, asking or {}, frozenset(intruders), removals, breaches, scores or {})
    viewer.after = replace(viewer.after, guard=guard)
    return viewer.canvas.draw()


def rgb(colour: str) -> np.ndarray:
    return np.array([int(colour[i:i + 2], 16) for i in (1, 3, 5)])


def coloured(picture, colour: str, x: float, y: float, r: int = 30) -> int:
    """How many pixels within `r` of a place have this colour."""
    near = picture[max(int(y) - r, 0):int(y) + r, max(int(x) - r, 0):int(x) + r, :3].astype(int)
    return int(np.all(np.abs(near - rgb(colour)) < 40, axis=2).sum())


def test_guard_mode_colours_tracks_by_verdict_and_drones_by_truth(viewer):
    Guard(viewer, intruders=(2, 5))
    play(viewer, 31)
    viewer.paused, viewer.goal_distance = True, None
    picture = viewer.canvas.draw()
    guard = viewer.after.guard
    assert {identity.verdict for identity in guard.identities.values()} == {"unknown", "friend"}
    np.testing.assert_array_equal(viewer.zone.box, guard.building)
    assert {id for id, drone in viewer.drones.items() if drone.red} == guard.intruders & viewer.drones.keys() != set()
    for id, marker in viewer.markers.items():
        verdict = guard.identities[id].verdict
        assert marker.meshes[0].material is TrackMarker.MATERIALS[verdict][0]
        [(x, y)], [front] = project(viewer.camera, (0, 0, 1200, 800), viewer._track_position(id))
        if front and 330 < x < 900 and 90 < y < 770:  # clear of the panels
            assert coloured(picture, VERDICTS[verdict], x, y) > 20
    # Yellow is a verdict now, so no contact line has it.
    lines = viewer.sight.geometry.colors.data[:, :3]
    assert len(lines) > 2 and not np.isclose(lines, rgb(CONTACT) / 255, atol=0.01).all(axis=1).any()
    # The answer of a track that was just asked can still be read.
    assert viewer.answers and all(guard.identities[id].reply and viewer._asker(id) == dish for dish, id in guard.asking.items())

    # The table has the most dangerous track first, and friends last.
    risk = {id: identity.hostile * identity.danger for id, identity in guard.identities.items() if identity.verdict == "unknown"}
    click(viewer, 60, 294)
    assert risk[viewer.follow] > max(risk.values()) - 0.01

    # Without guard mode everything is as before.
    viewer.after = replace(viewer.after, guard=None)
    viewer.canvas.draw()
    assert viewer.zone is None and not any(drone.red for drone in viewer.drones.values())
    assert all(marker.meshes[0].material in (TrackMarker.MATERIALS[False][0], TrackMarker.MATERIALS[True][0])
               for marker in viewer.markers.values())


def test_a_dish_that_asks_sends_dashes_to_the_track(viewer):
    play(viewer, 15)
    viewer.paused, viewer.blend, viewer.goal_distance = True, 1, None
    tracks = list(viewer.after.tracks.items())[:3]
    (id, track), *_ = tracks
    identities = {id: Identity(verdict, 0.6, 0.5, 12.0, 1, "silent")
                  for (id, _), verdict in zip(tracks, ("unknown", "friend", "threat"))}
    picture = in_guard_mode(viewer, identities, asking={2: id})
    dashes = viewer.ask.geometry.positions.data
    dashes = dashes[np.isfinite(dashes).all(axis=1)]
    start, way = viewer.dishes[2].position, track.position - viewer.dishes[2].position
    along = (dashes - start) @ way / (way @ way)
    assert len(dashes) >= 8 and along.min() >= 0 and along.max() <= 1 + 1e-6  # several dashes that end at the track
    np.testing.assert_allclose(dashes, start + along[:, None] * way, atol=0.01)
    yellow = np.tile(rgb(VERDICTS["unknown"]) / 255, (len(dashes), 1))
    np.testing.assert_allclose(viewer.ask.geometry.colors.data[2:, :3], yellow, atol=0.01)
    assert [frame.asked for frame in viewer.dish_frames] == [None, None, id, None]
    # Each verdict has its colour, also for a track that guard mode keeps as a threat.
    for (id, _), verdict in zip(tracks, ("unknown", "friend", "threat")):
        [(x, y)], [front] = project(viewer.camera, (0, 0, 1200, 800), viewer._track_position(id))
        if front and 330 < x < 900 and 90 < y < 770:
            assert coloured(picture, VERDICTS[verdict], x, y) > 20

    in_guard_mode(viewer, identities)
    assert not np.isfinite(viewer.ask.geometry.positions.data).any()
    assert all(frame.asked is None for frame in viewer.dish_frames)


def test_a_removed_drone_does_not_break_cameras_or_inspection(viewer):
    guard = Guard(viewer, intruders=())
    play(viewer, 20)

    def remove(drone):
        """Take it out of the snapshots that follow, and look at the middle of the step in which it is gone."""
        guard.gone.add(drone)
        play(viewer, 1)
        assert drone in viewer.before.drones and drone not in viewer.after.drones
        viewer.paused, viewer.blend = True, 0.5
        viewer.canvas.draw()
        viewer.paused = False
        assert drone not in viewer.drones and np.isfinite(viewer.camera.world.matrix).all()

    send(viewer, "key_down", key="c")
    play(viewer, 5)
    chased = viewer.chase
    remove(chased)
    assert viewer.chase is None
    play(viewer, 5)

    track, drone = next((track, drone) for track, drone in guard.owner.items() if drone is not None and drone != chased)
    viewer._look(track)
    play(viewer, 5)
    assert viewer.follow == track
    remove(drone)
    assert viewer.follow is None and track not in viewer.markers
    play(viewer, 5)

    send(viewer, "key_down", key="Escape")
    play(viewer, 30)  # back to the overview, where drones are in view
    send(viewer, "key_down", key="f")
    inspected = viewer.inspected
    assert viewer.show["Physics"] and inspected in viewer.drones
    remove(inspected)
    assert viewer.inspected != inspected
    play(viewer, 5)
    assert len(viewer.after.drones) == len(viewer.drones) > 0


def test_removals_and_breaches_are_events_and_mistakes_stand_out(viewer):
    play(viewer, 12)
    viewer.paused, viewer.goal_distance = True, None
    for _ in viewer.dishes:
        viewer.canvas.draw()
    plain = viewer.canvas.draw().copy()
    time, place = viewer.after.time, np.array([500.0, 500.0, 150.0])
    [(x, y)], _ = project(viewer.camera, (0, 0, 1200, 800), place)
    old = (Removal(time - 30, 3, place, 3, False, 12.4), Removal(time - 20, 4, place, 4, True, 5.0),
           Removal(time - 10, 5, place, None, False, np.inf))
    quiet = in_guard_mode(viewer, removals=old, breaches=((time - 5, 9),), scores={"stopped": 1, "warning": np.nan})
    assert [event[1:5] for event in viewer._events()] == [
        ("DRONE 9", THREAT, "BREACH", "an intruder got through"), ("T-005", WHITE, "MISTAKE", "nothing was there"),
        ("T-004", FRIEND, "MISTAKE", "a friend was removed"), ("T-003", THREAT, None, "threat removed, 12 s before the building")]
    assert [value for _, value, *_ in viewer._guard_scores(wide=True)] == ["1", "-", "- / -", "-", "-"]
    # These are long over. They stand in the list, with nothing left where it happened.
    assert coloured(quiet, THREAT, 315, 78, 6) > 20 and coloured(quiet, FRIEND, 315, 130, 6) > 20
    assert coloured(quiet, THREAT, x, y, 40) == coloured(quiet, FRIEND, x, y, 40) == 0

    fresh = in_guard_mode(viewer, removals=(Removal(time, 6, place, 6, False, 8.0),))
    assert coloured(fresh, THREAT, x, y, 40) > 50
    mistake = in_guard_mode(viewer, removals=(Removal(time, 6, place, 6, True, 8.0),))
    assert coloured(mistake, FRIEND, x, y, 40) > 50 and coloured(mistake, THREAT, x, y, 40) == 0
    in_guard_mode(viewer, breaches=((time, 9),))
    assert viewer.zone.rim.material.color.hex == THREAT
    in_guard_mode(viewer)
    assert viewer.zone.rim.material.color.hex == WHITE

    viewer.after = replace(viewer.after, guard=None)
    for _ in viewer.dishes:
        viewer.canvas.draw()
    np.testing.assert_array_equal(viewer.canvas.draw(), plain)


def test_the_real_guard_engine_runs_in_the_viewer(viewer):
    """Including the question whose answer gets a track removed in the same step."""
    viewer.seed, viewer.setup = 5, CHALLENGES["guard"]
    viewer._restart()
    decisive = 0
    for _ in range(110):
        play(viewer, 1)
        guard = viewer.after.guard
        removed = {r.track: r for r in guard.removals if r.time == viewer.after.time}
        for dish, id in guard.asking.items():
            assert viewer.dish_frames[dish].asked == id
            if id in removed:
                decisive += 1
                np.testing.assert_array_equal(viewer.dish_frames[dish].asked_at, removed[id].position)
                assert viewer.answers[id][1:] == (dish, guard.identities[id].reply)
    assert decisive and guard.scores["stopped"]
    viewer._restart()
    play(viewer, 2)


def test_the_prison_shows_removals_wings_and_launch_points(viewer):
    viewer.seed, viewer.setup = 7, CHALLENGES["prison"]
    viewer._restart()
    play(viewer, 2)
    assert viewer.prison and viewer.zone is not None
    far = np.linalg.norm(viewer.overview)
    lit = 0
    while not viewer.prison.removals:
        play(viewer, 1)
        lit = max(lit, *(glow.material.opacity for glow in viewer.glows))
        assert viewer.after.time < 70
    removal = viewer.prison.removals[0]
    assert removal.track in viewer.prison.launches and removal.track not in viewer.after.tracks
    assert "removed" in viewer._events()[0][4]
    assert any(i.ours for i in viewer.prison.identities.values()) and lit > 0.05
    # A delivery cannot be waited for, so one is put on screen.
    drone = min(viewer.prison.intruders)
    viewer.after = replace(viewer.after, guard=replace(
        viewer.prison, breaches=((viewer.after.time, drone),), wings={drone: 2}, scores={"breaches": 1}))
    viewer.paused = True
    viewer.canvas.draw()
    assert viewer._events()[0][3:5] == ("DELIVERED", "a parcel reached the south wing")
    viewer.paused = False
    for number in (1, 0):  # through a dish and back
        send(viewer, "key_down", key=str(number) if number else "Escape")
        play(viewer, 1)
    viewer.setup = CHALLENGES["city"]
    viewer._restart()
    play(viewer, 2)
    assert viewer.prison is None and np.linalg.norm(viewer.overview) > far


def test_the_skyline_draws_every_box_and_joins_the_railway():
    city = {  # number: kind, from, to
        8: ("tower", (100, 100, 0), (140, 140, 50)), 9: ("tower", (110, 110, 50), (130, 130, 90)),
        10: ("block", (200, 100, 0), (240, 140, 40)), 11: ("bridge", (140, 110, 30), (200, 116, 36)),
        12: ("roof", (205, 105, 40), (215, 115, 45)), 13: ("mast", (119, 119, 90), (121, 121, 110)),
        14: ("sign", (205, 139, 40), (235, 140, 50)), 15: ("crane", (150, 200, 60), (210, 204, 63)),
        16: ("canopy", (150, 100, 5), (190, 120, 6)), 17: ("road", (0, 900, 36), (1000, 916, 38)),
        18: ("pillar", (98, 802, 0), (102, 806, 12)), 19: ("tree", (170, 90, 4), (178, 98, 12)),
        20: ("deck", (100, 800, 12), (200, 808, 18)), 21: ("deck", (0, 800, 12), (100, 808, 18))}
    lo = np.array([[450, 450 + 20 * i, 0] for i in range(4)] + [
        [350, 350, 0], [350, 649, 0], [350, 350, 0], [649, 350, 0]] + [a for _, a, _ in city.values()], float)
    hi = np.array([[480, 460 + 20 * i, 14] for i in range(4)] + [
        [650, 351, 7], [650, 650, 7], [351, 650, 7], [650, 650, 7]] + [b for _, _, b in city.values()], float)
    skyline = Skyline(Site(lo, hi, ("wing",) * 4 + ("wall",) * 4 + tuple(kind for kind, _, _ in city.values())))

    meshes = {i: (mesh, 24 * row) for boxes, mesh in skyline.city for row, i in enumerate(boxes)}
    assert meshes.keys() == set(range(8, 19))
    for i in meshes:
        def extent(mesh, first):
            corners = mesh.geometry.positions.data[first:first + 24]
            return corners.min(axis=0), corners.max(axis=0)

        for glass in (True, False):
            skyline.turn_to_glass(np.arange(len(lo)) == i if glass else np.zeros(len(lo), bool))
            shown, gone = [extent(*meshes[i]), extent(skyline.ghosts, 24 * i)][::-1 if glass else 1]
            np.testing.assert_allclose(shown, (lo[i], hi[i]), rtol=1e-5)
            np.testing.assert_array_equal(*gone)  # it has no size
    skyline.turn_to_glass(np.arange(len(lo)) == 1)
    assert [b.material is b.ghost for b in skyline.prison] == [i == 1 for i in range(8)]

    [tube] = skyline.tubes  # clear to the spectator, but it hides drones from the dishes
    skyline.close_tubes(True)
    assert tube.material is skyline.shell and not tube.material.alpha_mode == "blend"
    [(train, start, end, axis)] = skyline.trains  # two pieces make one line
    assert axis == 0 and start < 30 and end > 170
    for time in np.arange(0, 60, 0.5):
        skyline.update(time)
        assert start <= train.local.position[0] <= end and 12 < train.local.position[2] < 18
        cars = skyline.traffic.geometry.positions.data
        assert cars[:, :2].min() >= 0 and cars[:, :2].max() <= 1000 and set(np.unique(cars[:, 2].round(1))) == {np.float32(1.4), np.float32(38.4)}
    assert free_lanes(lo[8:11, 0], hi[8:11, 0]) == [50, 170, 620]
