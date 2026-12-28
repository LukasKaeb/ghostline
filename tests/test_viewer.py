"""Drives the real viewer without a window. Needs a GPU, or a software Vulkan driver."""

from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("pygfx")
import wgpu
from rendercanvas.offscreen import RenderCanvas

from autotrack.obstacles import Obstacles
from autotrack.viewer import Viewer, direction, project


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
    click(viewer, 150, 458)  # start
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
    send(viewer, "key_down", key="Escape")
    assert viewer.chase is None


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
