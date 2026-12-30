"""Desktop 3D viewer: a native window, drawn on the GPU (Metal, Vulkan or DirectX 12).

uv run ghostline [challenge] [--seed N]

The simulation runs in a process of its own, a step ahead of the display. The display blends between
the last two steps, so motion is smooth at any frame rate.
"""

import argparse
import time
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pygfx as gfx
import imgui_bundle
import pylinalg as la
from imgui_bundle import imgui
from pygfx.renderers.wgpu.engine.update import ensure_wgpu_object
from wgpu.utils.imgui import ImguiRenderer

from .city import CHALLENGES, DT, HEIGHT, SIZE, Challenge, build_city
from .flight import MAX_ROTOR_THRUST, RACING_THRUST, WEIGHT, FlightForces
from .forecast import Paths
from .guard import Identity
from .prison import WINGS, Intent, PrisonView
from .models import (
    BLACK, CONTACT, DRONE_COLOURS, FRIEND, GREY, HIDDEN, VERDICTS, WHITE, WIND, Building, Drone, Station, TrackMarker,
    WindStreaks, WingGlow, Zone, make_land, make_streets, see_through)
from .session import FORECAST_SECONDS, RemoteSession, Snapshot, TrackView

CENTRE = np.array([SIZE / 2, SIZE / 2, HEIGHT * 0.25])
OVERVIEW = np.array([0.6, -1.03, 0.82]) * SIZE  # camera position relative to the centre
DETECTION_STEPS = 4  # how many steps a detection stays visible while it fades
DISH_PIXELS = (600, 400)  # size of the small dish pictures
MARGIN = 14  # between the panels and the window edge
PANEL = 300  # width of the panel on the left
BAR = 52  # height of the bar at the top
LENS = 45  # degrees
FORECAST = "#66dbff"
THRUST_COLOUR, DRAG_COLOUR, WEIGHT_COLOUR = "#53e6bb", "#ffae58", "#bfafff"
FORCE_COLOURS = (THRUST_COLOUR, DRAG_COLOUR, WEIGHT_COLOUR)
BEAM_FADE = 0.75  # simulated seconds after the last contact
TYPES = {"Camera drones": 0.0, "Racing drones": 1.0, "Both": 0.5}  # share of racing drones
ACCENTS = (imgui.Col_.check_mark, imgui.Col_.slider_grab, imgui.Col_.slider_grab_active, imgui.Col_.tab_selected_overline)
# Guard mode
THREAT = VERDICTS["threat"]
UNDECIDED = Identity("unknown", np.nan, np.nan, np.inf)  # a track that has no identity yet
EFFECT = 2.0  # simulated seconds that a removal, a breach or an answer stays in the picture
EVENTS = 5  # lines in the event list
EVENT_SIZE = (430, 26)  # of one line
ASK_DASH = 36.0  # metres from one dash of a question to the next


@dataclass
class _DishFrame:
    """Keep the overlay with its picture while the other thumbnails refresh."""

    aim: np.ndarray
    rim: np.ndarray
    tracks: dict[int, tuple[TrackView, np.ndarray]]
    lines: dict[int, tuple[np.ndarray, str, float]]  # endpoint, colour, opacity
    asked: int | None = None  # guard mode: the track that this dish asks instead of scanning
    asked_at: np.ndarray | None = None

    def contact_colour(self, id: int) -> str:
        line = self.lines.get(id)
        return line[1] if line else CONTACT


def mix_angle(a, b, f):
    return a + ((b - a + np.pi) % (2 * np.pi) - np.pi) * f


def direction(azimuth, elevation) -> np.ndarray:
    return np.array([np.cos(elevation) * np.cos(azimuth), np.cos(elevation) * np.sin(azimuth), np.sin(elevation)])


def tint(colour: str, alpha: float = 1.0) -> imgui.ImVec4:
    return imgui.ImVec4(*gfx.Color(colour).rgb, alpha)


def ink(colour: str, alpha: float = 1.0) -> int:
    return imgui.get_color_u32(tint(colour, alpha))


def project(camera, rect, points) -> tuple[np.ndarray, np.ndarray]:
    """Window coordinates inside `rect`, which shows the camera's picture, and whether each point is in front of it."""
    x, y, w, h = rect
    points = np.atleast_2d(points)
    ndc = la.vec_transform(points, camera.camera_matrix)
    front = (points - camera.world.position) @ camera.world.forward > 1
    return np.stack([x + (ndc[:, 0] + 1) / 2 * w, y + (1 - ndc[:, 1]) / 2 * h], axis=1), front


def draw_brackets(paint, x: float, y: float, r: float, colour: int, thickness: float = 1.5) -> None:
    """The four corners of a square."""
    for i in (-1, 1):
        for j in (-1, 1):
            corner = (x + i * r, y + j * r)
            paint.add_line(corner, (x + i * r * 0.45, corner[1]), colour, thickness)
            paint.add_line(corner, (corner[0], y + j * r * 0.45), colour, thickness)


def draw_mark(paint, x: float, y: float, r: float, verdict: str, colour: int, thickness: float = 1.5) -> None:
    """Brackets for a track, a circle for a friend, a diamond for a threat. The shape says it without the colour."""
    if verdict == "friend":
        paint.add_circle((x, y), 0.9 * r, colour, thickness=thickness)
    elif verdict == "threat":
        paint.add_quad((x, y - 1.2 * r), (x + 1.2 * r, y), (x, y + 1.2 * r), (x - 1.2 * r, y), colour, thickness + 0.7)
    else:
        draw_brackets(paint, x, y, r, colour, thickness)


def draw_dashes(paint, start, end, colour: int, thickness: float, phase: float = 0, period: float = 14) -> None:
    """A dashed line. The dashes run towards `end` as `phase` grows."""
    start, way = np.asarray(start), np.asarray(end) - start
    length = np.linalg.norm(way)
    for at in np.arange(phase % period - period, length, period):
        a, b = np.clip((at, at + period / 2), 0, length) / max(length, 1e-9)
        if b > a:
            paint.add_line(tuple(start + a * way), tuple(start + b * way), colour, thickness)


def describe(identity: Identity | Intent, short: bool = False) -> str:
    """The verdict in words. An open case adds how likely it is hostile and when it could arrive.

    The short form leaves out what the shape of the mark already says.
    """
    parts = [word(identity).upper()] * (not short or identity.verdict == "threat")
    if getattr(identity, "wing", None) is not None:
        return f"TO THE {WINGS[identity.wing].upper()}"
    if identity.verdict == "unknown" and np.isfinite(identity.hostile):
        parts.append(f"{identity.hostile:.0%}")
    if identity.verdict != "friend" and np.isfinite(identity.arrival):
        parts.append(f"{identity.arrival:.0f} S")
    return (" · " if short else " ").join(parts)


def word(identity: Identity | Intent) -> str:
    """The verdict as the mode calls it. In a prison nobody is a friend but the drone on patrol."""
    names = {"friend": "patrol", "threat": "alarm"} if isinstance(identity, Intent) else {}
    return names.get(identity.verdict, identity.verdict)


def draw_force(paint, origin: np.ndarray, vector: np.ndarray, colour: str) -> None:
    """Arrow with a dark edge, readable over both the drone and the skyline."""
    length = np.linalg.norm(vector)
    if length < 10:
        return
    along = vector / length
    across = np.array([-along[1], along[0]])
    tip = origin + vector
    size = min(12, length * 0.4)
    base = tip - size * along
    for width, stroke in ((5, ink(BLACK, 0.72)), (2.5, ink(colour))):
        paint.add_line(tuple(origin + 4 * along), tuple(base + 0.3 * size * along), stroke, width)
    wing = size * 0.42 * across
    paint.add_triangle_filled(tuple(tip), tuple(base - wing), tuple(base + wing), ink(colour))


class Viewer:
    def __init__(self, canvas, seed: int = 0, challenge: str | Challenge = "city"):
        self.canvas = canvas
        self.seed, self.setup = seed, CHALLENGES.get(challenge, challenge)  # as chosen in the settings
        self.running = self.seed, self.setup
        self.session = RemoteSession(seed, challenge)
        self.speed, self.paused = 1.0, False
        self.show = dict.fromkeys(
            ("Dish cameras", "Beams", "Sight lines", "True drones", "Uncertainty", "Trails", "Detections", "Speeds"), True)
        self.show["Predictions"] = False
        self.show["Physics"] = False
        self.follow: int | None = None
        self.pov: int | None = None  # the dish whose camera fills the window
        self.goal_distance: float | None = None
        self.chase: int | None = None  # the real drone that the camera flies behind
        self.inspected: int | None = None  # a simulated drone in the overview, independent of track IDs
        self.last_frame = time.perf_counter()

        self.renderer = gfx.WgpuRenderer(canvas)
        self.camera = gfx.PerspectiveCamera(LENS, depth_range=(2, 12000))
        self.camera.world.reference_up = (0, 0, 1)
        self.camera.local.position = CENTRE + OVERVIEW
        self.controller = gfx.OrbitController(self.camera, target=CENTRE, register_events=self.renderer)
        self.orbit_damping = self.controller.damping
        self.gui = ImguiRenderer(self.renderer.device, canvas)
        self.picture_refs: list = []
        self.old_pictures: list = []  # of the simulation before a restart
        self._begin(self.session.step().result())
        self.gui.set_gui(self._draw_gui)
        self._style_gui()
        self.renderer.add_event_handler(self._on_key, "key_down")
        self.renderer.add_event_handler(self._on_wheel, "wheel")
        canvas.request_draw(self.frame)

    # Simulation

    def _begin(self, first: Snapshot) -> None:
        """Show a simulation from its first step on."""
        sim, system = build_city(self.seed, challenge=self.setup)  # only for what never changes: buildings and dishes
        self.buildings, self.dishes = sim.obstacles, system.sensors
        self.running = self.seed, self.setup
        self.commands: list[tuple] = []  # for the next step
        self.before = self.after = first
        self.blend = 0.0
        self.upcoming = self.session.step()
        self.gaze = first.aims.copy()  # where the dish cameras look: the aims, smoothed because dishes jump about
        # Wider than the beam. The near plane cuts away the dish itself.
        *self.dish_cameras, self.pov_camera = (
            gfx.PerspectiveCamera(46, depth_range=(25, 12000)) for _ in range(len(self.dishes) + 1))
        for camera in (*self.dish_cameras, self.pov_camera):
            camera.world.reference_up = (0, 0, 1)
        # The small dish pictures. Drawing the scene is the expensive part, so each frame renews only one.
        self.old_pictures += self.picture_refs  # a restart comes from the panel, while this frame still draws them
        self.pictures = [gfx.Texture(dim=2, size=(*DISH_PIXELS, 1), format="rgba8unorm") for _ in self.dishes]
        # Textures are written in linear colour, but the panel expects display colour.
        self.dish_renderers = [gfx.WgpuRenderer(picture, gamma_correction=1 / 2.2) for picture in self.pictures]
        self.picture_refs = []
        self.picture_frames: dict[int, _DishFrame] = {}
        self.next_picture = 0
        self._build_scene()
        self.wind = WindStreaks(sim.wind)
        self.scene.add(self.wind)
        self._look(None)
        if self.setup.racing == 1:  # from high above, even a fast drone seems slow
            self._chase_next()

    def _advance(self, elapsed: float) -> None:
        if self.paused:
            return
        self.blend += elapsed * self.speed / DT
        while self.blend >= 1:
            if not self.upcoming.done():
                self.blend = 1.0  # the simulation is behind, so hold the picture until it catches up
                return
            self.before, self.after = self.after, self.upcoming.result()
            commands, self.commands = self.commands, []
            self.upcoming = self.session.step(commands)
            self.blend -= 1
            self._step_shown()

    def _step_shown(self) -> None:
        for id, drone in self.drones.items():
            if id in self.before.drones:
                drone.path.extend(self.before.drones[id][0])
        for id, track in self.before.tracks.items():
            if id in self.markers:
                self.markers[id].path.append((track.position, self._look_of(id, track)))
        self.recent.append(self.before.detections)
        if self.follow is not None and self.follow not in self.after.tracks:
            self.follow = None
            if self.after.guard is not None:  # removed at close range, so nothing would be left to see here
                self.goal_distance = float(np.linalg.norm(self.overview))
        if self.after.guard is not None:
            self.answers.update({id: (self.after.time, dish, self._identity(id).reply)
                                 for dish, id in self.after.guard.asking.items()})

    def _hidden(self, track: TrackView) -> bool:
        """No dish sees it, and buildings are the reason."""
        return track.unseen > 0 and len(track.blocked_for) == len(self.dishes)

    # Guard mode

    @property
    def now(self) -> float:
        """The simulated time on screen."""
        return self.before.time + self.blend * (self.after.time - self.before.time)

    @property
    def prison(self) -> PrisonView | None:
        return self.after.guard if isinstance(self.after.guard, PrisonView) else None

    @property
    def overview(self) -> np.ndarray:
        """Where the camera is in the overview, relative to the centre. A prison is lower than a city."""
        return OVERVIEW * (0.66 if self.prison else 1)

    @property
    def accent(self) -> str:
        """Marks what is chosen in the window. In guard mode yellow is a verdict, so white does that."""
        return CONTACT if self.after.guard is None else WHITE

    def _identity(self, id: int) -> Identity | None:
        """What guard mode believes about a track. None in any other mode."""
        guard = self.after.guard
        return None if guard is None else guard.identities.get(id, UNDECIDED)

    def _look_of(self, id: int, track: TrackView) -> bool | str:
        """What colours the marker of a track: its verdict, or outside guard mode whether it is hidden."""
        identity = self._identity(id)
        return identity.verdict if identity else self._hidden(track)

    def _asker(self, id: int) -> int | None:
        """The dish that asked this track a moment ago, so that the answer can be read."""
        time, dish, _ = self.answers.get(id, (-np.inf, None, None))
        return dish if self.now - time < EFFECT else None

    def _events(self) -> list[tuple]:
        """Removals and breaches, the latest first: time, name, colour, what went wrong if anything, what happened, where."""
        if self.prison:
            return self._prison_events()
        guard = self.after.guard
        roof = np.array([*guard.building.mean(axis=0)[:2], guard.building[1, 2]])
        events = [(time, f"DRONE {drone}", THREAT, "BREACH", "an intruder got through", roof)
                  for time, drone in guard.breaches]
        for r in guard.removals:
            if r.friend:
                colour, wrong, text = FRIEND, "MISTAKE", "a friend was removed"
            elif r.drone is None:
                colour, wrong, text = WHITE, "MISTAKE", "nothing was there"
            else:
                warning = f", {r.warning:.0f} s before the building" if np.isfinite(r.warning) else ""
                colour, wrong, text = THREAT, None, f"threat removed{warning}"
            events.append((r.time, f"T-{r.track:03}", colour, wrong, text, r.position))
        return sorted(events, key=lambda event: -event[0])

    def _prison_events(self) -> list[tuple]:
        events = []
        for c in self.prison.calls:
            text = "a delivery is on its way" if c.wing is None else f"it flies to the {WINGS[c.wing].lower()}"
            events.append((c.time, f"T-{c.track:03}", THREAT, None, text, c.position))
        for o in self.prison.outcomes:
            wing = "" if o.wing is None else WINGS[o.wing].lower()
            colour, wrong, text = {
                "in time": (WHITE, None, f"officers wait at the {wing}, told {o.lead:.0f} s before"),
                "late": (THREAT, "LATE", f"officers had only {o.lead:.0f} s to reach the {wing}"),
                "wrong wing": (THREAT, "DELIVERED", f"it went to the {wing} instead"),
                "missed": (THREAT, "DELIVERED", f"nobody was sent to the {wing}"),
                "false alarm": (WHITE, "MISTAKE", "that was no delivery")}[o.kind]
            events.append((o.time, "FALSE ALARM" if o.drone is None else f"DRONE {o.drone}", colour, wrong, text, o.position))
        return sorted(events, key=lambda event: -event[0])

    def _update_wings(self) -> None:
        """How likely each wing is next. A named wing stays red until the drone leaves."""
        intents = [i for i in self.prison.identities.values() if i.verdict != "friend"]
        named = {i.wing for i in intents if i.wing is not None and np.isfinite(i.arrival)}
        for wing, glow in enumerate(self.glows):
            chance = max((i.wings[wing] for i in intents if i.wing is None), default=0)
            glow.show(1 if wing in named else 0.8 * chance, wing in named)

    def _update_guard(self) -> None:
        """The protected building and the zone around it."""
        guard, zone = self.after.guard, self.zone
        if zone is not None and not (guard and np.array_equal(guard.building, zone.box) and guard.reach == zone.reach):
            self.scene.remove(zone)
            self.zone = None
        if guard is not None:
            if self.zone is None:
                self.zone = Zone(guard.building, guard.reach)
                self.scene.add(self.zone)
            through = [o.time for o in guard.outcomes if o.kind in ("late", "wrong wing", "missed")] if self.prison else [
                time for time, _ in guard.breaches]
            self.zone.alarm(any(0 <= self.now - time + DT < 2 * EFFECT for time in through))
        if self.prison:
            self._update_wings()

    # Scene

    def _build_scene(self) -> None:
        self.scene = scene = gfx.Scene()
        scene.add(gfx.Background(None, gfx.BackgroundMaterial("#191d1f", "#050607")))
        scene.add(gfx.AmbientLight("#ffffff", 0.7))
        sun = gfx.DirectionalLight("#ffffff", 2.4, cast_shadow=True)
        sun.local.position = CENTRE + np.array([-500, -350, 900])
        sun.target.local.position = CENTRE
        sun.shadow.camera.width = sun.shadow.camera.height = 1.5 * SIZE
        sun.shadow.camera.depth_range = (10, 2500)
        sun.shadow.bias = 0.0005
        night = self.prison is not None
        if night:
            sun.intensity = 0.9
        scene.add(sun, make_land(), make_streets((100, 300, 700, 900), wood=260) if night else make_streets())
        self.blocks = [Building(lo, hi, lit=night and i < len(WINGS))
                       for i, (lo, hi) in enumerate(zip(self.buildings.lo, self.buildings.hi))]
        self.glows = [WingGlow(lo, hi) for lo, hi in zip(self.buildings.lo[:4], self.buildings.hi[:4])] if night else []
        scene.add(*self.glows)
        scene.add(*self.blocks)

        lines = []
        for f in np.linspace(0, SIZE, 11):
            lines += [(f, 0, 1), (f, SIZE, 1), (0, f, 1), (SIZE, f, 1)]
        scene.add(gfx.Line(
            gfx.Geometry(positions=np.float32(lines)),
            gfx.LineSegmentMaterial(1, color=WHITE, **see_through(0.1))))

        self.stations = [Station(dish) for dish in self.dishes]
        scene.add(*self.stations)
        self.drones: dict[int, Drone] = {}
        self.markers: dict[int, TrackMarker] = {}
        self.recent: deque = deque(maxlen=DETECTION_STEPS)
        nothing = gfx.Geometry(positions=np.full((2, 3), np.nan, np.float32), colors=np.ones((2, 4), np.float32))
        self.dots = gfx.Points(nothing, gfx.PointsMaterial(4, color_mode="vertex", **see_through(1)))
        self.sight = gfx.Line(nothing, gfx.LineSegmentMaterial(1.2, color_mode="vertex", **see_through(1)))
        self.glow = gfx.Line(nothing, gfx.LineSegmentMaterial(7, color_mode="vertex", **see_through(0.18)))
        self.streaks = gfx.Line(nothing, gfx.LineMaterial(4, color_mode="vertex", **see_through(1)))
        self.streaks.render_order = 1  # over the trails of the tracks
        self.ask = gfx.Line(nothing, gfx.LineSegmentMaterial(3, color_mode="vertex", **see_through(1)))
        scene.add(self.dots, self.glow, self.sight, self.streaks, self.ask)
        self.zone: Zone | None = None
        self.answers: dict[int, tuple[float, int, str | None]] = {}  # by track: when a dish last asked it, which, and the reply
        self.glass = np.zeros(len(self.blocks), bool)

    def _sync(self, pool: dict, wanted, make) -> None:
        """Create objects for new ids and remove those whose id is gone. `make` gets the id."""
        for id in pool.keys() - wanted.keys():
            self.scene.remove(pool.pop(id))
        for id in wanted.keys() - pool.keys():
            pool[id] = make(id)
            self.scene.add(pool[id])

    def _track_position(self, id: int) -> np.ndarray:
        """Where to draw a track of the `after` snapshot at this moment."""
        now = self.after.tracks[id]
        old = self.before.tracks.get(id)
        start = old.position if old else now.position - now.velocity * DT
        return start + (now.position - start) * self.blend

    def _drone_sample(self, id: int, before: dict, after: dict) -> tuple[np.ndarray, ...]:
        """Interpolate poses and loads on the same clock, including the previous step's last sample."""
        values = after[id]
        last = len(values[0]) - 1
        at = self.blend * last
        if id in before and self.before is not self.after:
            at = self.blend * (last + 1) - 1
            if at < 0:
                return tuple(-at * old[-1] + (1 + at) * new[0] for old, new in zip(before[id], values))
        i = int(np.floor(at))
        f = at - i
        return tuple(v[i] * (1 - f) + v[min(i + 1, last)] * f for v in values)

    def _drone_pose(self, id: int) -> tuple[np.ndarray, np.ndarray]:
        position, attitude = self._drone_sample(id, self.before.drones, self.after.drones)
        return position, attitude / np.linalg.norm(attitude)

    def _drone_forces(self, id: int) -> FlightForces:
        return FlightForces(*self._drone_sample(id, self.before.forces, self.after.forces))

    def _update_scene(self) -> None:
        a, b, f = self.before, self.after, self.blend
        guard = b.guard
        self.aims = mix_angle(a.aims, b.aims, f)
        for station, aim in zip(self.stations, self.aims):
            station.aim(*aim)

        self._sync(self.drones, b.drones, lambda id: Drone(id in b.racing))
        for id, drone in self.drones.items():
            drone.local.position, drone.local.rotation = self._drone_pose(id)
            drone.visible = self.show["True drones"]
            drone.paint(drone.racing if guard is None else id in guard.intruders)
        self._update_streaks()

        self._sync(self.markers, b.tracks, lambda id: TrackMarker())
        for id, marker in self.markers.items():
            track = b.tracks[id]
            cov = track.cov
            if id in a.tracks:
                cov = a.tracks[id].cov * (1 - f) + cov * f
            marker.place(self._track_position(id), cov, self._look_of(id, track))
            marker.ellipsoid.visible = self.show["Uncertainty"]
            marker.trail.visible = self.show["Trails"]
            marker.meshes[0].visible = self.chase is None  # from nearby, only the grid, or it would colour the whole view

        # Noise and false alarms can fall below the ground, where nothing should be drawn.
        groups = [d[d[:, 2] > 0] for d in self.recent]
        points = np.concatenate([np.full((1, 3), np.nan), *groups]).astype(np.float32)
        colours = np.tile(np.float32(gfx.Color(WHITE).rgba), (len(points), 1))
        ages = np.repeat(np.arange(len(groups))[::-1] + f, [len(g) for g in groups])
        colours[1:, 3] = np.clip(1 - ages / DETECTION_STEPS, 0, 1)
        self.dots.geometry = gfx.Geometry(positions=points, colors=colours)
        self._update_sight_lines()
        self._update_guard()

        # Buildings between the camera and the drone that it stays with turn to glass.
        self.glass = np.zeros(len(self.blocks), bool)
        if self.chase in self.drones or self.follow is not None:
            place = self._track_position(self.follow) if self.chase is None else self._drone_pose(self.chase)[0]
            self.glass = np.isfinite(self.buildings.hits(self.camera.local.position, place[None])[0])

    def _update_streaks(self) -> None:
        """Where each drone was in the last moments. The faster it flies, the longer the streak."""
        points, colours = [np.full((2, 3), np.nan)], [np.zeros((2, 4))]
        for id, drone in self.drones.items():
            flown = self.after.drones[id][0]
            line = np.array([*drone.path, *flown[: int(self.blend * len(flown))], drone.local.position])
            rgba = np.tile((*gfx.Color(DRONE_COLOURS[drone.red]).rgb, 0.0), (len(line), 1))
            rgba[:, 3] = np.linspace(0, 0.9 if drone.racing else 0.5, len(line)) ** 1.5
            points += [line, np.full((1, 3), np.nan)]  # the gap to the next one
            colours += [rgba, np.zeros((1, 4))]
        self.streaks.geometry = gfx.Geometry(
            positions=np.concatenate(points).astype(np.float32), colors=np.concatenate(colours).astype(np.float32))

    def _update_sight_lines(self) -> None:
        """Join current contacts in yellow. Obstructed lines end at the first wall in orange.

        In guard mode these colours are verdicts, so the lines are white and grey there.
        """
        guard = self.after.guard
        seen, walled = (CONTACT, HIDDEN) if guard is None else (WHITE, GREY)
        points, colours = [np.full((2, 3), np.nan)], [np.zeros((2, 4))]
        tracks = {id: (track, self._track_position(id)) for id, track in self.after.tracks.items()}
        self.dish_frames = [
            _DishFrame(aim, station.points[1:] + dish.position, tracks, {})
            for aim, station, dish in zip(self.aims, self.stations, self.dishes)]

        predictions = self.show["Predictions"]
        for id, (track, position) in tracks.items():
            explain = id == self.follow or self._hidden(track)
            old = self.before.tracks.get(id)
            for i, dish in enumerate(self.dishes):
                if predictions:
                    start = max(0, 1 - old.contact_age[i] / BEAM_FADE) if old else 0
                    end = max(0, 1 - track.contact_age[i] / BEAM_FADE)
                    alpha = start + (end - start) * self.blend
                else:
                    alpha = 0.6 if track.contact_age[i] == 0 else 0
                if not alpha and not (explain and i in track.blocked_for):
                    continue
                hit = self.buildings.first_hit(dish.position, position[None])[0]
                blocked = np.isfinite(hit)
                tip = dish.position + (position - dish.position) * hit if blocked else position
                colour = walled if blocked else seen
                # The overview also explains hidden tracks that this dish never saw.
                if alpha:
                    live = track.contact_age[i] == 0
                    self.dish_frames[i].lines[id] = (tip, colour if live or blocked else GREY, alpha)
                if blocked and explain:
                    alpha = 0.8 if id == self.follow else 0.4
                elif not alpha:
                    continue
                points.append(np.array([dish.position, tip]))
                colours.append(np.tile((*gfx.Color(colour).rgb, alpha * (1 if guard is None else 0.6)), (2, 1)))
        self.sight.geometry = gfx.Geometry(
            positions=np.concatenate(points).astype(np.float32), colors=np.concatenate(colours).astype(np.float32))
        self.glow.geometry = self.sight.geometry

        # A dish that asks a track: dashes that run from the dish to it, in the colour of its verdict.
        points, colours = [np.full((2, 3), np.nan)], [np.zeros((2, 4))]
        # The answer can get the track removed in the same step. Then the dashes run to where it was.
        places = {r.track: r.position for r in getattr(guard, "removals", ()) if r.time == self.after.time}
        places.update({id: position for id, (_, position) in tracks.items()})
        for i, id in guard.asking.items() if guard else ():
            if id in places and i < len(self.dishes):
                self.dish_frames[i].asked, self.dish_frames[i].asked_at = id, places[id]
                start, way = self.dishes[i].position, places[id] - self.dishes[i].position
                length = np.linalg.norm(way)
                at = np.arange((150 * self.now) % ASK_DASH - ASK_DASH, length, ASK_DASH)
                ends = np.stack([at, at + ASK_DASH / 2], axis=1).clip(0, length).reshape(-1, 1) / length
                points.append(start + ends * way)
                colours.append(np.tile(gfx.Color(VERDICTS[self._identity(id).verdict]).rgba, (len(ends), 1)))
        self.ask.geometry = gfx.Geometry(
            positions=np.concatenate(points).astype(np.float32), colors=np.concatenate(colours).astype(np.float32))

    # Cameras

    def _look(self, follow: int | None) -> None:
        """Fly to a track and stay with it, or back to the overview."""
        self.show["Physics"] = False
        self.follow, self.pov, self.chase = follow, None, None
        self.camera.fov = LENS
        if follow is None:
            self.goal_distance = float(np.linalg.norm(self.overview))
        else:
            self.goal_distance = max(260.0, 9 * self.after.tracks[follow].sigma)

    def _chase_next(self) -> None:
        """Fly behind a real drone, or behind the next one. Racing drones come first."""
        ids = sorted(self.after.drones, key=lambda id: (id not in self.after.racing, id))
        if not ids:
            return
        self.follow = self.pov = self.goal_distance = None
        if self.show["Physics"] and self.chase is None and self.inspected in ids:
            self.chase = self.inspected
        else:
            self.chase = ids[(ids.index(self.chase) + 1) % len(ids)] if self.chase in ids else ids[0]
        self.course = np.zeros(3)  # the smoothed velocity of the drone

    def _toggle_physics(self) -> None:
        """Keep the spectator's viewpoint. Only a chase camera moves in for a close-up."""
        self.show["Physics"] = self.show["True drones"] and not self.show["Physics"]
        if self.show["Physics"]:
            self.pov = self.inspected = None

    def _fly_behind(self, elapsed: float) -> None:
        position = self._drone_pose(self.chase)[0]
        flown = self.after.drones[self.chase][0]
        velocity = (flown[-1] - flown[0]) / (DT * (len(flown) - 1) / len(flown))
        fresh = not self.course.any()
        self.course += (velocity - self.course) * (1 if fresh else 1 - np.exp(-3 * elapsed * self.speed * (not self.paused)))
        speed = np.linalg.norm(self.course)
        if self.show["Physics"]:
            # Offset the camera sideways so that drag along the flight path is visible.
            heading = np.arctan2(self.course[1], self.course[0])
            forward = np.array([np.cos(heading), np.sin(heading), 0])
            right = np.cross(forward, [0, 0, 1])
            self.camera.local.position = position - 10 * forward + 16 * right + (0, 0, 7)
            self.camera.look_at(position)
            self.camera.fov = LENS
            return
        ahead = np.array([*self.course[:2], 0.3 * self.course[2]]) + 1e-3
        ahead /= np.linalg.norm(ahead)
        self.camera.local.position = position - 26 * ahead + (0, 0, 9)
        self.camera.look_at(position + 25 * ahead)
        self.camera.fov = LENS + min(speed, 40)  # a wide view makes the surroundings rush by

    def _look_through(self, dish: int) -> None:
        """Fill the window with the camera of a dish, or leave it if it is already shown."""
        self.show["Physics"] = False
        self.pov = None if self.pov == dish else dish

    def _update_cameras(self, elapsed: float) -> None:
        self.gaze = mix_angle(self.gaze, self.aims, 1 - np.exp(-5 * elapsed * self.speed * (not self.paused)))
        self.controller.enabled = self.pov is None and self.chase is None
        # A damped zoom reuses the camera position from wheel-down while the track moves away.
        self.controller.damping = 0 if self.follow is not None else self.orbit_damping
        if self.chase is not None:
            if self.chase in self.after.drones:
                self._fly_behind(elapsed)
            else:
                self._look(None)
            return
        if self.follow is None and self.goal_distance is None:
            return
        ease = 1 - np.exp(-5 * elapsed)
        target = self.controller.target
        goal = CENTRE if self.follow is None else self._track_position(self.follow)
        offset = self.camera.local.position - target
        distance = np.linalg.norm(offset)
        if self.goal_distance is not None:
            offset *= 1 + (self.goal_distance / distance - 1) * ease
            arrived = np.linalg.norm(goal - target) < 5 and abs(self.goal_distance / distance - 1) < 0.02
            if arrived:
                self.goal_distance = None
        target = target + (goal - target) * ease
        self.camera.local.position = target + offset
        self.controller.target = target

    def _thumbnails(self) -> list[tuple[float, float, float, float]]:
        """Where the small dish pictures go: x, y, width, height."""
        if not self.show["Dish cameras"]:
            return []
        width, height = self.canvas.get_logical_size()
        n, gap = len(self.dishes), 8
        h = min((height - BAR - 2 * MARGIN - (n - 1) * gap) / n, 180, 0.18 * width)
        w = h * DISH_PIXELS[0] / DISH_PIXELS[1]
        return [(width - MARGIN - w, BAR + MARGIN + i * (h + gap), w, h) for i in range(n)]

    def _render(self) -> None:
        while self.old_pictures:
            self.gui.backend.unregister_texture(self.old_pictures.pop())
        self._set_dish_mode(True)
        if self.show["Dish cameras"]:
            for i in range(len(self.dishes)) if not self.picture_refs else [self.next_picture]:
                self._point_camera(i, self.dish_cameras[i])
                self.dish_renderers[i].render(self.scene, self.dish_cameras[i])
                self.picture_frames[i] = self.dish_frames[i]
            self.next_picture = (self.next_picture + 1) % len(self.dishes)
            if not self.picture_refs:
                self.picture_refs = [self.gui.backend.register_texture(ensure_wgpu_object(p).create_view()) for p in self.pictures]
        if self.pov is None:
            self._set_dish_mode(False)
            for drone in self.drones.values():  # large from afar, so that it can be seen, and small from nearby
                distance = np.linalg.norm(drone.local.position - self.camera.local.position)
                drone.local.scale = (np.clip(distance / 900, 0.2, 1),) * 3
            self.renderer.render(self.scene, self.camera)
        else:
            self._point_camera(self.pov, self.pov_camera)
            self.renderer.render(self.scene, self.pov_camera)

    def _point_camera(self, i: int, camera) -> None:
        camera.local.position = self.dishes[i].position
        camera.look_at(self.dishes[i].position + direction(*self.gaze[i]))

    def _set_dish_mode(self, on: bool) -> None:
        """Dish cameras show the plain world. What the tracker knows is drawn on top as a display."""
        tracking = not on and not self.show["Physics"]
        self.dots.visible = self.show["Detections"] and (on or tracking)
        self.streaks.visible = self.show["True drones"] and (on or tracking or self.chase is None)
        self.wind.visible = not on and self.show["Physics"] and self.chase is None and self.wind.speed > 0
        if self.wind.visible:
            self.wind.update(self.now)
        for station in self.stations:
            station.beam.visible = self.show["Beams"] and tracking
        for marker in self.markers.values():
            marker.visible = tracking
        self.sight.visible = self.show["Sight lines"] and tracking
        self.glow.visible = self.sight.visible and self.show["Predictions"]
        self.ask.visible = tracking
        for drone in self.drones.values():
            drone.local.scale = (1, 1, 1)
        for block, glass in zip(self.blocks, self.glass):
            block.material = block.ghost if glass and not on else block.solid

    # Input

    def _on_wheel(self, event) -> None:
        self.goal_distance = None  # the user takes over the zoom

    def _on_key(self, event) -> None:
        if event.key == "p":
            self.show["Predictions"] = not self.show["Predictions"]
        if event.key in [str(i + 1) for i in range(len(self.dishes))]:
            self._look_through(int(event.key) - 1)
        action = {" ": self._toggle_pause, "n": self._add_drone, "r": self._restart, "c": self._chase_next,
                  "f": self._toggle_physics, "Escape": lambda: self._look(None)}.get(event.key)
        if action:
            action()

    def _toggle_pause(self) -> None:
        self.paused = not self.paused

    def _add_drone(self, racing: bool | None = None) -> None:
        self.commands.append(("add_drone", racing))

    def _restart(self) -> None:
        """Start again, with the current settings."""
        self.paused = False
        self._begin(self.session.step([("restart", self.seed, self.setup)]).result())

    # Panels

    def _style_gui(self) -> None:
        folder = Path(imgui_bundle.__file__).parent / "assets/fonts/Roboto"
        self.regular, self.bold = (
            imgui.get_io().fonts.add_font_from_file_ttf(str(folder / f"Roboto-{name}.ttf"), 14) for name in ("Regular", "Bold"))
        style, c = imgui.get_style(), imgui.Col_
        style.window_rounding = style.frame_rounding = style.tab_rounding = style.grab_rounding = style.popup_rounding = 0
        style.scrollbar_rounding = 0
        style.window_border_size = style.frame_border_size = 1
        style.window_padding, style.frame_padding = (16, 14), (8, 5)
        style.item_spacing, style.cell_padding = (8, 8), (4, 4)
        style.grab_min_size = 6
        for colour, alpha, names in (
            (WHITE, 1, (c.text,)), (GREY, 1, (c.text_disabled,)),
            (BLACK, 0.94, (c.window_bg,)), (BLACK, 1, (c.popup_bg,)),
            (WHITE, 0.14, (c.border, c.separator, c.table_border_light, c.table_border_strong)),
            (WHITE, 0.05, (c.frame_bg, c.button, c.tab, c.table_row_bg_alt, c.table_header_bg)),
            (WHITE, 0.14, (c.frame_bg_hovered, c.frame_bg_active, c.button_hovered, c.tab_hovered, c.header_hovered)),
            (WHITE, 0.25, (c.button_active, c.header_active, c.header, c.tab_selected, c.checkbox_selected_bg)),
            (CONTACT, 1, ACCENTS),
            (BLACK, 0, (c.table_row_bg, c.scrollbar_bg)),
        ):
            for name in names:
                style.set_color_(name, tint(colour, alpha))

    def _write(self, paint, x: float, y: float, text: str, size: float = 14, colour: int | None = None, bold: bool = False) -> float:
        """Draw text at any place. Returns where it ends."""
        font = self.bold if bold else self.regular
        paint.add_text(font, size, (x, y), ink(WHITE) if colour is None else colour, text)
        imgui.push_font(font, size)
        end = x + imgui.calc_text_size(text).x
        imgui.pop_font()
        return end

    def _draw_gui(self) -> None:
        imgui.push_font(self.regular, 14)
        width, height = self.canvas.get_logical_size()
        guard = self.after.guard is not None
        for name in ACCENTS if guard else ():
            imgui.push_style_color(name, tint(self.accent))
        if self.show["Physics"]:
            self._draw_physics(width, height)
        elif self.pov is None:
            if self.show["Predictions"]:
                self._draw_predictions(self.camera, (0, 0, width, height))
            self._draw_tracks((0, 0, width, height))
            self._draw_flight(width, height)
        else:
            self._draw_dish_display(self.pov, (0, 0, width, height), large=True)
        for i, rect in enumerate(self._thumbnails()):
            self._draw_dish_display(i, rect, large=False)
            self._thumbnail_button(i, rect)
        if guard:
            self._draw_events()
        self._draw_bar(width)
        self._draw_panel(height)
        imgui.pop_style_color(len(ACCENTS) * guard)
        imgui.pop_font()

    def _draw_predictions(self, camera, rect) -> None:
        """The dashed path is the best single guess."""
        paint, blue = imgui.get_background_draw_list(), ink(FORECAST)
        for id, track in self.after.tracks.items():
            if self.follow is not None and id != self.follow:
                continue
            if self.pov is not None and self.follow is None and self.pov not in track.seen_by:
                continue
            old = self.before.tracks.get(id, track)
            path = old.forecast * (1 - self.blend) + track.forecast * self.blend
            here = self._track_position(id)
            if self.show["Uncertainty"]:
                self._draw_paths(paint, camera, rect, here, old.paths, track.paths)
            line, front = project(camera, rect, np.vstack((here, path)))
            if not front.all():
                continue
            x, y = line[-1]
            for p, q in zip(line, line[1:]):
                steps = min(100, max(1, round(np.linalg.norm(q - p) / 9)))
                step = (q - p) / steps
                for j in range(steps):
                    paint.add_line(tuple(p + j * step), tuple(p + (j + 0.6) * step), blue, 2)
            paint.add_circle_filled(tuple(line[1]), 2.5, blue)
            paint.add_quad((x, y - 6), (x + 6, y), (x, y + 6), (x - 6, y), blue, 2)

        x, y = PANEL + MARGIN, BAR + MARGIN + (76 if self.pov is not None else 0)
        scores = self.after.scores
        error = scores["forecast_mae"] if self.follow is None else self.after.forecast_errors.get(self.follow, np.nan)
        label = "MEAN ERROR" if self.follow is None else f"T-{self.follow:03} LAST ERROR"
        value = f"{error:.1f} M" if np.isfinite(error) else "—"
        paint.add_rect_filled((x, y), (x + 296, y + 32), ink(BLACK, 0.89))
        paint.add_rect_filled((x, y), (x + 3, y + 32), blue)
        self._write(paint, x + 12, y + 9, f"FORECAST  +{FORECAST_SECONDS} S", 13, blue, bold=True)
        self._write(paint, x + 126, y + 10, label, 11, ink(GREY))
        self._write(paint, x + 236, y + 9, value, 13, bold=True)

    def _draw_paths(self, paint, camera, rect, here, old: Paths, new: Paths) -> None:
        """Where else the drone may be in two seconds. The likelier a region, the stronger its colour."""
        alone = self.follow is not None
        for old_chance, chance, old_ends, ends, old_cov, cov in zip(
                old.chances, new.chances, old.points, new.points, old.covs[:, -1], new.covs[:, -1]):
            chance = old_chance * (1 - self.blend) + chance * self.blend
            if chance < 0.05:
                continue
            ends = old_ends * (1 - self.blend) + ends * self.blend
            cov = old_cov * (1 - self.blend) + cov * self.blend
            # Project one-metre offsets to get the local scale and orientation of the ellipse.
            points, front = project(camera, rect, np.vstack((here, ends, ends[-1] + np.eye(3))))
            if not front.all():
                continue
            line, (x, y) = points[:-3], points[-4]
            scale = (points[-3:] - points[-4]).T
            values, axes = np.linalg.eigh(scale @ cov @ scale.T)
            radii = 2 * np.sqrt(values.clip(0))
            if radii[1] >= rect[3]:  # the chase camera can be inside the region
                continue
            angle = np.arctan2(axes[1, 0], axes[0, 0])
            paint.add_ellipse_filled((x, y), tuple(radii), ink(FORECAST, 0.03 + 0.12 * chance), angle)
            paint.add_ellipse((x, y), tuple(radii), ink(FORECAST, 0.15 + 0.6 * chance), angle)
            if alone:
                for p, q in zip(line, line[1:]):
                    paint.add_line(tuple(p), tuple(q), ink(FORECAST, 0.25 + 0.5 * chance), 1)
                self._write(paint, x + 8, y - 20, f"{chance:.0%}", 13, ink(FORECAST, 0.5 + 0.5 * chance), bold=True)

    def _draw_tracks(self, rect) -> None:
        """A symbol and a name for each track in the main picture."""
        paint = imgui.get_background_draw_list()
        for id, track in self.after.tracks.items():
            [(x, y)], [front] = project(self.camera, rect, self._track_position(id))
            if not front:
                continue
            hidden, chosen = self._hidden(track), id == self.follow
            identity = self._identity(id)
            if identity:
                self._draw_identity(paint, x, y, id, identity, f"HIDDEN {track.unseen:.0f} S" if hidden else "", chosen)
                continue
            colour = HIDDEN if hidden else CONTACT if chosen else WHITE
            draw_brackets(paint, x, y, 13, ink(colour), 2 if chosen else 1.3)
            self._write(paint, x + 20, y - 15, f"T-{id:03}", 14, ink(colour), bold=True)
            if hidden:
                self._write(paint, x + 20, y + 1, f"HIDDEN {track.unseen:.0f} S", 12, ink(HIDDEN))
            elif self.show["Speeds"]:
                speed = 5 * round(3.6 * np.linalg.norm(track.velocity) / 5)
                self._write(paint, x + 20, y + 1, f"{speed} KM/H", 12, ink(WHITE, 0.7))
        if self.after.guard is not None:
            self._draw_guard(paint, self.camera, rect)

    def _draw_identity(self, paint, x, y, id: int, identity: Identity, hidden: str, chosen: bool) -> None:
        """Guard mode: a track in the colour and shape of its verdict. Friends stay in the background."""
        colour, calm = VERDICTS[identity.verdict], 0.75 if identity.verdict == "friend" and not chosen else 1
        draw_mark(paint, x, y, 13, identity.verdict, ink(colour, calm * (0.5 if hidden else 1)), 2.4 if chosen else 1.3)
        self._write(paint, x + 20, y - 15, f"T-{id:03}", 14, ink(colour, calm), bold=True)
        dish = self._asker(id)
        if dish is not None:  # the answer stays readable for a moment
            self._write(paint, x + 20, y + 1, f"DISH {dish + 1}: {(identity.reply or 'asks').upper()}", 12)
        else:
            self._write(paint, x + 20, y + 1, hidden or describe(identity, short=True), 12, ink(colour, 0.8 * calm))

    def _draw_guard(self, paint, camera, rect, large: bool = True) -> None:
        """Guard mode, over any picture: who really is an intruder, and what was just removed or got through."""
        guard, size = self.after.guard, 1 if large else 0.4
        if self.show["True drones"]:
            for id in guard.intruders & self.drones.keys():
                [(x, y)], [front] = project(camera, rect, self.drones[id].local.position)
                if front:
                    draw_mark(paint, x, y, 7 if large else 3, "threat", ink(THREAT), 0.8)
        if self.prison and large:  # where the drones of the alarms came from
            for c in self.prison.calls:
                [(x, y)], [front] = project(camera, rect, np.r_[c.origin[:2], 1.0])
                if front and c.wing is None:
                    for r in (4, 9):
                        paint.add_circle((x, y), r, ink(THREAT, 0.8), thickness=1.5)
                    self._write(paint, x + 14, y - 8, f"LAUNCH T-{c.track:03}", 11, ink(THREAT, 0.9), bold=True)
        labels = []  # where the events of this picture are written, so that two at one place do not overlap
        for time, name, colour, wrong, text, position in self._events():
            # The snapshot that brings an event is on screen from one step earlier. What went wrong stays for longer.
            age = (self.now - time + DT) / (2 if wrong else 1)
            if not 0 <= age < EFFECT:
                continue
            [(x, y)], [front] = project(camera, rect, position)
            if not front:
                continue
            fade = 1 - age / EFFECT
            paint.add_circle((x, y), size * (12 + 60 * age), ink(colour, max(0, 1 - age)), thickness=2)
            for d in (-1, 1):
                paint.add_line((x - 9 * size, y - 9 * size * d), (x + 9 * size, y + 9 * size * d), ink(colour, fade), 3 * size)
            if large:
                while any(abs(x - tx) < 300 and abs(y - ty) < 26 for tx, ty in labels):
                    y += 26
                labels.append((x, y))
                text, id = text.split(",")[0], int(name[2:]) if name.startswith("T-") else None
                if self._asker(id) is not None:  # what the verdict followed from
                    _, dish, reply = self.answers[id]
                    text += f" - dish {dish + 1}: {reply or 'asks'}"
                event = (x + 24, y - 9, name, colour, wrong, text)
                end = self._draw_event(paint, *event, alpha=0)  # only to find out how wide it is
                paint.add_rect_filled((x + 16, y - 13), (end + 8, y + 13), ink(BLACK, 0.85 * fade))
                self._draw_event(paint, *event, fade)

    def _draw_event(self, paint, x, y, name, colour, wrong, text, alpha: float = 1.0) -> float:
        """One removal or breach in words. What went wrong stands on a filled label. Returns where it ends."""
        x = self._write(paint, x, y, name, 13, ink(colour, alpha), bold=True) + 8
        if wrong:
            end = self._write(paint, x + 5, y + 1, wrong, 11, ink(BLACK, 0), bold=True) + 5
            paint.add_rect_filled((x, y - 1), (end, y + 16), ink(colour, alpha))
            x = self._write(paint, x + 5, y + 1, wrong, 11, ink(BLACK, alpha), bold=True) + 13
        return self._write(paint, x, y, text, 13, ink(WHITE, alpha))

    def _events_top(self) -> float:
        """Below what else stands in the top left corner of the picture."""
        shown = self.show["Predictions"] and not self.show["Physics"]
        return BAR + MARGIN + (76 if self.pov is not None and not self.show["Physics"] else 0) + 40 * shown

    def _draw_events(self) -> None:
        """The last removals and breaches."""
        paint = imgui.get_background_draw_list()
        x, y, (w, h) = PANEL + MARGIN, self._events_top(), EVENT_SIZE
        for time, name, colour, wrong, text, _ in self._events()[:EVENTS]:
            paint.add_rect_filled((x, y), (x + w, y + h - 2), ink(BLACK, 0.89))
            paint.add_rect_filled((x, y), (x + 3, y + h - 2), ink(colour))
            self._write(paint, x + 12, y + 6, f"{int(time) // 60:02}:{time % 60:04.1f}", 12, ink(GREY))
            self._draw_event(paint, x + 66, y + 5, name, colour, wrong, text)
            y += h

    def _inspect_drone(self, width, height, right, bottom) -> np.ndarray | None:
        """Hover to change subjects. Stay with the same one until it goes out of sight."""
        visible = {}
        if self.drones:
            places = np.array([drone.local.position for drone in self.drones.values()])
            points, front = project(self.camera, (0, 0, width, height), places)
            clear = self.buildings.clear(self.camera.world.position, places)
            for id, (x, y), seen in zip(self.drones, points, front & clear):
                if seen and PANEL + MARGIN < x < right - MARGIN and BAR + MARGIN < y < bottom - MARGIN:
                    visible[id] = np.array([x, y])
        if not visible:
            self.inspected = None
            return None
        mouse = imgui.get_mouse_pos()
        cursor = np.array([mouse.x, mouse.y])
        nearest = min(visible, key=lambda id: np.linalg.norm(visible[id] - cursor))
        if np.linalg.norm(visible[nearest] - cursor) < 24 and not imgui.is_mouse_down(0) and not imgui.is_mouse_down(1):
            self.inspected = nearest
        elif self.inspected not in visible:
            centre = np.array([(PANEL + right) / 2, (BAR + bottom) / 2])
            self.inspected = min(visible, key=lambda id: np.linalg.norm(visible[id] - centre))
        return visible[self.inspected]

    def _draw_physics(self, width: float, height: float) -> None:
        """Show one force diagram, either in the orbit view or close behind the drone."""
        paint = imgui.get_background_draw_list()
        spectator = self.chase is None
        right = self._thumbnails()[0][0] if self.show["Dish cameras"] else width
        w, h = min(514, right - PANEL - 2 * MARGIN), 62
        x, y = (PANEL + right - w) / 2, height - MARGIN - h
        if w < 205:
            return
        paint.add_rect_filled((x, y), (x + w, y + h), ink(BLACK, 0.92))
        paint.add_rect((x, y), (x + w, y + h), ink(WHITE, 0.16))
        if spectator:
            centre = self._inspect_drone(width, height, right, y)
            if centre is None:
                self._write(paint, x + 12, y + 12, f"CITY WIND   {self.wind.speed:.1f} m/s", 14, ink(WIND), True)
                self._write(paint, x + 12, y + 32, "No drone in view", 14, ink(GREY))
                return
            id = self.inspected
        else:
            centre = np.array([width, height]) / 2
            id = self.chase
        loads = self._drone_forces(id)
        self._draw_vectors(paint, id, centre, loads, height, right, y)
        self._draw_loads(paint, id, loads, x, y, w, h)

    def _draw_vectors(self, paint, id, centre, loads, height, right, bottom) -> None:
        # Remove the component along the drone's sight line. This keeps the vectors
        # aligned with the perspective view even when the drone is far off centre.
        ray = self.drones[id].local.position - self.camera.world.position
        forward = self.camera.world.forward
        vectors = np.array([loads.thrust, loads.drag, WEIGHT, loads.wind])
        plane = vectors - np.outer(vectors @ forward, ray) / (ray @ forward)
        xy = plane @ self.camera.world.matrix[:3, :2] * [1, -1]
        paint.push_clip_rect((PANEL, BAR), (right, bottom), True)
        if self.chase is None:
            scale = min(height / 690, 125 / max(1, np.max(np.abs(xy[:3]))))
            paint.add_circle(tuple(centre), 13, ink(WHITE, 0.65), thickness=1.3)
            draw_force(paint, centre, xy[3] * 11, WIND)  # m/s, separate from the newton scale
        else:
            room = np.minimum(centre - [PANEL, BAR], [right, bottom] - centre) - MARGIN
            scale = min(height / 330, np.min(room / np.maximum(1, np.abs(xy[:3]).max(axis=0))))
        if scale > 0:
            for vector, colour in zip(xy[:3], FORCE_COLOURS):
                draw_force(paint, centre, scale * vector, colour)
        paint.pop_clip_rect()

    def _draw_loads(self, paint, id, loads, x, y, w, h) -> None:
        spectator = self.chase is None
        racing = id in self.after.racing
        forces = (loads.thrust, loads.drag, WEIGHT)
        fields = [(label, f"{np.linalg.norm(force):.1f} N", colour)
                  for label, force, colour in zip(("THRUST", "DRAG", "WEIGHT"), forces, FORCE_COLOURS)]
        if w >= (390 if spectator else 354):
            label = "HOVER TO PICK" if spectator else "PHYSICS  [F]"
            fields.insert(0, (label, f"{'Racer' if racing else 'Camera'} {id}", WHITE))
        if spectator and w >= 290:
            fields.append(("LOCAL WIND", f"{np.linalg.norm(loads.wind):.1f} m/s", WIND))
            if w >= 464:
                fields.append(("CITY WIND", f"{self.wind.speed:.1f} m/s", WIND))
        elif w >= 464:
            tilt = np.degrees(np.arctan2(np.linalg.norm(loads.thrust[:2]), loads.thrust[2]))
            fields.extend([("TILT", f"{tilt:.0f}°", WHITE), ("WIND", f"{np.linalg.norm(loads.wind):.1f} m/s", WHITE)])
        inset = 12
        if not spectator and w >= 265:
            limit = MAX_ROTOR_THRUST * (RACING_THRUST if racing else 1)
            self._draw_rotors(paint, x + 33, y + h / 2, loads.rotors / limit)
            inset = 65
        for i, (label, value, colour) in enumerate(fields):
            left = x + inset + i * (w - inset) / len(fields)
            self._write(paint, left, y + 13, label, 11, ink(colour), bold=True)
            self._write(paint, left, y + 30, value, 16, bold=True)

    def _draw_rotors(self, paint, x: float, y: float, loads: np.ndarray) -> None:
        """A nose-up plan view. A full ring means the rotor is at its thrust limit."""
        for load, (dx, dy) in zip(loads, ((-1, -1), (-1, 1), (1, 1), (1, -1))):
            hub = (x + 11 * dx, y + 11 * dy)
            paint.add_circle(hub, 7, ink(WHITE, 0.2), thickness=2.5)
            paint.path_arc_to(hub, 7, -np.pi / 2, (2 * load - 0.5) * np.pi)
            paint.path_stroke(ink(THRUST_COLOUR), 2.5)
        paint.add_triangle_filled((x, y - 6), (x - 4, y + 4), (x + 4, y + 4), ink(WHITE))

    def _draw_flight(self, width: float, height: float) -> None:
        """How the drone flies that the camera stays with. In guard mode also what the system believes about it."""
        guard, identity = self.after.guard, None
        if self.chase in self.after.drones:
            flown = self.after.drones[self.chase][0]
            velocity, position = (flown[-1] - flown[0]) / (DT * (len(flown) - 1) / len(flown)), flown[-1]
            racing = self.chase in self.after.racing
            name = f"{'RACING' if racing else 'CAMERA'} DRONE {self.chase}"
            colour = DRONE_COLOURS[self.drones[self.chase].red and (guard is None or self.show["True drones"])]
        elif self.follow in self.after.tracks:
            track, identity = self.after.tracks[self.follow], self._identity(self.follow)
            velocity, position, name = track.velocity, track.position, f"TRACK T-{self.follow:03}"
            colour = VERDICTS[identity.verdict] if identity else CONTACT
        else:
            return
        paint = imgui.get_background_draw_list()
        w, h = 650 if identity else 470, 58
        x, y = PANEL + (width - PANEL) / 2 - w / 2, height - MARGIN - h
        if self.show["Dish cameras"]:
            x -= self._thumbnails()[0][2] / 2
        paint.add_rect_filled((x, y), (x + w, y + h), ink(BLACK, 0.85))
        paint.add_rect((x, y), (x + w, y + h), ink(WHITE, 0.14))
        paint.add_rect_filled((x, y), (x + 3, y + h), ink(colour))
        heading = np.degrees(np.arctan2(velocity[0], velocity[1])) % 360
        label = "FOLLOWING     [F] PHYSICS" if self.chase is not None and self.show["True drones"] else "FOLLOWING"
        figures = [(label, name, 170), ("SPEED KM/H", f"{3.6 * np.linalg.norm(velocity):.0f}", 95),
                   ("ALTITUDE M", f"{position[2]:.0f}", 95), ("HEADING", f"{heading:03.0f}", 80)]
        if identity:
            if self.prison:
                asked = "-" if identity.wing is None else WINGS[identity.wing].upper()
            else:
                asked = f"{identity.asked} x" + (f" {identity.reply.upper()}" if identity.reply else "")
            figures[2:] = [
                ("VERDICT", word(identity).upper(), 110, colour),
                ("DELIVERY" if self.prison else "HOSTILE", f"{identity.hostile:.0%}" if np.isfinite(identity.hostile) else "-", 80),
                ("ARRIVES", f"{identity.arrival:.0f} S" if np.isfinite(identity.arrival) else "-", 80),
                ("WING" if self.prison else "ASKED", asked, 0)]
        elif guard is not None and self.show["True drones"]:  # the truth, like the drone itself
            figures[3] = ("IN TRUTH", ("SMUGGLER" if self.prison else "INTRUDER") if self.chase in guard.intruders else "FRIENDLY", 0)
        self._draw_figures(paint, x + 18, y + 10, figures)

    def _draw_figures(self, paint, x: float, y: float, figures) -> None:
        """A row of (heading, value, width) or (heading, value, width, colour)."""
        for heading, value, width, *colour in figures:
            self._write(paint, x, y, heading, 11, ink(GREY))
            self._write(paint, x, y + 14, value, 18, ink(*colour) if colour else None, bold=True)
            x += width

    def _draw_bar(self, width: float) -> None:
        paint, s, scores = imgui.get_foreground_draw_list(), self.after, self.after.scores
        paint.add_rect_filled((0, 0), (width, BAR), ink(BLACK))
        paint.add_line((0, BAR), (width, BAR), ink(WHITE, 0.14))
        if s.guard is None:
            colour = ink(HIDDEN if self.paused else CONTACT)
        else:
            colour = ink(GREY if self.paused else WHITE)
        draw_brackets(paint, 26, 26, 10, colour, 2)
        paint.add_circle_filled((26, 26), 3, colour)
        self._write(paint, 48, 15, "GHOSTLINE", 20, bold=True)
        figures = [
            ("TIME", f"{int(s.time) // 60:02}:{s.time % 60:04.1f}", 95),
            ("TRACKS / DRONES", f"{len(s.tracks)} / {len(s.drones)}", 125),
            ("HIDDEN NOW", str(s.hidden), 95), ("KEPT / LOST", f"{s.held} / {s.lost}", 100),
            ("ERROR M", f"{scores['rmse']:.1f}" if np.isfinite(scores["rmse"]) else "-", 80),
            ("ID SWITCHES", str(scores["id_switches"]), 110), ("CHALLENGE", self.running[1].title.upper(), 0)]
        if s.guard is not None:  # how the guard does matters more here than how the tracker does
            figures[2:-1] = self._guard_scores(width >= 1600)
        self._draw_figures(paint, PANEL + 16, 9, figures)

    def _guard_scores(self, wide: bool) -> list[tuple]:
        """The score line of guard mode. A score that is missing or not a number shows as a dash."""
        scores = self.after.guard.scores

        def score(name: str, form: str = "{:.0f}") -> str:
            value = scores.get(name, np.nan)
            return form.format(value) if np.isfinite(value) else "-"

        def alert(colour: str, *names: str) -> tuple:
            return (colour,) if any(np.nan_to_num(scores.get(name, 0)) > 0 for name in names) else ()

        if self.prison:
            return [
                ("DELIVERIES", score("deliveries"), 100), ("WING NAMED IN TIME", score("in_time"), 150),
                ("LATE / WRONG / MISSED", " / ".join(score(name) for name in ("late", "wrong_wing", "missed")), 165,
                 *alert(THREAT, "late", "wrong_wing", "missed")),
                ("FALSE ALARMS", score("false_alarms"), 110)] + [("MEAN NOTICE", score("lead", "{:.0f} S"), 110)] * wide
        figures = [
            ("STOPPED", score("stopped"), 85), ("GOT THROUGH", score("breaches"), 110, *alert(THREAT, "breaches")),
            ("FRIENDS / EMPTY REMOVED", f"{score('friends_removed')} / {score('empty_removals')}", 175,
             *alert(FRIEND, "friends_removed")),
            ("MEAN WARNING", score("warning", "{:.0f} S"), 125)]
        return figures + [("MEAN DECISION", score("decision", "{:.1f} S"), 125)] * wide

    def _thumbnail_button(self, i: int, rect) -> None:
        x, y, w, h = rect
        flags = imgui.WindowFlags_
        imgui.set_next_window_pos((x, y))
        imgui.set_next_window_size((w, h))
        imgui.push_style_var(imgui.StyleVar_.window_padding, (0, 0))
        imgui.begin(f"dish{i}", None, flags.no_decoration | flags.no_background | flags.no_move | flags.no_nav)
        if imgui.invisible_button("open", (w, h)):
            self._look_through(i)
        active = imgui.is_item_hovered() or i == self.pov
        imgui.get_window_draw_list().add_rect(
            (x + 1, y + 1), (x + w - 1, y + h - 1), ink(self.accent) if active else ink(WHITE, 0.2), thickness=1)
        imgui.end()
        imgui.pop_style_var()

    def _draw_dish_beam(self, paint, frame: _DishFrame, camera, rect, large: bool) -> None:
        """The scan area and its centre follow the dish even while the camera catches up."""
        centre = camera.world.position + 100 * direction(*frame.aim)
        points, front = project(camera, rect, np.vstack((frame.rim, centre)))
        if not front.all():
            return
        outline = [tuple(p) for p in points[:-1]]
        paint.add_concave_poly_filled(outline, ink(WHITE, 0.012))
        paint.add_polyline(outline, ink(WHITE, 0.45), 1, imgui.ImDrawFlags_.closed)
        if large:
            x, y = points[-1]
            for d in (-1, 1):
                paint.add_line((x + 5 * d, y), (x + 14 * d, y), ink(WHITE, 0.8), 1.5)
                paint.add_line((x, y + 5 * d), (x, y + 14 * d), ink(WHITE, 0.8), 1.5)

    def _draw_dish_lines(self, paint, frame: _DishFrame, camera, rect, large: bool) -> None:
        """A ray from the camera itself projects to a point. Draw its near end at the bottom of the view."""
        x, y, w, h = rect
        base = (x + w / 2, y + h)
        for tip, colour, alpha in frame.lines.values():
            [point], [front] = project(camera, rect, tip)
            if not front or not (x <= point[0] <= x + w and y <= point[1] <= y + h):
                continue
            # Widen the glow towards the viewer, keeping the track itself visible.
            for width, opacity in ((17, 0.04), (10, 0.06), (5, 0.12)):
                spread = width if large else width / 4
                paint.add_triangle_filled((base[0] - spread, base[1]), tuple(point),
                                          (base[0] + spread, base[1]), ink(colour, opacity * alpha))
            paint.add_line(base, tuple(point), ink(colour, alpha), 2 if large else 1)
            if large:
                paint.add_circle(tuple(point), 5, ink(BLACK, alpha), thickness=4)
                paint.add_circle(tuple(point), 5, ink(colour, alpha), thickness=2)
        identity = self._identity(frame.asked)
        if identity and frame.asked_at is not None:  # guard mode: the question that this dish sends, as dashes
            [point], [front] = project(camera, rect, frame.asked_at)
            if front:
                colour = ink(VERDICTS[identity.verdict])
                draw_dashes(paint, base, point, colour, 3 if large else 1.5, 60 * self.now, 22 if large else 9)

    def _draw_contacts(self, paint, rect, contacts) -> None:
        """Keep labels clear of the contacts, including when several drones fly together."""
        _, _, width, height = rect
        right = self._thumbnails()[0][0] if self.show["Dish cameras"] else width
        w, h = 125 if self.after.guard is None else 160, 39
        occupied = [(x - r, y - r, x + r, y + r) for _, x, y, r, _, _, _ in contacts]
        occupied.append((PANEL, BAR, PANEL + 310, BAR + (122 if self.show["Predictions"] else 80)))
        if self.after.guard is not None:
            events = min(EVENTS, len(self._events()))
            occupied.append((PANEL, BAR, PANEL + MARGIN + EVENT_SIZE[0], self._events_top() + events * EVENT_SIZE[1]))

        def slots(x, y, r):
            yield np.clip(x - w / 2, PANEL + 5, right - w - 5), y - r - h - 7
            for offset in range(0, int(height), h + 5):
                for side in (x + r + 10, x - r - w - 10):
                    yield side, y - h / 2 - offset
                    if offset:
                        yield side, y - h / 2 + offset

        for id, x, y, r, distance, colour, state in contacts:
            if not (PANEL < x < right and BAR < y < height):
                continue
            for tx, ty in slots(x, y, r):
                if tx < PANEL or tx + w > right or ty < BAR or ty + h > height:
                    continue
                if all(tx + w + 3 < x0 or tx > x1 + 3 or ty + h + 3 < y0 or ty > y1 + 3
                       for x0, y0, x1, y1 in occupied):
                    break
            else:
                continue
            occupied.append((tx, ty, tx + w, ty + h))
            if x < tx or x > tx + w:
                paint.add_line((x, y), (tx if tx > x else tx + w, ty + h / 2), ink(colour, 0.5), 1)
            paint.add_rect_filled((tx, ty), (tx + w, ty + h), ink(BLACK, 0.9))
            paint.add_rect_filled((tx, ty), (tx + 2, ty + h), ink(colour))
            self._write(paint, tx + 8, ty + 4, f"T-{id:03}", 14, ink(colour), bold=True)
            self._write(paint, tx + 55, ty + 6, state, 11, ink(colour))
            self._write(paint, tx + 8, ty + 21, f"{distance:.0f} M", 12)
            if self.show["Speeds"]:
                speed = 3.6 * np.linalg.norm(self.after.tracks[id].velocity)
                self._write(paint, tx + 55, ty + 21, f"{speed:.0f} KM/H", 12)

    def _draw_dish_display(self, i: int, rect, large: bool) -> None:
        """The overlay on a dish camera: its beam, and what it knows about every track."""
        x, y, w, h = rect
        camera, dish = self.pov_camera if large else self.dish_cameras[i], self.dishes[i]
        frame = self.dish_frames[i] if large else self.picture_frames[i]
        paint = imgui.get_background_draw_list()
        if not large:
            paint.add_image(self.picture_refs[i], (x, y), (x + w, y + h))
        paint.push_clip_rect((x, y), (x + w, y + h))

        if self.show["Beams"]:
            self._draw_dish_beam(paint, frame, camera, rect, large)
        if large and self.show["Predictions"]:
            self._draw_predictions(camera, rect)
        if self.show["Sight lines"]:
            self._draw_dish_lines(paint, frame, camera, rect, large)

        guard = self.after.guard
        seen, labels = [], []  # for guard mode, `seen` also has the colour of each
        pixels = h / (2 * np.tan(np.radians(camera.fov) / 2))  # size of 1 radian, roughly
        for id, (track, position) in frame.tracks.items():
            if guard is not None and id not in self.after.tracks:
                continue  # removed since this picture was taken
            [(px, py)], [front] = project(camera, rect, position)
            contact = i in track.seen_by
            identity = self._identity(id)
            if contact:
                colour = frame.contact_colour(id)
                state = "BLOCKED" if colour == HIDDEN else "IN CONTACT"
            elif i in track.blocked_for:
                colour, note = HIDDEN, "BEHIND BUILDING"
            else:
                colour, note = GREY, "NOT IN CONTACT"
            shade = ink(colour)
            if identity:  # the colour is the verdict, and how bright it is says whether this dish sees the track
                colour, state = VERDICTS[identity.verdict], describe(identity)
                shade = ink(colour, 1 if contact or id == frame.asked else 0.55)
                if self._asker(id) == i:
                    note = f"ASKED: {(identity.reply or '...').upper()}"
            if contact:
                seen.append((str(id), colour))
            if not front:
                continue
            distance = np.linalg.norm(position - dish.position)
            scale = pixels / distance
            r = max(14 * scale, 6)
            if identity:
                draw_mark(paint, px, py, r, identity.verdict, shade, 1.5 if large else 1)
                if i in track.blocked_for:
                    paint.add_circle((px, py), max(3 * track.sigma * scale, r + 4), ink(GREY, 0.7), thickness=1)
            elif i in track.blocked_for:
                paint.add_circle((px, py), max(3 * track.sigma * scale, r), ink(colour, 0.9), thickness=1)
            else:
                draw_brackets(paint, px, py, r, ink(colour), 1.5 if large else 1)
            if not large:
                self._write(paint, px + r + 5, py - r - 4, str(id), 11, shade, bold=True)
            elif contact:
                labels.append((id, px, py, r, distance, colour, state))
            else:
                self._write(paint, px + r + 5, py - r - 4, f"T-{id:03}", 14, shade, bold=True)
                self._write(paint, px + r + 5, py - r + 12, note, 11, ink(WHITE, 0.7) if identity else ink(colour))
        if guard is not None:
            self._draw_guard(paint, camera, rect, large)
        asks = f"ASKS {frame.asked}" if frame.asked is not None else ""

        azimuth, elevation = frame.aim
        aim = f"AZ {np.degrees(azimuth) % 360:03.0f}  EL {np.degrees(elevation):02.0f}"
        if large:
            self._draw_contacts(paint, rect, labels)
            left = PANEL + MARGIN
            self._write(paint, left, BAR + 12, f"DISH {i + 1}", 26, bold=True)
            self._write(paint, left, BAR + 42, aim, 14, ink(GREY))
            contacts = f"{len(seen)} CONTACT" + ("" if len(seen) == 1 else "S")
            end = self._write(paint, left, BAR + 60, contacts, 14, ink(self.accent if seen else GREY))
            self._write(paint, end + 14, BAR + 60, asks, 14, bold=True)
        else:
            paint.add_rect_filled((x, y), (x + w, y + 20), ink(BLACK, 0.8))
            end = self._write(paint, x + 8, y + 4, f"DISH {i + 1}", 12, bold=True)
            if guard is None:
                self._write(paint, end + 10, y + 4, "  ".join(id for id, _ in seen), 12, ink(CONTACT))
            else:
                end = self._write(paint, end + 10, y + 4, asks, 12, bold=True) + 6 * bool(asks)
                for id, colour in seen:
                    if end < x + w - 110:  # the aim stands at the right
                        end = self._write(paint, end, y + 4, id, 12, ink(colour)) + 6
            self._write(paint, x + w - 84, y + 4, aim, 12, ink(GREY))
        paint.pop_clip_rect()

    def _draw_panel(self, height: float) -> None:
        imgui.set_next_window_pos((0, BAR))
        imgui.set_next_window_size((PANEL, height - BAR))
        flags = imgui.WindowFlags_
        imgui.begin("panel", None, flags.no_decoration | flags.no_move | flags.no_nav | flags.no_bring_to_front_on_focus)
        width = (PANEL - 32 - 8) / 2
        if imgui.button("RESUME" if self.paused else "PAUSE", (width, 28)):
            self._toggle_pause()
        imgui.same_line()
        if imgui.button("RESTART", (width, 28)):
            self._restart()
        if imgui.button("OVERVIEW", (width, 28)):
            self._look(None)
        imgui.same_line()
        if imgui.button("CHASE A DRONE" if self.chase is None else "CHASE THE NEXT", (width, 28)):
            self._chase_next()
        imgui.spacing()
        if imgui.begin_tab_bar("tabs"):
            for name, draw in (("DRONES", self._draw_drones), ("SETTINGS", self._draw_settings), ("DISPLAY", self._draw_display)):
                if imgui.begin_tab_item(name)[0]:
                    imgui.spacing()
                    draw()
                    imgui.end_tab_item()
            imgui.end_tab_bar()
        imgui.end()

    def _draw_drones(self) -> None:
        s = self.after
        for racing, name in ((False, "Camera drones"), (True, "Racing drones"))[: 1 if self.prison else 2]:
            colour = DRONE_COLOURS[racing] if s.guard is None else WHITE  # there red is for intruders
            imgui.text_colored(tint(colour), f"{sum((id in s.racing) == racing for id in s.drones)}")
            imgui.same_line(40)
            imgui.text(name)
            imgui.same_line(PANEL - 16 - 56)
            if imgui.small_button(f"  ADD  ##{name}"):
                self._add_drone(racing)
        imgui.separator()
        if s.guard is not None:
            return self._draw_identities()
        imgui.text_disabled("What the tracker knows. Click to follow.")
        if imgui.begin_table("tracks", 4, imgui.TableFlags_.scroll_y | imgui.TableFlags_.row_bg):
            for heading, share in (("TRACK", 0.9), ("SEEN BY", 1.2), ("KM/H", 0.8), ("+- M", 0.7)):
                imgui.table_setup_column(heading, imgui.TableColumnFlags_.width_stretch, share)
            imgui.table_setup_scroll_freeze(0, 1)
            imgui.table_headers_row()
            for id, t in s.tracks.items():
                hidden = self._hidden(t)
                contact = self.pov is not None and self.pov in t.seen_by
                if hidden or contact:
                    colour = self.dish_frames[self.pov].contact_colour(id) if contact else HIDDEN
                    imgui.push_style_color(imgui.Col_.text, tint(colour))
                imgui.table_next_row()
                imgui.table_next_column()
                clicked, _ = imgui.selectable(f"T-{id:03}", id == self.follow, imgui.SelectableFlags_.span_all_columns)
                if clicked:
                    self._look(id)
                watching = " ".join(str(i + 1) for i in sorted(t.seen_by))
                for text in (
                    f"hidden {t.unseen:.0f} s" if hidden else watching or "-",
                    f"{3.6 * np.linalg.norm(t.velocity):.0f}", f"{3 * t.sigma:.0f}",
                ):
                    imgui.table_next_column()
                    imgui.text(text)
                if hidden or contact:
                    imgui.pop_style_color()
            imgui.end_table()

    def _draw_identities(self) -> None:
        """The track table of guard mode: what the system believes, the most dangerous first."""
        s, guard = self.after, self.after.guard
        asking = {id: dish for dish, id in guard.asking.items()}

        def safety(id: int) -> tuple:
            identity = self._identity(id)
            hostile, danger = np.nan_to_num((identity.hostile, identity.danger))
            return ("threat", "unknown", "friend").index(identity.verdict), -round(hostile * danger, 2), -round(hostile, 2), id

        imgui.text_disabled("What the system believes. Click to follow.")
        if imgui.begin_table("identities", 5, imgui.TableFlags_.scroll_y | imgui.TableFlags_.row_bg):
            for heading, share in (
                    ("TRACK", 0.85), ("VERDICT", 1.1), ("CHANCE" if self.prison else "HOSTILE", 1), ("ARRIVES", 0.95),
                    ("WING" if self.prison else "ASKED", 1.1)):
                imgui.table_setup_column(heading, imgui.TableColumnFlags_.width_stretch, share)
            imgui.table_setup_scroll_freeze(0, 1)
            imgui.table_headers_row()
            for id in sorted(s.tracks, key=safety):
                identity = self._identity(id)
                imgui.push_style_color(imgui.Col_.text, tint(VERDICTS[identity.verdict]))
                imgui.table_next_row()
                imgui.table_next_column()
                clicked, _ = imgui.selectable(f"T-{id:03}", id == self.follow, imgui.SelectableFlags_.span_all_columns)
                if clicked:
                    self._look(id)
                for text in (
                    word(identity).upper() if identity.verdict == "threat" else word(identity),
                    f"{identity.hostile:.0%}" if np.isfinite(identity.hostile) else "-",
                    f"{identity.arrival:.0f} s" if np.isfinite(identity.arrival) else "-",
                ):
                    imgui.table_next_column()
                    imgui.text(text)
                imgui.pop_style_color()
                imgui.table_next_column()
                if self.prison:
                    known = identity.wing is not None
                    best = identity.wing if known else int(np.argmax(identity.wings))
                    likely = known or identity.wings[best] > 0.3
                    imgui.text_colored(tint(WHITE, 1 if known else 0.6), WINGS[best].split()[0] + "?" * (not known) if likely else "-")
                elif id in asking:
                    imgui.text(f"dish {asking[id] + 1}")
                else:
                    imgui.text_colored(tint(WHITE, 0.7), identity.reply or "-")
            imgui.end_table()

    def _draw_settings(self) -> None:
        """Changes `setup`. It is used when the simulation starts again."""
        s = self.setup
        imgui.push_item_width(160)
        titles = {c.title: c for c in CHALLENGES.values()}
        changed, i = imgui.combo("Challenge", list(titles).index(s.title), list(titles))
        if changed:
            new = list(titles.values())[i]
            special = any(c.intruders or c.deliveries for c in (s, new))
            s = new if special else replace(new, placed=s.placed)
        shares = list(TYPES.values())
        fixed = ("arrivals", "buildings") if s.deliveries else ()  # a prison is what it is
        imgui.begin_disabled(s.deliveries > 0)
        changed, i = imgui.combo("Drones", shares.index(s.racing), list(TYPES))
        if changed:
            s = replace(s, racing=shares[i])
        imgui.end_disabled()
        for name, label, lowest, highest, form in (
            ("drones", "At the start", 1, 20, "%d"), ("arrivals", "Arrive later", 0, 10, "%d"),
            ("buildings", "Buildings", min(s.intruders, 1), 16, "%d"), ("dishes", "Dishes", 1, 4, "%d"), ("wind", "Wind", 0.0, 12.0, "%.0f m/s"),
        ):
            slider = imgui.slider_int if isinstance(lowest, int) else imgui.slider_float
            imgui.begin_disabled(name in fixed)
            changed, value = slider(label, getattr(s, name), lowest, highest, form, imgui.SliderFlags_.always_clamp)
            imgui.end_disabled()
            if changed:
                s = replace(s, **{name: value})
        imgui.begin_disabled(s.intruders + s.deliveries > 0)  # there the places are fixed
        changed, placed = imgui.checkbox("Best dish positions", s.placed)
        imgui.end_disabled()
        if changed:
            s = replace(s, placed=placed)
        changed, seed = imgui.input_int("City number", self.seed)
        if changed:
            self.seed = max(seed, 0)
        imgui.pop_item_width()
        self.setup: Challenge = s
        if (self.seed, s) != self.running:
            accent = self.accent
            for name, colour in ((imgui.Col_.button, accent), (imgui.Col_.button_hovered, WHITE), (imgui.Col_.text, BLACK)):
                imgui.push_style_color(name, tint(colour))
            if imgui.button("START WITH THESE SETTINGS", (-1, 32)):
                self._restart()
            imgui.pop_style_color(3)
        else:
            imgui.text_disabled("These settings are running.")

    def _draw_display(self) -> None:
        for i, name in enumerate(self.show):
            if i % 2:
                imgui.same_line(150)
            if name == "Physics":
                imgui.begin_disabled(not self.show["True drones"])
                if imgui.checkbox("Physics  [F]", self.show[name])[0]:
                    self._toggle_physics()
                imgui.end_disabled()
            else:
                _, self.show[name] = imgui.checkbox("Predictions  [P]" if name == "Predictions" else name, self.show[name])
                if name == "True drones" and not self.show[name]:
                    self.show["Physics"] = False
        if self.show["Physics"]:
            if self.chase is None:
                imgui.text_colored(tint(WIND), "Blue streaks show city wind at 8x.")
                imgui.text_disabled("Hover a drone. C moves in close.")
            else:
                imgui.text_disabled("Rings show rotor load. C cycles drones.")
        elif not self.show["True drones"]:
            imgui.text_disabled("Enable True drones to see physics.")
        if self.show["Predictions"] and not self.show["Physics"]:
            imgui.text_colored(tint(FORECAST), f"Dot  +1 s     Diamond  +{FORECAST_SECONDS} s")
            imgui.text_disabled("Follow a track to isolate its forecast.")
        imgui.set_next_item_width(160)
        _, self.speed = imgui.slider_float("Time", self.speed, 0.25, 5.0, "%.2fx")

    def frame(self) -> None:
        now = time.perf_counter()
        elapsed, self.last_frame = min(now - self.last_frame, 0.1), now
        self._advance(elapsed)
        self._update_scene()
        self._update_cameras(elapsed)
        self._render()
        self.gui.render()

    def close(self) -> None:
        self.session.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Ghostline 3D tracking simulation")
    parser.add_argument("challenge", nargs="?", default="city", choices=CHALLENGES, help="what makes the tracking hard")
    parser.add_argument("--seed", type=int, default=0, help="city and drones to use (default 0)")
    parser.add_argument("--placed", action="store_true", help="put the dishes where they see the most, not at the corners")
    args = parser.parse_args()
    from rendercanvas.glfw import RenderCanvas, loop  # needs a display, so not at import time

    canvas = RenderCanvas(size=(1440, 880), title="Ghostline", update_mode="continuous", max_fps=60)
    viewer = Viewer(canvas, args.seed, replace(CHALLENGES[args.challenge], placed=args.placed))
    try:
        loop.run()
    finally:
        viewer.close()


if __name__ == "__main__":
    main()
