"""The things the viewer draws: landscape, buildings, drones, dishes and tracks."""

from collections import deque

import numpy as np
import pygfx as gfx
import pylinalg as la

from .city import SIZE

# The world is grey, so colour always means something.
BLACK, WHITE, GREY = "#0b0d0e", "#e9ecea", "#8b9397"
CONTACT = "#dff140"  # a dish sees it right now, and what is chosen in the window
HIDDEN = "#ff9f2e"  # behind buildings
WIND = "#77d6ff"
DRONE_COLOURS = {False: "#ffffff", True: "#ff2413"}  # camera drones and racing drones. In guard mode: friends and intruders
FRIEND = "#4f93ff"
# Guard mode: what the system believes about a track. There yellow and red mean nothing else.
VERDICTS = {"unknown": CONTACT, "friend": FRIEND, "threat": DRONE_COLOURS[True]}
TRACK_COLOURS = {False: WHITE, True: HIDDEN, **VERDICTS}  # in sight, hidden, or by verdict
TRAIL_STEPS = 100
PATH_POSES = 40  # 2 seconds


def see_through(opacity: float, **kwargs) -> dict:
    return {"opacity": opacity, "alpha_mode": "blend", "depth_write": False, **kwargs}


def terrain_height(x, y):
    """Flat inside the arena, hills outside."""
    outside = np.hypot(np.maximum(np.abs(x - SIZE / 2) - SIZE * 0.55, 0), np.maximum(np.abs(y - SIZE / 2) - SIZE * 0.55, 0))
    hills = 1.2 + np.sin(x / 310 + 1) * np.cos(y / 270) + 0.5 * np.sin(x / 130 + y / 170) + 0.2 * np.sin(x / 47 - y / 61)
    return 110 * hills * np.clip(outside / 900, 0, 1) ** 1.3


def make_land() -> gfx.Mesh:
    ground = gfx.plane_geometry(8 * SIZE, 8 * SIZE, 200, 200)
    points = ground.positions.data
    points[:, :2] += SIZE / 2
    points[:, 2] = terrain_height(points[:, 0], points[:, 1])
    land = gfx.Mesh(ground, gfx.MeshStandardMaterial(color="#1d2123", roughness=1))
    land.receive_shadow = True
    corners = points[ground.indices.data]
    for step, opacity in ((20, 0.09), (100, 0.32)):
        land.add(gfx.Line(
            gfx.Geometry(positions=contour_lines(corners, np.arange(step, points[:, 2].max(), step))),
            gfx.LineSegmentMaterial(1, color=WHITE, **see_through(opacity))))
    return land


def contour_lines(triangles: np.ndarray, levels) -> np.ndarray:
    """Pairs of points: where the triangles (n, 3 corners, xyz) pass through each height."""
    pairs = []
    for level in levels:
        above = triangles[:, :, 2] > level
        crossed = triangles[above.any(axis=1) & ~above.all(axis=1)]
        a, b = crossed, np.roll(crossed, -1, axis=1)  # the ends of the three sides, two of which pass through
        rise = b[:, :, 2] - a[:, :, 2]
        cut = (a[:, :, 2] > level) != (b[:, :, 2] > level)
        at = (level - a[cut][:, 2]) / rise[cut]
        pairs.append(a[cut] + (b[cut] - a[cut]) * at[:, None] + (0, 0, 1))
    return np.concatenate(pairs).astype(np.float32)


def make_streets(lanes=tuple(range(100, int(SIZE), 200)), wood: int = 0) -> gfx.Group:
    """Roads between the blocks, with marks and trees. Close to the ground they show how fast a drone flies.

    wood: how many more trees stand together in the north-east.
    """
    flat, dash, crown = gfx.plane_geometry(1, 1), "#aab1b4", "#30363a"
    lanes, reach = np.asarray(lanes), SIZE + 160
    roads, marks = [], []
    for turned in (False, True):
        def place(along, across, length, width, z):
            matrix = np.diag([*((width, length) if turned else (length, width)), 1.0, 1.0])
            matrix[:3, 3] = (across, along, z) if turned else (along, across, z)
            return matrix

        roads += [place(SIZE / 2, lane, reach, 24, 0.4 + 0.1 * turned) for lane in lanes]
        marks += [place(x, lane, 9, 1.2, 0.8) for lane in lanes for x in np.arange(-70, SIZE + 80, 25)
                  if np.abs(x - lanes).min() > 14]
    rng = np.random.default_rng(5)
    trees = []
    for lane in lanes:
        for x in np.arange(-60, SIZE + 70, 20):
            if np.abs(x - lanes).min() > 20:
                for side in (-19, 19):
                    size = rng.uniform(0.7, 1.3)
                    for spot in ((x, lane + side), (lane + side, x)):
                        matrix = np.diag([size, size, size, 1.0])
                        matrix[:3, 3] = (*(spot + rng.uniform(-3, 3, 2)), 6 * size)
                        trees.append(matrix)
    for spot in rng.uniform(730, SIZE - 20, (wood, 2)):
        if np.abs(spot[:, None] - lanes).min() > 17:
            matrix = np.diag([1.0, 1, rng.uniform(0.8, 1.4), 1])
            matrix[:3, 3] = (*spot, 6 * matrix[2, 2])
            trees.append(matrix)
    group = gfx.Group()
    for geometry, colour, places in (
        (flat, "#0f1213", roads), (flat, dash, marks), (gfx.cone_geometry(4.5, 12, radial_segments=7), crown, trees)):
        mesh = gfx.InstancedMesh(geometry, gfx.MeshStandardMaterial(color=colour, roughness=1), len(places))
        for i, matrix in enumerate(places):
            mesh.set_matrix_at(i, matrix)
        mesh.receive_shadow = True
        group.add(mesh)
    return group


class Building(gfx.Mesh):
    TILE = 32.0  # metres covered by one repeat of the facade texture

    def __init__(self, lo, hi, lit: bool = False):
        """lit: rows of small windows with light in some of them, for the wings of a prison at night."""
        size = hi - lo
        geometry = gfx.box_geometry(*size)
        points, normals = geometry.positions.data, geometry.normals.data
        u = np.where(np.abs(normals[:, 0]) > 0.5, points[:, 1], points[:, 0]) / self.TILE
        v = points[:, 2] / self.TILE
        roof = np.abs(normals[:, 2]) > 0.5
        uv = np.stack([np.where(roof, 0.01, u), np.where(roof, 0.01, v)], axis=1).astype(np.float32)
        geometry = gfx.Geometry(indices=geometry.indices.data, positions=points, normals=normals, texcoords=uv)
        texture = gfx.TextureMap(gfx.Texture(self._cells() if lit else self._facade(), dim=2, generate_mipmaps=True), wrap="repeat")
        self.solid = gfx.MeshBasicMaterial(map=texture) if lit else gfx.MeshStandardMaterial(map=texture, roughness=0.9)
        self.ghost = gfx.MeshStandardMaterial(map=texture, roughness=0.9, **see_through(0.15))
        super().__init__(geometry, self.solid)
        self.local.position = (lo + hi) / 2
        self.cast_shadow = self.receive_shadow = True
        self.add(gfx.Line(
            gfx.Geometry(positions=box_edges(size + 0.4)), gfx.LineSegmentMaterial(1.2, color=WHITE, **see_through(0.45))))

    @staticmethod
    def _facade() -> np.ndarray:
        """Plain walls. The lines between the floors show the size, and how fast one flies past."""
        image = np.full((128, 128, 4), (54, 59, 62, 255), np.uint8)
        image[::16, :, :3] = 112
        image[:, ::64, :3] = 84
        return image

    @staticmethod
    def _cells() -> np.ndarray:
        """Four floors of cell windows on a floodlit wall."""
        image = np.full((128, 128, 4), (74, 79, 81, 255), np.uint8)
        light = np.random.default_rng(3).random((8, 8)) < 0.35
        for row in range(8):
            for column in range(8):
                y, x = 16 * row + 5, 16 * column + 5
                image[y:y + 6, x:x + 6, :3] = (214, 210, 190) if light[row, column] else (22, 25, 27)
        return image


def box_edges(size) -> np.ndarray:
    """Pairs of points: the twelve edges of a box around the origin."""
    ends = np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * (np.asarray(size) / 2)
    edges = [(i, i | bit) for i in range(8) for bit in (1, 2, 4) if not i & bit]
    return ends[np.array(edges).ravel()].astype(np.float32)


class Zone(gfx.Group):
    """Guard mode: the protected building in a bright outline, and the ground that no intruder may reach."""

    def __init__(self, box: np.ndarray, reach: float):
        super().__init__()
        self.box, self.reach = box, reach
        lo, hi = box
        size = hi - lo + 1.2
        shell = gfx.Mesh(gfx.box_geometry(*size), gfx.MeshBasicMaterial(color=WHITE, **see_through(0.16)))
        outline = gfx.Line(
            gfx.Geometry(positions=box_edges(size)), gfx.LineSegmentMaterial(2.5, color=WHITE, **see_through(0.95)))
        shell.local.position = outline.local.position = (lo + hi) / 2
        # Everything within `reach` of the walls: the footprint with round corners.
        turn = np.linspace(0, np.pi / 2, 13)
        corners = ((hi[0], hi[1]), (lo[0], hi[1]), (lo[0], lo[1]), (hi[0], lo[1]))
        rim = np.concatenate([
            np.c_[x + reach * np.cos(turn + i * np.pi / 2), y + reach * np.sin(turn + i * np.pi / 2), np.full(len(turn), 1.5)]
            for i, (x, y) in enumerate(corners)])
        points = np.float32([((lo + hi) / 2)[:2].tolist() + [1.5], *rim, rim[0]])
        fan = np.arange(1, len(rim) + 1)
        self.floor = gfx.Mesh(
            gfx.Geometry(indices=np.stack([np.zeros_like(fan), fan, fan + 1], axis=1).astype(np.int32), positions=points),
            gfx.MeshBasicMaterial(color=WHITE, **see_through(0.05)))
        self.rim = gfx.Line(gfx.Geometry(positions=points[1:]), gfx.LineMaterial(2, color=WHITE, **see_through(0.7)))
        self.add(shell, outline, self.floor, self.rim)

    def alarm(self, on: bool) -> None:
        """Red while an intruder has just got through."""
        self.floor.material.color = self.rim.material.color = DRONE_COLOURS[True] if on else WHITE
        self.floor.material.opacity = 0.2 if on else 0.05


class WingGlow(gfx.Mesh):
    """Prison mode: yellow light over a wing that may be next, red once it is named."""

    def __init__(self, lo, hi):
        size = hi - lo + 2.5
        super().__init__(gfx.box_geometry(*size), gfx.MeshBasicMaterial(color=CONTACT, **see_through(0, depth_test=False)))
        self.edges = gfx.Line(
            gfx.Geometry(positions=box_edges(size)), gfx.LineSegmentMaterial(3, color=CONTACT, **see_through(0, depth_test=False)))
        self.add(self.edges)
        self.local.position = (lo + hi) / 2

    def show(self, chance: float, named: bool) -> None:
        for material, opacity in ((self.material, 0.3), (self.edges.material, 0.95)):
            material.color = VERDICTS["threat" if named else "unknown"]
            material.opacity = opacity * chance


def merge(*parts) -> gfx.Geometry:
    """One geometry from (geometry, position, turn about z, colour) parts. Far cheaper to draw than many."""
    indices, positions, normals, colours, start = [], [], [], [], 0
    for geometry, position, angle, colour in parts:
        turn = np.array([[np.cos(angle), np.sin(angle), 0], [-np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
        points = geometry.positions.data
        indices.append(geometry.indices.data + start)
        positions.append(points @ turn + position)
        normals.append(geometry.normals.data @ turn)
        colours.append(np.tile(gfx.Color(colour).rgba, (len(points), 1)))
        start += len(points)
    return gfx.Geometry(
        indices=np.concatenate(indices).astype(np.int32),
        **{name: np.concatenate(data).astype(np.float32)
           for name, data in (("positions", positions), ("normals", normals), ("colors", colours))})


def make_camera_drone(red: bool = False) -> tuple[gfx.Geometry, gfx.Geometry]:
    """White and bulky, with landing legs and a camera below. The body, and the four spinning rotors as discs."""
    shell, disc = (DRONE_COLOURS[True],) * 2 if red else ("#f1f3f2", "#dfe3e2")
    arm, rotor = gfx.box_geometry(20, 1.1, 1), gfx.cylinder_geometry(4.4, 4.4, 0.3, radial_segments=24)
    leg, skid = gfx.box_geometry(0.7, 0.7, 5), gfx.box_geometry(9, 0.8, 0.7)
    quarter = np.pi / 4
    body = merge(
        (gfx.box_geometry(9, 6, 3), (0, 0, 0), 0, shell),
        (gfx.sphere_geometry(1.9, 12, 8), (4, 0, -2.8), 0, "#20262e"),
        (arm, (0, 0, 0), quarter, "#b9bfc1"), (arm, (0, 0, 0), -quarter, "#b9bfc1"),
        *((leg, (0, y, -3.5), 0, "#b9bfc1") for y in (-4, 4)), *((skid, (0, y, -6), 0, "#b9bfc1") for y in (-4, 4)))
    rotors = merge(*(
        (rotor, (10 * np.cos(a), 10 * np.sin(a), 1.4), 0, disc) for a in quarter * np.array([1, 3, 5, 7])))
    return body, rotors


def make_racing_drone(red: bool = True) -> tuple[gfx.Geometry, gfx.Geometry]:
    """A slim arrow in glowing red on a black frame, with small rotors."""
    red = DRONE_COLOURS[True] if red else "#f1f3f2"
    nose = gfx.cone_geometry(2.6, 9, radial_segments=4)
    points, normals = nose.positions.data, nose.normals.data
    ahead = np.array([[0, 0, -0.5], [0, 1, 0], [1, 0, 0]], np.float32)  # it points along +x, and is flat
    nose = gfx.Geometry(indices=nose.indices.data, positions=points @ ahead, normals=normals @ ahead)
    arm, rotor = gfx.box_geometry(17, 1, 0.7), gfx.cylinder_geometry(2.9, 2.9, 0.3, radial_segments=20)
    spread = np.radians([35, 145, 215, 325])
    body = merge(
        (nose, (6, 0, 0.4), 0, red), (gfx.box_geometry(9, 3, 1.8), (-2, 0, 0.4), 0, red),
        (gfx.box_geometry(3.5, 0.5, 4), (-5.5, 0, 2.6), 0, red),
        *((arm, (0, 0, 0), a, "#14171c") for a in spread[:2]))
    rotors = merge(*((rotor, (8.5 * np.cos(a), 8.5 * np.sin(a), 1), 0, red) for a in spread))
    return body, rotors


class Drone(gfx.Group):
    """The true position of a target. Larger than life, so it stays visible across the arena."""

    SHAPES = {(racing, red): make(red)
              for racing, make in ((False, make_camera_drone), (True, make_racing_drone)) for red in (False, True)}
    SHELLS = {
        False: gfx.MeshStandardMaterial(color_mode="vertex", roughness=0.5),
        True: gfx.MeshBasicMaterial(color_mode="vertex")}  # glows, so shade does not hide the colour
    DISC = gfx.MeshBasicMaterial(color_mode="vertex", **see_through(0.45))

    def __init__(self, racing: bool = False):
        super().__init__()
        self.racing = self.red = racing
        body, rotors = self.SHAPES[racing, racing]
        self.add(gfx.Mesh(body, self.SHELLS[racing]), gfx.Mesh(rotors, self.DISC))
        for part in self.children:
            part.cast_shadow = True
        self.path: deque = deque(maxlen=PATH_POSES)  # where it was, up to the last whole step

    def paint(self, red: bool) -> None:
        """Racing drones are red. In guard mode the intruders are, whatever their type."""
        if red != self.red:
            self.red = red
            shell, discs = self.children
            shell.geometry, discs.geometry = self.SHAPES[self.racing, red]
            shell.material = self.SHELLS[red]


class WindStreaks(gfx.Line):
    """Fading tracers in the steady city wind. Buildings hide them like any other 3D object."""

    def __init__(self, wind: np.ndarray):
        self.velocity = wind
        self.speed = np.linalg.norm(wind)
        # A separate, repeatable distribution of tracer origins, independent of the simulator.
        self.origins = np.random.default_rng(42).uniform((0, 0, 40), (SIZE, SIZE, 260), (64, 3))
        self.tail = wind * min(12, 60 / max(1, self.speed))  # cap the trail at 60 m in high winds
        count = 2 * len(self.origins)
        geometry = gfx.Geometry(positions=np.zeros((count, 3), np.float32),
                                colors=np.tile(np.float32(gfx.Color(WIND).rgba), (count, 1)))
        super().__init__(geometry, gfx.LineSegmentMaterial(1.6, color_mode="vertex", **see_through(0.7)))
        self.visible = False

    def update(self, time: float) -> None:
        # Exaggerate the motion eightfold so a few metres per second reads at city scale.
        heads = self.origins + self.velocity * (8 * time)
        heads[:, :2] %= SIZE
        distance = np.minimum(heads[:, :2], SIZE - heads[:, :2]).min(axis=1)
        positions, colours = self.geometry.positions, self.geometry.colors
        positions.data[::2] = heads - self.tail
        positions.data[1::2] = heads
        colours.data[::2, 3] = 0
        colours.data[1::2, 3] = np.clip(distance / 80, 0, 1)
        positions.update_full()
        colours.update_full()


class Station(gfx.Group):
    """A dish on its mast, with the beam it currently looks through."""

    STEPS = 8  # segments along each side of the beam's far edge

    def __init__(self, sensor):
        super().__init__()
        self.range, self.fov = sensor.max_range, sensor.fov
        self.local.position = sensor.position
        light = gfx.MeshStandardMaterial(color="#c9cecf", roughness=0.5, metalness=0.3)
        dark = gfx.MeshStandardMaterial(color="#4a5053", roughness=0.7)
        height = sensor.position[2]
        base = gfx.Mesh(gfx.cylinder_geometry(16, 11, 10, radial_segments=24), dark)
        base.local.position = (0, 0, 5 - height)
        mast = gfx.Mesh(gfx.cylinder_geometry(5, 3.5, height - 10, radial_segments=16), light)
        mast.local.position = (0, 0, (10 - height) / 2)
        dish = gfx.Mesh(gfx.cylinder_geometry(4, 15, 7, radial_segments=32), light)
        dish.local.rotation = la.quat_from_axis_angle((0, 1, 0), np.pi / 2)  # face along +x
        dish.local.position = (6, 0, 0)
        self.head = gfx.Group()
        self.head.add(dish)
        self.add(base, mast, self.head)
        for part in (base, mast, dish):
            part.cast_shadow = True

        rim = np.arange(4 * self.STEPS)
        after = np.roll(rim, -1)
        corners = rim[:: self.STEPS]
        self.points = np.zeros((len(rim) + 1, 3), np.float32)
        faces = np.stack([np.zeros_like(rim), rim + 1, after + 1], axis=1).astype(np.int32)
        self.edge_index = np.concatenate([
            np.stack([rim + 1, after + 1], axis=1), np.stack([np.zeros(4, int), corners + 1], axis=1)])
        ground = [(0, 0, 1, 1)]
        self.volume = gfx.Mesh(
            gfx.Geometry(indices=faces, positions=self.points),
            gfx.MeshBasicMaterial(color=WHITE, side="both", **see_through(0.006, clipping_planes=ground)))
        self.edges = gfx.Line(
            gfx.Geometry(positions=self.points[self.edge_index].reshape(-1, 3)),
            gfx.LineSegmentMaterial(1, color=WHITE, **see_through(0.13, clipping_planes=ground)))
        self.beam = gfx.Group()
        self.beam.add(self.volume, self.edges)
        self.add(self.beam)

    def aim(self, azimuth: float, elevation: float) -> None:
        turn = la.quat_from_axis_angle((0, 0, 1), azimuth)
        self.head.local.rotation = la.quat_mul(turn, la.quat_from_axis_angle((0, 1, 0), -elevation))
        # The beam is a window in azimuth and elevation, so its shape changes with elevation.
        h = self.fov / 2
        corners = np.array([[-h, -h], [h, -h], [h, h], [-h, h]])
        f = np.arange(self.STEPS)[None, :, None] / self.STEPS
        sides = corners[:, None] + (np.roll(corners, -1, axis=0) - corners)[:, None] * f
        az, el = (sides.reshape(-1, 2) + (azimuth, elevation)).T
        self.points[1:] = self.range * np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], axis=1)
        self.volume.geometry.positions.set_data(self.points)
        self.edges.geometry.positions.set_data(self.points[self.edge_index].reshape(-1, 3))


class TrackMarker(gfx.Group):
    """The tracker's estimate: a 3-sigma ellipsoid and the path so far.

    White while a dish can see the drone, orange while buildings hide it from every dish. In guard
    mode the colour is the verdict. The ellipsoid shows through buildings.
    """

    SPHERE = gfx.sphere_geometry(1, 16, 10)
    MATERIALS = {
        look: (
            gfx.MeshBasicMaterial(color=colour, **see_through(opacity, depth_test=False)),
            gfx.MeshBasicMaterial(color=colour, wireframe=True, **see_through(2 * opacity, depth_test=False)),
        )
        for look, colour, opacity in (
            (False, WHITE, 0.08), (True, HIDDEN, 0.06), *((verdict, colour, 0.04) for verdict, colour in VERDICTS.items()))
    }

    def __init__(self):
        super().__init__()
        self.path: deque = deque(maxlen=TRAIL_STEPS)  # (position, look)
        self.meshes = [gfx.Mesh(self.SPHERE, material) for material in self.MATERIALS[False]]
        self.ellipsoid = gfx.Group()
        self.ellipsoid.add(*self.meshes)
        n = TRAIL_STEPS + 1
        self.trail = gfx.Line(
            gfx.Geometry(positions=np.full((n, 3), np.nan, np.float32), colors=np.zeros((n, 4), np.float32)),
            gfx.LineMaterial(1.5, color_mode="vertex", **see_through(1)))
        self.add(self.ellipsoid, self.trail)

    def place(self, position, cov, look: bool | str) -> None:
        """`look` is whether the track is hidden, or its verdict in guard mode."""
        # {x : x' P^-1 x = 9} is the unit sphere multiplied by 3 times the Cholesky factor of P.
        matrix = np.eye(4)
        matrix[:3, :3] = 3 * np.linalg.cholesky(cov)
        matrix[:3, 3] = position
        self.ellipsoid.local.matrix = matrix
        for mesh, material in zip(self.meshes, self.MATERIALS[look]):
            mesh.material = material

        n = TRAIL_STEPS + 1
        steps = [*self.path, (position, look)]
        points, colours = np.full((n, 3), np.nan, np.float32), np.zeros((n, 4), np.float32)
        points[-len(steps):] = [p for p, _ in steps]
        colours[-len(steps):] = [gfx.Color(TRACK_COLOURS[look]).rgba for _, look in steps]
        colours[:, 3] = np.linspace(0, 0.75, n) ** 1.5
        self.trail.geometry.positions.set_data(points)
        self.trail.geometry.colors.set_data(colours)
