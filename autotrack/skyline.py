"""Draws the city around the prison at night: towers with neon, traffic, railways in glass tubes and trees.

The city has hundreds of boxes, so everything that looks the same is one mesh.
"""

from functools import cache

import numpy as np
import pygfx as gfx
from scipy.ndimage import gaussian_filter

from .city import SIZE
from .models import WHITE, Building, box_edges, make_streets, see_through
from .prison import Site

# Cool colours only. Yellow, orange, red and blue say something about drones.
NEON = ("#1fd6c4", "#9b6bff", "#cfe6ea")
TRAIN = np.array([46.0, 2.8, 3.2])
TRAIN_SPEED = 22.0  # m/s
PLAIN = {"road": "#343b40", "pillar": "#2c3337", "roof": "#3b444a", "mast": "#59646a", "crane": "#59646a", "canopy": "#39474b"}


@cache
def windows(variant: int) -> gfx.TextureMap:
    """Ten floors of offices and flats. Lights are on in groups, as people live and work next to each other."""
    rng = np.random.default_rng(variant)
    image = np.zeros((128, 128, 4), np.uint8)
    image[..., 3] = 255
    tint = np.array(gfx.Color(NEON[variant % len(NEON)]).rgb)
    for floor in range(10):
        on = False
        for column in range(16):
            if rng.random() < 0.45:
                on = rng.random() < 0.3
            glow = rng.uniform(0.35, 0.8) if on else 0.04
            colour = 0.55 * np.array([0.95, 0.9, 0.78]) + 0.45 * tint
            y, x = 12 * floor + 7, 8 * column + 2
            image[y:y + 6, x:x + 5, :3] = 255 * glow * colour
    return gfx.TextureMap(gfx.Texture(image, dim=2, generate_mipmaps=True), wrap="repeat")


@cache
def adverts() -> gfx.TextureMap:
    """Four screens, one above the other, with writing that nobody can read."""
    rng = np.random.default_rng(4)
    image = np.zeros((256, 128, 4), np.uint8)
    image[..., 3] = 255
    for i in range(4):
        screen = image[64 * i:64 * i + 64]
        colour = 255 * np.array(gfx.Color(NEON[i % len(NEON)]).rgb)
        screen[2:-2, 2:-2, :3] = 0.22 * colour
        screen[8:-8, 8:40, :3] = 0.8 * colour
        screen[16:-16, 16:32, :3] = 0.15 * colour
        for row in range(3):
            for column in range(9):
                if rng.random() < 0.75:
                    x, y = 48 + 8 * column, 10 + 16 * row
                    screen[y:y + rng.integers(4, 12), x:x + rng.integers(3, 7), :3] = colour
    return gfx.TextureMap(gfx.Texture(image, dim=2, generate_mipmaps=True), wrap="repeat")


class Boxes(gfx.Mesh):
    """Many boxes in one mesh. A box disappears when its corners fall together."""

    def __init__(self, lo, hi, material, texcoords=None):
        cube = gfx.box_geometry(1, 1, 1)
        corners, normals = cube.positions.data, cube.normals.data
        size, n = hi - lo, len(lo)
        self.corners = (((lo + hi) / 2)[:, None] + corners * size[:, None]).astype(np.float32)
        faces = cube.indices.data + len(corners) * np.arange(n)[:, None, None]
        extra = {} if texcoords is None else {"texcoords": texcoords(self.corners, normals).reshape(-1, 2).astype(np.float32)}
        super().__init__(gfx.Geometry(
            indices=faces.reshape(-1, 3).astype(np.uint32), positions=self.corners.reshape(-1, 3).copy(),
            normals=np.tile(normals, (n, 1)).astype(np.float32), **extra), material)
        self.shown = np.ones(n, bool)

    def show(self, shown) -> None:
        buffer, k = self.geometry.positions, self.corners.shape[1]
        for i in np.flatnonzero(shown != self.shown):
            buffer.data[k * i:k * i + k] = self.corners[i] if shown[i] else self.corners[i, 0]
            buffer.update_range(k * i, k)
        self.shown = shown.copy()


def instanced(geometry, colour: str, centres, sizes) -> gfx.InstancedMesh:
    """Many small things in one draw call. The geometry is 1 m large in every direction."""
    mesh = gfx.InstancedMesh(geometry, gfx.MeshStandardMaterial(color=colour, roughness=1), len(centres))
    for i, (centre, size) in enumerate(zip(centres, sizes)):
        matrix = np.diag([*size, 1.0])
        matrix[:3, 3] = centre
        mesh.set_matrix_at(i, matrix)
    mesh.cast_shadow = mesh.receive_shadow = True
    return mesh


def free_lanes(lo, hi) -> list[float]:
    """The middle of each street: gaps of at least 12 m between the buildings that go through the whole city."""
    taken = np.zeros(int(SIZE), bool)
    for a, b in zip(lo, hi):
        taken[max(0, int(a)): max(0, int(np.ceil(b)))] = True
    edges = np.flatnonzero(np.diff(np.r_[True, taken, True].astype(int)))
    return [(a + b) / 2 for a, b in zip(edges[::2], edges[1::2]) if b - a >= 12]


def runs(lo, hi) -> list[tuple[np.ndarray, np.ndarray]]:
    """Joins the pieces of the railway into straight lines."""
    lines = []
    for a, b in sorted(zip(lo, hi), key=lambda box: tuple(box[0])):
        for line in lines:
            axis = int(np.argmax(line[1][:2] - line[0][:2]))
            if abs(line[1][axis] - a[axis]) < 1 and abs(line[0][1 - axis] - a[1 - axis]) < 1:
                line[1][axis] = b[axis]
                break
        else:
            lines.append((a.copy(), b.copy()))
    return lines


class Skyline(gfx.Group):
    """Everything around the drones. What is drawn is what blocks the view, except for lights and tree trunks.

    The railway tubes block it too. They are only clear to the spectator, to show the trains.
    """

    def __init__(self, site: Site):
        super().__init__()
        kinds, lo, hi = np.array(site.kinds), site.lo, site.hi
        centre, size = (lo + hi) / 2, hi - lo
        rng = np.random.default_rng(len(kinds))
        self.trains: list[tuple[gfx.Mesh, np.ndarray, np.ndarray, int]] = []
        self.tubes: list[gfx.Mesh] = []
        self.pane = gfx.MeshBasicMaterial(color=NEON[2], **see_through(0.07))
        self.shell = gfx.MeshStandardMaterial(color="#35444a", roughness=0.8)
        self.lines: list[np.ndarray] = []
        self.colours: list[np.ndarray] = []
        self.prison = [Building(lo[i], hi[i], lit=kinds[i] == "wing") for i in np.flatnonzero(np.isin(kinds, ("wing", "wall")))]
        self.add(*self.prison)

        # The upper parts of a tower look like the part they stand on.
        homes = np.flatnonzero(np.isin(kinds, ("tower", "block", "bridge")))
        look = rng.integers(9, size=len(kinds))
        for i in homes:
            below = homes[(np.abs(hi[homes, 2] - lo[i, 2]) < 0.1) & (lo[homes, :2] <= centre[i, :2]).all(axis=1)
                          & (hi[homes, :2] >= centre[i, :2]).all(axis=1)]
            if lo[i, 2] > 1 and len(below):
                look[i] = look[below[0]]
            self._neon(kinds[i], lo[i], hi[i], NEON[look[i] % len(NEON)], rng)

        self.city: list[tuple[np.ndarray, Boxes]] = []  # which boxes of the site each mesh has
        shift = rng.integers(16, size=(len(kinds), 2)) / (16, 10.0)

        def facade(boxes):
            def texcoords(corners, normals):
                u = np.where(np.abs(normals[:, 0]) > 0.5, corners[..., 1], corners[..., 0]) / Building.TILE + shift[boxes, :1]
                flat = np.abs(normals[:, 2]) > 0.5
                return np.stack([np.where(flat, 0.01, u), np.where(flat, 0.01, corners[..., 2] / Building.TILE)], axis=-1)
            return texcoords

        def screen(corners, normals):
            low, high = corners.min(axis=1, keepdims=True), corners.max(axis=1, keepdims=True)
            at = (corners - low) / (high - low)
            wide = np.argmax((high - low)[..., :2], axis=2)[..., None]
            u = np.take_along_axis(at, np.broadcast_to(wide, (*at.shape[:2], 1)), axis=2)[..., 0]
            return np.stack([u, (np.arange(len(at))[:, None] % 4 + 0.02 + 0.96 * at[..., 2]) / 4], axis=-1)

        for variant in range(9):
            boxes = homes[look[homes] == variant]
            self._boxes(boxes, lo, hi, gfx.MeshStandardMaterial(
                color="#23282c", roughness=0.7, emissive="#ffffff", emissive_map=windows(variant)), facade(boxes))
        for kind, colour in PLAIN.items():
            self._boxes(np.flatnonzero(kinds == kind), lo, hi, gfx.MeshStandardMaterial(color=colour, roughness=0.9))
        signs = np.flatnonzero(kinds == "sign")
        self._boxes(signs, lo, hi, gfx.MeshBasicMaterial(map=adverts()), screen)
        for i in np.flatnonzero(np.isin(kinds, ("roof", "crane", "canopy"))):
            self._line(box_edges(size[i] + 0.2) + centre[i], NEON[0] if kinds[i] == "canopy" else "#7f8b90", 0.4)
        for i in np.flatnonzero(kinds == "mast"):
            self._line([(*centre[i, :2], hi[i, 2] - 3), (*centre[i, :2], hi[i, 2] + 0.5)], WHITE)
        self.ghosts = Boxes(lo, hi, gfx.MeshBasicMaterial(color="#5b666c", **see_through(0.12)))
        self.ghosts.show(np.zeros(len(lo), bool))
        self.add(self.ghosts)

        trees = kinds == "tree"
        if trees.any():
            # A little larger than the box, because it has no corners.
            self.add(instanced(gfx.sphere_geometry(0.56, 7, 5), "#2f5a4d", centre[trees], size[trees]))
            foot, trunk = centre[trees].copy(), np.full((trees.sum(), 3), 0.7)
            foot[:, 2], trunk[:, 2] = lo[trees, 2] / 2, lo[trees, 2]
            self.add(instanced(gfx.box_geometry(1, 1, 1), "#1c2224", foot, trunk))
        for a, b in runs(lo[kinds == "deck"], hi[kinds == "deck"]):
            self._railway(a, b)

        solid = np.isin(kinds, ("tower", "block"))
        lanes = [free_lanes(lo[solid, axis], hi[solid, axis]) for axis in (0, 1)]
        self.add(make_streets(lanes[1], lanes[0], trees=False))
        a, b = lo[4:8].min(axis=0), hi[4:8].max(axis=0)
        self._ground(a, b, centre, look, np.isin(kinds, ("tower", "block", "sign")) & (lo[:, 2] < 45))
        self._traffic(lanes, runs(lo[kinds == "road"], hi[kinds == "road"]), a, b, rng)
        geometry = gfx.Geometry(positions=np.concatenate(self.lines).astype(np.float32), colors=np.concatenate(self.colours).astype(np.float32))
        for width, opacity in ((1.6, 0.8), (7, 0.1)):
            self.add(gfx.Line(geometry, gfx.LineSegmentMaterial(width, color_mode="vertex", **see_through(opacity))))

    def _boxes(self, boxes, lo, hi, material, texcoords=None) -> None:
        if len(boxes):
            mesh = Boxes(lo[boxes], hi[boxes], material, texcoords)
            mesh.cast_shadow = mesh.receive_shadow = True
            self.city.append((boxes, mesh))
            self.add(mesh)

    def turn_to_glass(self, glass: np.ndarray) -> None:
        """glass: for each box of the site, whether the camera looks through it."""
        for building, on in zip(self.prison, glass):
            building.material = building.ghost if on else building.solid
        shown = np.zeros(len(glass), bool)
        for boxes, mesh in self.city:
            mesh.show(~glass[boxes])
            shown[boxes] = glass[boxes]
        self.ghosts.show(shown)

    def close_tubes(self, closed: bool) -> None:
        for tube in self.tubes:
            tube.material = self.shell if closed else self.pane

    def _ground(self, a, b, centre, look, lamps) -> None:
        """The light of the city on the ground, and the yard over the streets that would run through the prison."""
        light = np.zeros((250, 250, 3))
        for i in np.flatnonzero(lamps):
            x, y = np.clip(centre[i, :2] / SIZE * 250, 0, 249).astype(int)
            light[y, x] += gfx.Color(NEON[look[i] % len(NEON)]).rgb
        light = gaussian_filter(light, (6, 6, 0))
        image = np.dstack([light / light.max(axis=2, keepdims=True).clip(1e-9), light.max(axis=2) / light.max()])
        glow = gfx.Mesh(gfx.plane_geometry(SIZE, SIZE), gfx.MeshBasicMaterial(
            map=gfx.TextureMap(gfx.Texture((255 * image).astype(np.uint8)[::-1].copy(), dim=2)), **see_through(0.28)))
        glow.local.position = (SIZE / 2, SIZE / 2, 1.0)
        yard = gfx.Mesh(gfx.plane_geometry(*(b - a)[:2]), gfx.MeshStandardMaterial(color="#2a2f32", roughness=1))
        yard.local.position = (*((a + b) / 2)[:2], 1.2)
        yard.receive_shadow = True
        self.add(glow, yard)

    def _traffic(self, lanes, roads, a, b, rng) -> None:
        """Lights of cars. White ones come, violet ones go. They are flat on the road and hide nothing."""
        ways = []  # axis, across, height, from, to, cars
        for axis in (0, 1):
            for lane in lanes[1 - axis]:
                if a[1 - axis] < lane < b[1 - axis]:
                    ways += [(axis, lane, 1.4, 0, a[axis] - 8, 6), (axis, lane, 1.4, b[axis] + 8, SIZE, 6)]
                else:
                    ways.append((axis, lane, 1.4, 0, SIZE, 14))
        for lo, hi in roads:
            axis = int(np.argmax((hi - lo)[:2]))
            ways.append((axis, (lo + hi)[1 - axis] / 2, hi[2] + 0.4, lo[axis], hi[axis], 60))
        cars = np.array([(axis, across + 4 * way, z, start, end - start, rng.random(), way * rng.uniform(9, 17) * (1 + (z > 5)))
                         for axis, across, z, start, end, n in ways for way in (-1, 1) for _ in range(n)])
        self.cars = cars
        colours = np.where(cars[:, 6:] > 0, [*gfx.Color(NEON[1]).rgb, 1], [*gfx.Color("#dfe6e8").rgb, 1])
        self.traffic = gfx.Line(
            gfx.Geometry(positions=np.zeros((2 * len(cars), 3), np.float32),
                         colors=np.repeat(colours, 2, axis=0).astype(np.float32)),
            gfx.LineSegmentMaterial(1.0, thickness_space="world", color_mode="vertex", **see_through(0.9)))
        self.add(self.traffic)
        self.update(0)

    def _line(self, points, colour: str, strength: float = 1.0) -> None:
        points = np.asarray(points, float).reshape(-1, 3)
        self.lines.append(points)
        self.colours.append(np.tile((*gfx.Color(colour).rgb, strength), (len(points), 1)))

    def _neon(self, kind: str, lo, hi, colour: str, rng) -> None:
        """Dim edges that show the shape, and bright tubes along some roofs and corners."""
        self._line(box_edges(hi - lo + 0.4) + (lo + hi) / 2, "#7f8b90", 0.3)
        (x0, y0, _), (x1, y1, top) = lo - 0.3, hi + 0.3
        rim = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
        if lo[2] < 1:
            self._line([(*p, 4.5) for pair in zip(rim, rim[1:]) for p in pair], colour, 0.45)  # shops
        if kind == "bridge" or rng.random() < 0.6:
            levels = [top] if kind != "tower" else [top, top - rng.uniform(4, 9)]
            for z in levels:
                self._line([(*p, z) for pair in zip(rim, rim[1:]) for p in pair], colour)
        if kind == "tower" and rng.random() < 0.5:
            x, y = rim[rng.integers(4)]
            self._line([(x, y, rng.uniform(8, 25)), (x, y, top)], colour, 0.9)

    def _railway(self, lo, hi) -> None:
        """A slab with glass walls. The whole tube is solid, so the train inside hides nothing more."""
        size, centre = hi - lo, (lo + hi) / 2
        axis = int(np.argmax(size[:2]))
        slab = gfx.Mesh(gfx.box_geometry(size[0], size[1], 1.4), gfx.MeshStandardMaterial(color="#3a4146", roughness=0.8))
        slab.local.position = (*centre[:2], lo[2] + 0.7)
        slab.cast_shadow = slab.receive_shadow = True
        tube = gfx.Mesh(gfx.box_geometry(*size), self.pane)
        self.tubes.append(tube)
        tube.local.position = centre
        self._line(box_edges(size + 0.2) + centre, NEON[0], 0.55)
        self.add(slab, tube)
        rings = np.arange(lo[axis] + 12, hi[axis], 12)
        for at in rings:
            corners = [np.insert([w, z], axis, at) for w, z in (
                (lo[1 - axis], lo[2]), (lo[1 - axis], hi[2]), (hi[1 - axis], hi[2]), (hi[1 - axis], lo[2]))]
            self._line([p for pair in zip(corners, corners[1:]) for p in pair], NEON[2], 0.12)
        length = np.minimum(TRAIN, np.r_[size[axis] / 3, size[1 - axis] - 1, size[2] - 2])
        shape = length[[1, 0, 2]] if axis else length
        train = gfx.Mesh(gfx.box_geometry(*shape), gfx.MeshBasicMaterial(color=WHITE))
        train.local.position = (*centre[:2], lo[2] + 1.5 + shape[2] / 2)
        self.add(train)
        self.trains.append((train, lo[axis] + length[0] / 2, hi[axis] - length[0] / 2, axis))

    def update(self, time: float) -> None:
        """The trains go to and fro. They only depend on the time, so a pause stops them."""
        for i, (train, start, end, axis) in enumerate(self.trains):
            at = (time * TRAIN_SPEED + 300 * i) % (2 * (end - start))
            place = np.array(train.local.position)
            place[axis] = start + min(at, 2 * (end - start) - at)
            train.local.position = place
        axis, across, height, start, length, phase, speed = self.cars.T
        along = (phase * length + speed * time) % length
        points = self.traffic.geometry.positions.data.reshape(-1, 2, 3)
        row = np.arange(len(points))
        for end, reach in enumerate((0, 4)):
            points[row, end, axis.astype(int)] = start + np.minimum(along + reach, length)
            points[row, end, 1 - axis.astype(int)] = across
            points[row, end, 2] = height
        self.traffic.geometry.positions.update_full()
