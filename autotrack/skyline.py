"""Draws the city around the prison at night: towers with neon, a railway in a glass tube, bridges and trees."""

from functools import cache

import numpy as np
import pygfx as gfx

from .city import SIZE
from .models import WHITE, Building, box_edges, make_streets, see_through
from .prison import Site

# Cool colours only. Yellow, orange, red and blue say something about drones.
NEON = ("#1fd6c4", "#9b6bff", "#cfe6ea")
TRAIN = np.array([46.0, 2.8, 3.2])
TRAIN_SPEED = 22.0  # m/s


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


class NeonBuilding(Building):
    def __init__(self, lo, hi, variant: int):
        super().__init__(lo, hi)
        self.clear()  # its edges are drawn with those of the whole city
        self.solid = gfx.MeshStandardMaterial(
            color="#23282c", roughness=0.7, emissive="#ffffff", emissive_map=windows(variant))
        self.ghost = gfx.MeshBasicMaterial(color="#5b666c", **see_through(0.12))
        self.material = self.solid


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
    """Everything around the drones. `buildings` holds what can turn to glass, by the number of its box."""

    def __init__(self, site: Site):
        super().__init__()
        kinds, lo, hi = np.array(site.kinds), site.lo, site.hi
        centre, size = (lo + hi) / 2, hi - lo
        rng = np.random.default_rng(len(kinds))
        self.buildings: dict[int, Building] = {}
        self.trains: list[tuple[gfx.Mesh, np.ndarray, np.ndarray, int]] = []
        self.lines: list[np.ndarray] = []
        self.colours: list[np.ndarray] = []

        for i in np.flatnonzero(np.isin(kinds, ("wing", "wall", "tower", "block", "bridge"))):
            if kinds[i] in ("wing", "wall"):
                building = Building(lo[i], hi[i], lit=kinds[i] == "wing")
            else:
                variant = int(rng.integers(9))
                building = NeonBuilding(lo[i], hi[i], variant)
                self._neon(kinds[i], lo[i], hi[i], NEON[variant % len(NEON)], rng)
            self.buildings[i] = building
        self.add(*self.buildings.values())

        box = gfx.box_geometry(1, 1, 1)
        pillars, decks, trees = (kinds == kind for kind in ("pillar", "deck", "tree"))
        if pillars.any():
            self.add(instanced(box, "#3a4146", centre[pillars], size[pillars]))
        if trees.any():
            # A little larger than the box, because it has no corners.
            self.add(instanced(gfx.sphere_geometry(0.56, 7, 5), "#2f5a4d", centre[trees], size[trees]))
            foot, trunk = centre[trees].copy(), np.full((trees.sum(), 3), 0.7)
            foot[:, 2], trunk[:, 2] = lo[trees, 2] / 2, lo[trees, 2]
            self.add(instanced(box, "#1c2224", foot, trunk))
        for a, b in runs(lo[decks], hi[decks]):
            self._railway(a, b)

        solid = np.isin(kinds, ("tower", "block"))
        lanes = [free_lanes(lo[solid, axis], hi[solid, axis]) for axis in (0, 1)]
        self.add(make_streets(lanes[1], lanes[0], trees=False))
        # The yard covers the streets that would run through the prison.
        a, b = lo[4:8].min(axis=0), hi[4:8].max(axis=0)
        yard = gfx.Mesh(gfx.plane_geometry(*(b - a)[:2]), gfx.MeshStandardMaterial(color="#2a2f32", roughness=1))
        yard.local.position = (*((a + b) / 2)[:2], 1.2)
        yard.receive_shadow = True
        self.add(yard)
        geometry = gfx.Geometry(positions=np.concatenate(self.lines).astype(np.float32), colors=np.concatenate(self.colours).astype(np.float32))
        for width, opacity in ((1.6, 0.8), (7, 0.1)):
            self.add(gfx.Line(geometry, gfx.LineSegmentMaterial(width, color_mode="vertex", **see_through(opacity))))

    def _line(self, points, colour: str, strength: float = 1.0) -> None:
        points = np.asarray(points, float).reshape(-1, 3)
        self.lines.append(points)
        self.colours.append(np.tile((*gfx.Color(colour).rgb, strength), (len(points), 1)))

    def _neon(self, kind: str, lo, hi, colour: str, rng) -> None:
        """Dim edges that show the shape, and bright tubes along some roofs and corners."""
        self._line(box_edges(hi - lo + 0.4) + (lo + hi) / 2, "#7f8b90", 0.3)
        (x0, y0, _), (x1, y1, top) = lo - 0.3, hi + 0.3
        rim = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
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
        tube = gfx.Mesh(gfx.box_geometry(*size), gfx.MeshBasicMaterial(color=NEON[2], **see_through(0.07)))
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
