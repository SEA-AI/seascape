"""The houses of a shore: timber walls, windows and a gabled roof."""

import math
from dataclasses import replace
from typing import NamedTuple

import bpy
import numpy as np

from seascape.blender.blend import node
from seascape.blender.heat import SPECULAR_ZONES, Heat, zone_skin
from seascape.blender.land_heat import ground_skin
from seascape.physics import thermal

# Judgement: a house's plan, down to a boathouse's, long side and short, its walls'
# height and its roof's pitch.
LONG_M, SHORT_M, WALL_M = (3.0, 9.0), (2.5, 6.0), (2.2, 3.5)
PITCH_RAD = (math.radians(25.0), math.radians(45.0))
# Judgement: the eaves overhang, and the walls run on into sloping ground.
EAVES_M = 0.4
FOOTING_M = 4.0
# Judgement: a window's size, its closest neighbour and its stand off the wall, which
# keeps the two from sharing a plane.
WINDOW_M, WINDOW_SPACING_M, PROUD_M = (1.1, 1.3), 2.6, 0.03
TALLEST_M = WALL_M[1] + (SHORT_M[1] / 2 + EAVES_M) * math.tan(PITCH_RAD[1])
KINDS = 24
# Judgement: how far weather and grime move what a wall or roof absorbs.
WEATHERED = 0.2


class Finish(NamedTuple):
    """What a face is made of: `rgb` its linear visible reflectance, `absorptance` how
    much of the sun it takes where not its zone's.
    """

    rgb: tuple[float, float, float]
    zone: thermal.ZoneName
    absorptance: float | None = None


# Judgement: Nordic timber, red ochre most often, then yellow, white and bare grey.
WALLS = (
    Finish((0.2, 0.035, 0.02), "wood_composite"),
    Finish((0.2, 0.035, 0.02), "wood_composite"),
    Finish((0.45, 0.28, 0.08), "paint_superstructure", 0.5),
    Finish((0.65, 0.63, 0.58), "paint_superstructure", 0.3),
    Finish((0.2, 0.19, 0.17), "wood_composite"),
)
# Judgement: clay tile and dark felt.
ROOFS = (Finish((0.25, 0.08, 0.045), "deck"), Finish((0.04, 0.04, 0.045), "deck"))
PANE = Finish((0.02, 0.025, 0.03), "glass")


def _worn(finish: Finish) -> thermal.Zone:
    """`finish`, from bleached to grimy."""
    zone = thermal.ZONES[finish.zone]
    mean = zone.absorptance if finish.absorptance is None else finish.absorptance
    low, high = max(mean - WEATHERED, 0.0), min(mean + WEATHERED, 1.0)
    return replace(zone, absorptance=mean, absorptance_range=(low, high))


def _skin(finish: Finish, heat: Heat | None) -> bpy.types.Material:
    if heat is not None and finish.zone in SPECULAR_ZONES:
        return zone_skin(finish.zone, heat, finish.absorptance, wet=False)
    material = bpy.data.materials.new("house")
    tree = material.node_tree
    tree.nodes.clear()
    if heat is not None:
        normal = tree.nodes.new("ShaderNodeNewGeometry").outputs["Normal"]
        own = tree.nodes.new("ShaderNodeObjectInfo").outputs["Random"]
        skin = ground_skin(
            tree, normal, _worn(finish), heat, "house", 2.0 * TALLEST_M, own
        )
        node(tree, "ShaderNodeOutputMaterial", {"Surface": skin})
        return material
    matte = node(tree, "ShaderNodeBsdfDiffuse", {"Color": (*finish.rgb, 1.0)})
    node(tree, "ShaderNodeOutputMaterial", {"Surface": matte.outputs["BSDF"]})
    return material


def _shape(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """A house's quads (N, 4, 3), its ridge along x and its floor at 0, and what each is
    of: 0 wall, 1 roof, 2 window. Each turns anticlockwise seen from outside, and a
    gable's triangle is a quad with its top corner twice.
    """
    half_x, half_y = (rng.uniform(*size) / 2 for size in (LONG_M, SHORT_M))
    wall, slope = rng.uniform(*WALL_M), math.tan(rng.uniform(*PITCH_RAD))
    ridge = wall + half_y * slope
    quads, kinds = [], []

    def add(kind: int, *corners: tuple[float, float, float]) -> None:
        quads.append(corners)
        kinds.append(kind)

    out_x, out_y = half_x + EAVES_M, half_y + EAVES_M
    eaves = wall - EAVES_M * slope
    for s in (1.0, -1.0):
        x, y = s * half_x, s * half_y
        long = ((x, y, -FOOTING_M), (-x, y, -FOOTING_M), (-x, y, wall), (x, y, wall))
        add(0, *long)
        gable = ((x, -y, -FOOTING_M), (x, y, -FOOTING_M), (x, y, wall), (x, -y, wall))
        add(0, *gable)
        add(0, (x, -y, wall), (x, y, wall), (x, 0.0, ridge), (x, 0.0, ridge))
        ex, ey = s * out_x, s * out_y
        add(1, (ex, ey, eaves), (-ex, ey, eaves), (-ex, 0.0, ridge), (ex, 0.0, ridge))
        wide, tall = WINDOW_M[0] / 2, WINDOW_M[1]
        count = int(2 * half_x // WINDOW_SPACING_M)
        for low in np.arange(1.0, wall - tall, 2.7):
            for i in range(count):
                at = (i - (count - 1) / 2) * WINDOW_SPACING_M
                side, off = s * wide, y + s * PROUD_M
                add(
                    2,
                    (at + side, off, low),
                    (at - side, off, low),
                    (at - side, off, low + tall),
                    (at + side, off, low + tall),
                )
    return np.array(quads), np.array(kinds)


def houses(
    name: str, heat: Heat | None, rng: np.random.Generator
) -> list[bpy.types.Mesh]:
    """`KINDS` houses to stand about, each with walls and a roof of its own."""
    walls, roofs = ([_skin(f, heat) for f in kind] for kind in (WALLS, ROOFS))
    pane = _skin(PANE, heat)
    made = []
    for i in range(KINDS):
        quads, kinds = _shape(rng)
        mesh = bpy.data.meshes.new(f"{name}_{i}")
        faces = np.arange(4 * len(quads)).reshape(-1, 4)
        mesh.from_pydata(quads.reshape(-1, 3), [], faces)
        for material in (walls[rng.integers(len(walls))], roofs[i % len(roofs)], pane):
            mesh.materials.append(material)
        mesh.polygons.foreach_set("material_index", kinds.astype(np.int32))
        # Workaround: Blender takes a quad with a doubled corner only once validated.
        mesh.validate()
        made.append(mesh)
    return made
