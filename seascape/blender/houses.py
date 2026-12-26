"""The houses of a shore as meshes, painted in EO and at their heat balance in LWIR."""

from dataclasses import replace
from typing import NamedTuple

import bpy
import numpy as np

from seascape.blender.blend import node
from seascape.blender.heat import SPECULAR_ZONES, Heat, reflecting
from seascape.blender.land_heat import ranged
from seascape.physics import thermal
from seascape.physics.houses import Part, shape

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


def surface(
    tree: bpy.types.NodeTree,
    finish: Finish,
    heat: Heat | None,
    own: bpy.types.NodeSocket,
) -> bpy.types.NodeSocket:
    """`finish` as the band sees it. `own` is how grimy this house is, 0 to 1, which
    only LWIR shows.

    Limitation: nothing shades a house from the sun, not even its own eaves.
    """
    if heat is None:
        matte = node(tree, "ShaderNodeBsdfDiffuse", {"Color": (*finish.rgb, 1.0)})
        return matte.outputs["BSDF"]
    zone = _worn(finish)
    normal = tree.nodes.new("ShaderNodeNewGeometry").outputs["Normal"]
    glow = ranged(tree, zone, heat, f"house_{finish.zone}", normal, 1.0, own)
    mirror = finish.zone if finish.zone in SPECULAR_ZONES else None
    return reflecting(tree, glow, zone.emissivity, mirror)


def _skin(finish: Finish, heat: Heat | None) -> bpy.types.Material:
    material = bpy.data.materials.new("house")
    tree = material.node_tree
    tree.nodes.clear()
    own = tree.nodes.new("ShaderNodeObjectInfo").outputs["Random"]
    skin = surface(tree, finish, heat, own)
    node(tree, "ShaderNodeOutputMaterial", {"Surface": skin})
    return material


def houses(heat: Heat | None, rng: np.random.Generator) -> list[bpy.types.Mesh]:
    """`KINDS` houses to stand about, each of its own shape."""
    walls, roofs = ([_skin(f, heat) for f in kind] for kind in (WALLS, ROOFS))
    pane = _skin(PANE, heat)
    made = []
    for i in range(KINDS):
        parts, corners = zip(*shape(rng), strict=True)
        ends = np.cumsum([len(c) for c in corners])
        mesh = bpy.data.meshes.new(f"house_{i}")
        faces = [range(end - len(c), end) for c, end in zip(corners, ends, strict=True)]
        mesh.from_pydata(np.concatenate(corners), [], faces)
        slots = {
            Part.WALL: walls[rng.integers(len(walls))],
            Part.ROOF: roofs[i % len(roofs)],
            Part.WINDOW: pane,
        }
        for part in Part:
            mesh.materials.append(slots[part])
        mesh.polygons.foreach_set("material_index", np.array(parts, np.int32))
        made.append(mesh)
    return made
