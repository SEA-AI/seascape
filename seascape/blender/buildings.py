"""A town as one mesh, painted in EO and at its heat balance in LWIR."""

from collections.abc import Mapping, Sequence

import bpy
import numpy as np

from seascape.assets.coasts import Style
from seascape.blender.blend import Num, attribute, mix_shader, node, separate
from seascape.blender.heat import Heat
from seascape.blender.houses import PANE, ROOFS, WALLS, Finish, surface
from seascape.physics.buildings import Footprint, raised
from seascape.physics.coasts import STOREY_M
from seascape.physics.houses import (
    SILL_M,
    WINDOW_M,
    WINDOW_SPACING_M,
    Part,
)

# Judgement: red and yellow brick, soot-dark brick, and painted render.
BRICK = (
    Finish((0.2, 0.08, 0.055), "wood_composite", 0.65),
    Finish((0.18, 0.12, 0.09), "wood_composite", 0.75),
    Finish((0.34, 0.29, 0.22), "wood_composite", 0.55),
    Finish((0.5, 0.48, 0.44), "paint_superstructure", 0.35),
)
TOWN: Mapping[Style, tuple[Finish, ...]] = {"nordic": WALLS, "british": BRICK}
# Judgement: clad sheds, pale concrete, and weathered planks or stone.
SHED = Finish((0.36, 0.37, 0.37), "paint_superstructure", 0.5)
TOWER = Finish((0.5, 0.49, 0.46), "paint_superstructure", 0.4)
DECK = Finish((0.17, 0.16, 0.14), "wood_composite", 0.7)
WALL_UV = "wall_m"
GRIME = "grime"


def add_buildings(
    name: str,
    footprints: Sequence[Footprint],
    style: Style,
    heat: Heat | None,
    rng: np.random.Generator,
) -> bpy.types.Object:
    """Every structure of `footprints`, in one object.

    Args:
        name: The object's.
        footprints: Where each stands.
        style: What its houses look like.
        heat: The LWIR build's surroundings; None in EO.
        rng: Its draws: each one's roof, finish and grime.
    """
    finishes = TOWN[style]
    slots = [(f, True) for f in finishes]
    slots += [(f, False) for f in (*ROOFS, SHED, TOWER, DECK)]
    slot_of = {slot: i for i, slot in enumerate(slots)}
    parts, materials, grime = [], [], []
    for footprint in footprints:
        faces = raised(footprint, rng)
        house = finishes[rng.integers(len(finishes))], True
        roof = ROOFS[rng.integers(len(ROOFS))], False
        plain = {"shed": SHED, "tower": TOWER, "pier": DECK}.get(footprint.kind)
        wall = house if plain is None else (plain, False)
        roof = (DECK, False) if footprint.kind == "pier" else roof
        materials += [slot_of[roof if f.part is Part.ROOF else wall] for f in faces]
        grime += [rng.random()] * len(faces)
        parts += faces
    mesh = _joined(name, [f.corners_m for f in parts])
    uv = mesh.uv_layers.new(name=WALL_UV)
    uv.data.foreach_set("uv", np.concatenate([f.wall_m for f in parts]).ravel())
    mesh.attributes.new(GRIME, "FLOAT", "FACE").data.foreach_set("value", grime)
    for finish, windowed in slots:
        mesh.materials.append(_material(finish, heat, windowed))
    mesh.polygons.foreach_set("material_index", np.array(materials, np.int32))
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def _joined(name: str, faces: Sequence[np.ndarray]) -> bpy.types.Mesh:
    """A mesh of `faces`, each its corners (N, 3), sharing none."""
    corners = np.concatenate(faces)
    sides = np.array([len(face) for face in faces])
    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(len(corners))
    mesh.vertices.foreach_set("co", corners.ravel())
    mesh.loops.add(len(corners))
    mesh.loops.foreach_set("vertex_index", np.arange(len(corners), dtype=np.int32))
    mesh.polygons.add(len(faces))
    starts = np.cumsum(sides) - sides
    mesh.polygons.foreach_set("loop_start", starts.astype(np.int32))
    mesh.update(calc_edges=True)
    return mesh


def _material(finish: Finish, heat: Heat | None, windowed: bool) -> bpy.types.Material:
    material = bpy.data.materials.new("building")
    tree = material.node_tree
    tree.nodes.clear()
    own = attribute(tree, GRIME).outputs["Factor"]
    skin = surface(tree, finish, heat, own)
    if windowed:
        skin = mix_shader(tree, _windows(tree), skin, surface(tree, PANE, heat, own))
    node(tree, "ShaderNodeOutputMaterial", {"Surface": skin})
    return material


def _windows(tree: bpy.types.NodeTree) -> bpy.types.NodeSocket:
    """1 in a window, one row to a storey, from the ground floor up."""
    place = node(tree, "ShaderNodeUVMap", uv_map=WALL_UV).outputs["UV"]
    along, up, _ = separate(tree, place)
    wide, tall = WINDOW_M
    pier = (WINDOW_SPACING_M - wide) / 2
    column = Num(tree, along) / WINDOW_SPACING_M
    storey = Num(tree, up) / STOREY_M
    across, height = column.op("FRACT"), storey.op("FRACT")
    inside = (
        across.op("GREATER_THAN", pier / WINDOW_SPACING_M)
        * across.op("LESS_THAN", (pier + wide) / WINDOW_SPACING_M)
        * height.op("GREATER_THAN", SILL_M / STOREY_M)
        * height.op("LESS_THAN", (SILL_M + tall) / STOREY_M)
    )
    return (inside * Num(tree, up).op("GREATER_THAN", 0.0)).socket
