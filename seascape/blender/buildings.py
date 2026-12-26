"""A town's buildings as one mesh, and what their walls, windows and roofs look like."""

from collections.abc import Sequence
from dataclasses import replace
from typing import NamedTuple

import bpy
import numpy as np

from seascape.blender.blend import (
    Num,
    Operand,
    attribute,
    combine,
    mix_shader,
    node,
    separate,
    vector,
)
from seascape.blender.heat import Heat, emission, reflecting
from seascape.blender.land_heat import open_sky
from seascape.blender.rigs import View, framed
from seascape.physics import lwir, thermal
from seascape.physics.buildings import Faces, Footprint, Part, Style, grow

RGB, GLAZED, SHOPS, BAYS = "rgb", "glazed", "shops", "bays"
# Judgement: how dirty each part gets at most.
GRIME = {Part.WALL: 0.4, Part.TRIM: 0.25, Part.ROOF: 0.7, Part.DECK: 0.7}
SOOT = (0.42, 0.38, 0.33)
# Judgement: a balcony or eaves further than this shades no wall.
SHADE_M = 4.0
# Judgement: how far a pane leans out of its wall's plane, so no two mirror one spot.
LEAN = 0.05
# Judgement: one window in this many stands open.
OPEN_SHARE = 0.015
# Double glazing, 1.2 to 3.7 W m^-2 K^-1 by type, 2.8 its worked example
# (https://www.designingbuildings.co.uk/wiki/U-values), without the 0.04 m^2 K W^-1 of
# outer film that ISO 6946 counts in it and the balance adds itself.
_U_DOUBLE_W_M2K = 1.0 / (1.0 / 2.8 - 0.04)
PANE = replace(thermal.ZONES["glass"], u_w_m2k=_U_DOUBLE_W_M2K)


class _Window(NamedTuple):
    """Where on its wall a point falls, each a mask from 0 to 1, and its bay's draws."""

    pane: Num
    frame: Num
    blind: Num
    reveal: Num
    drip: Num
    draws: tuple[Num, Num, Num]
    house: Num
    lean: bpy.types.NodeSocket


def add_buildings(
    name: str,
    footprints: Sequence[Footprint],
    style: Style,
    heat: Heat | None,
    rng: np.random.Generator,
    views: Sequence[View] | None = None,
) -> bpy.types.Object:
    """Every structure of `footprints`, in one object.

    Args:
        name: The object's.
        footprints: Where each stands.
        style: How its region builds.
        heat: The LWIR build's surroundings; None in EO.
        rng: Each one grows from a stream of its own spawned from it, so drawing one
            plain changes no other.
        views: Draw plain blocks outside these; None draws every building whole.
    """
    faces = Faces()
    plain = np.zeros(len(footprints), dtype=bool)
    if views is not None:
        plain = ~_seen(footprints, views)
    streams = rng.spawn(len(footprints))
    for footprint, own, bare in zip(footprints, streams, plain, strict=True):
        grow(faces, footprint, style, own, plain=bool(bare))
    mesh = _mesh(name, faces)
    for part in Part:
        mesh.materials.append(_skin(part, heat))
    made = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(made)
    return made


def _seen(footprints: Sequence[Footprint], views: Sequence[View]) -> np.ndarray:
    """Which stand between the sides of any view's frame, (N,)."""
    low, high = (
        np.array([end(f.outline_m, axis=0) for f in footprints]).reshape(-1, 2)
        for end in (np.min, np.max)
    )
    # Judgement: a balcony, eaves or chimney stands out no more than this.
    low, high = low - 2.0, high + 2.0
    up = np.zeros(len(low))
    diagonals = (
        (np.c_[low, up], np.c_[high, up]),
        (np.c_[low[:, 0], high[:, 1], up], np.c_[high[:, 0], low[:, 1], up]),
    )
    seen = [framed(view, *ends) for view in views for ends in diagonals]
    return np.any(seen, axis=0)


def _mesh(name: str, faces: Faces) -> bpy.types.Mesh:
    corners = np.array(faces.corners, np.float32).reshape(-1, 3)
    sizes = np.array(faces.sizes, np.int32)
    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(len(corners))
    mesh.vertices.foreach_set("co", corners.ravel())
    mesh.loops.add(len(corners))
    mesh.loops.foreach_set("vertex_index", np.arange(len(corners), dtype=np.int32))
    mesh.polygons.add(len(sizes))
    mesh.polygons.foreach_set("loop_start", np.cumsum(sizes) - sizes)
    mesh.polygons.foreach_set("material_index", np.array(faces.parts, np.int32))
    bays = np.array(faces.bays, np.float32)
    looks = np.array(faces.facades, np.float32).reshape(-1, 4)
    colours = np.array(faces.colours, np.float32)
    for key, values in ((RGB, colours), (GLAZED, looks[:, [0, 1, 3]])):
        made = mesh.attributes.new(key, "FLOAT_VECTOR", "FACE")
        made.data.foreach_set("vector", values.ravel())
    shops = mesh.attributes.new(SHOPS, "FLOAT", "FACE")
    shops.data.foreach_set("value", looks[:, 2])
    made = mesh.attributes.new(BAYS, "FLOAT_VECTOR", "POINT")
    made.data.foreach_set("vector", np.c_[bays, np.zeros(len(bays), "f4")].ravel())
    mesh.update(calc_edges=True)
    return mesh


def _skin(part: Part, heat: Heat | None) -> bpy.types.Material:
    material = bpy.data.materials.new(f"building_{part.name.lower()}")
    tree = material.node_tree
    tree.nodes.clear()
    rgb = attribute(tree, RGB).outputs["Color"]
    window = _window(tree) if part is Part.WALL else None
    dirt = _dirt(tree, part)
    if window is not None:
        dirt = (dirt + window.drip * 0.3).op("MINIMUM", 1.0)
    if heat is None:
        skin = _painted(tree, rgb, dirt, window)
    else:
        skin = _radiating(tree, part, rgb, dirt, window, heat)
    node(tree, "ShaderNodeOutputMaterial", {"Surface": skin})
    return material


def _dirt(tree: bpy.types.NodeTree, part: Part) -> Num:
    """How dirty a point is, 0 to 1. Rain draws dirt down a wall, so its noise is fine
    across and long down.
    """
    at = tree.nodes.new("ShaderNodeNewGeometry").outputs["Position"]
    if part in (Part.ROOF, Part.DECK):
        return _noise(tree, at, 0.25) * GRIME[part]
    x, y, z = separate(tree, at)
    streaks = _noise(tree, combine(tree, x, y, (Num(tree, z) * 0.07).socket), 0.9)
    patches = _noise(tree, at, 0.06)
    dirt = streaks * 0.7 + patches * 0.6 - 0.35
    return dirt.op("MAXIMUM", 0.0).op("MINIMUM", 1.0) * GRIME[part]


def _noise(tree: bpy.types.NodeTree, at: bpy.types.NodeSocket, per_m: float) -> Num:
    made = node(
        tree, "ShaderNodeTexNoise", {"Vector": at, "Scale": per_m, "Detail": 3.0}
    )
    return Num(tree, made.outputs["Factor"])


def _draws(tree: bpy.types.NodeTree, *seeds: Num) -> bpy.types.NodeSocket:
    """Three draws from 0 to 1 that change with any of three `seeds`."""
    at = combine(tree, *(seed.socket for seed in seeds))
    made = node(tree, "ShaderNodeTexWhiteNoise", {"Vector": at}, noise_dimensions="3D")
    return made.outputs["Color"]


def _between(x: Num, low: Operand, high: Operand) -> Num:
    return x.op("GREATER_THAN", low) * x.op("LESS_THAN", high)


def _window(tree: bpy.types.NodeTree) -> _Window:
    """The windows of a wall, one in each bay of each storey.

    Judgement: every share here is of a bay about 3 m wide and a storey about 3 m tall,
    set by hand to the frames and blinds of a common sash or casement.
    """
    bay = attribute(tree, BAYS).outputs["Vector"]
    u, v, _ = (Num(tree, s) for s in separate(tree, bay))
    glazed = separate(tree, attribute(tree, GLAZED).outputs["Vector"])
    wide, tall, house = (Num(tree, s) for s in glazed)
    shops = Num(tree, attribute(tree, SHOPS).outputs["Factor"])
    column, floor = u.op("FLOOR"), v.op("FLOOR")
    across, up = (u - column - 0.5).op("ABSOLUTE"), v - floor
    drawn = _draws(tree, column + house * 911.0, floor + house * 577.0, house * 131.0)
    first, second, third = (Num(tree, s) for s in separate(tree, drawn))
    stair = _draws(tree, column + house * 313.0, house * 71.0, house)
    narrow = Num(tree, separate(tree, stair)[0]).op("LESS_THAN", 0.16)
    street = _between(v, 0.0, 1.0) * shops
    upstairs = 1.0 - street
    has_any = wide.op("GREATER_THAN", 0.0)

    wide = wide * (1.0 - narrow * 0.45)
    wide = wide + street * (0.82 - wide)
    tall = tall + street * (0.68 - tall)
    sill = (0.93 - tall) * 0.62 * upstairs + street * 0.05
    head = sill + tall
    level = _between(up, sill, head) * has_any
    opening = across.op("LESS_THAN", wide * 0.5) * level
    rim = (wide * 0.5 - across).op("MINIMUM", up - sill).op("MINIMUM", head - up)
    mullion = across.op("LESS_THAN", 0.013) * (1.0 - narrow)
    framed = rim.op("LESS_THAN", 0.028).op("MAXIMUM", mullion)
    drawn_down = (first - 0.5).op("MAXIMUM", 0.0) * 1.7
    blind = (head - up).op("LESS_THAN", tall * drawn_down) * upstairs
    under = sill - up
    drip = _between(across, wide * 0.36, wide * 0.6) * _between(under, 0.0, 0.33)
    return _Window(
        pane=opening * (1.0 - framed),
        frame=opening * framed,
        blind=blind,
        reveal=((head - up) * 7.0).op("MINIMUM", 1.0).op("MAXIMUM", 0.3),
        drip=drip * (1.0 - under * 3.0) * has_any,
        draws=(first, second, third),
        house=house,
        lean=_leaning(tree, drawn),
    )


def _leaning(
    tree: bpy.types.NodeTree, drawn: bpy.types.NodeSocket
) -> bpy.types.NodeSocket:
    """The wall's normal, tilted a little by a pane's own draws."""
    normal = tree.nodes.new("ShaderNodeNewGeometry").outputs["Normal"]
    centred = vector(tree, "SUBTRACT", drawn, (0.5, 0.5, 0.5))
    off = vector(tree, "MULTIPLY", centred, (LEAN, LEAN, LEAN))
    return vector(tree, "NORMALIZE", vector(tree, "ADD", normal, off))


def _mixed(
    tree: bpy.types.NodeTree,
    share: Num,
    first: bpy.types.NodeSocket | tuple[float, float, float],
    second: bpy.types.NodeSocket | tuple[float, float, float],
) -> bpy.types.NodeSocket:
    """A colour `share` of the way from `first` to `second`."""
    made = node(
        tree,
        "ShaderNodeMix",
        {"Factor": share.socket, "A": first, "B": second},
        data_type="VECTOR",
    )
    return made.outputs["Result"]


def _painted(
    tree: bpy.types.NodeTree,
    rgb: bpy.types.NodeSocket,
    dirt: Num,
    window: _Window | None,
) -> bpy.types.NodeSocket:
    """The skin in EO: matte, but for the panes, which show a dim room, a curtain or a
    blind behind what they mirror.
    """
    colour = _mixed(tree, dirt, rgb, vector(tree, "MULTIPLY", rgb, SOOT))
    if window is None:
        return node(tree, "ShaderNodeBsdfDiffuse", {"Color": colour}).outputs["BSDF"]
    _, second, third = window.draws
    # Judgement: white frames on most houses, dark on the rest.
    dark = window.house.op("GREATER_THAN", 0.75)
    frame = _mixed(tree, dark, (0.5, 0.49, 0.46), (0.1, 0.09, 0.08))
    colour = _mixed(tree, window.frame, colour, frame)
    matte = node(tree, "ShaderNodeBsdfDiffuse", {"Color": colour}).outputs["BSDF"]
    # Judgement: from an unlit room to a pale curtain, and white to beige blinds.
    room = _mixed(tree, third * third, (0.012, 0.014, 0.016), (0.13, 0.115, 0.095))
    cloth = _mixed(tree, second, (0.5, 0.48, 0.43), (0.27, 0.25, 0.22))
    behind = _mixed(tree, window.blind, room, cloth)
    behind = _mixed(tree, window.reveal, (0.0, 0.0, 0.0), behind)
    pane = node(
        tree,
        "ShaderNodeBsdfPrincipled",
        {"Base Color": behind, "Roughness": 0.12, "Normal": window.lean},
    )
    return mix_shader(tree, window.pane.socket, matte, pane.outputs["BSDF"])


def _radiating(
    tree: bpy.types.NodeTree,
    part: Part,
    rgb: bpy.types.NodeSocket,
    dirt: Num,
    window: _Window | None,
    heat: Heat,
) -> bpy.types.NodeSocket:
    """The skin in LWIR. What a face doesn't reflect of the sun in EO warms it, so its
    absorptance is 1 less its reflectance: a pale wall runs cooler than a dark one.

    Limitation: the visible reflectance stands for the whole sun's.
    """
    sheet = part in (Part.ROOF, Part.DECK)
    zone = thermal.ZONES["deck"] if sheet else thermal.ROCK
    low, high = thermal.PAINT_ABSORPTANCE
    pale = Num(tree, node(tree, "ShaderNodeRGBToBW", {"Color": rgb}).outputs["Val"])
    absorbed = 1.0 - pale * (1.0 - dirt * 0.6)
    share = ((absorbed - low) / (high - low)).op("MAXIMUM", 0.0).op("MINIMUM", 1.0)
    lit = 1.0 if sheet else _lit(tree, heat)
    ends = (
        emission(
            tree,
            replace(zone, absorptance=a, absorptance_range=(low, high)),
            heat,
            f"building_{part.name}_{a}",
            lit=lit,
        )
        for a in (low, high)
    )
    glow = mix_shader(tree, share.socket, *ends)
    skin = reflecting(tree, glow, zone.emissivity, None)
    if window is None:
        return skin
    shining = emission(tree, PANE, heat, "building_pane", lit=lit)
    pane = reflecting(tree, shining, PANE.emissivity, "glass", window.lean)
    indoors = lwir.band_radiance(heat.env.interior_k("cabin"))
    room = node(tree, "ShaderNodeEmission", {"Strength": indoors})
    stands_open = window.draws[2].op("LESS_THAN", OPEN_SHARE)
    pane = mix_shader(tree, stands_open.socket, pane, room.outputs["Emission"])
    return mix_shader(tree, window.pane.socket, skin, pane)


def _lit(tree: bpy.types.NodeTree, heat: Heat) -> Num:
    """The share of its sun that a wall gets past the eaves and balconies over it: of
    the half sky about the sun, what it sees over what a bare wall would.
    """
    sunward = combine(tree, *(heat.sun or (0.0, 0.0, 1.0)))
    normal = tree.nodes.new("ShaderNodeNewGeometry").outputs["Normal"]
    facing = Num(tree, vector(tree, "DOT_PRODUCT", normal, sunward))
    bare = facing.op("MAXIMUM", 0.0).madd(0.5, 0.5)
    return Num(tree, open_sky(tree, sunward, SHADE_M)) / bare
