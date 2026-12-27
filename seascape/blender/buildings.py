"""A town's buildings as one mesh, and what their walls, windows and roofs look like."""

import math
from collections.abc import Sequence
from dataclasses import replace
from typing import NamedTuple

import bmesh
import bpy
import numpy as np

from seascape.blender.blend import (
    Num,
    Operand,
    attribute,
    clamped,
    combine,
    mix_shader,
    node,
    separate,
    spread,
    vector,
)
from seascape.blender.heat import Heat, emission, reflecting, water
from seascape.blender.land_heat import ranged
from seascape.blender.rigs import View, boxes_framed
from seascape.physics import lwir, thermal
from seascape.physics.buildings import (
    ASHLAR_M,
    ASHLAR_SHADE,
    BAR_EVERY_M,
    BAR_M,
    HANDRAIL_M,
    MANNERS,
    RAIL_M,
    SPIRE_M,
    Faces,
    Footprint,
    Part,
    Rgb,
    Style,
    beside,
    block,
    grow,
)

WALLS: dict[Style, thermal.Zone] = {
    "british": thermal.BRICK,
    "nordic": thermal.TIMBER,
    "norwegian": thermal.TIMBER,
    "breton": thermal.BRICK,
    "portuguese": thermal.BRICK,
}
SKINS: dict[Part, thermal.Zone] = {
    Part.QUAY: thermal.ROCK,
    Part.MASONRY: thermal.ROCK,
    Part.RAIL: thermal.ZONES["paint_hull"],
    Part.IRON: thermal.ZONES["paint_hull"],
}
# Judgement: between a round tower's 15 degrees a side and a ledge's 90.
ROUND_RAD = math.radians(40.0)
RGB, GLAZED, SHOPS, BAYS, WEAR = "rgb", "glazed", "shops", "bays", "wear"
# Judgement: what dirt leaves of a colour, and what shows where paint has come off, on
# damp walls and on old roofs.
SOOT = (0.4, 0.36, 0.3)
BARE = (0.24, 0.22, 0.19)
ALGAE = (0.12, 0.115, 0.085)
MOSS = (0.1, 0.1, 0.06)
# Judgement: rust, and the chalk that sun and salt make of old paint.
RUST, SALT = (0.12, 0.05, 0.022), (0.2, 0.19, 0.18)
# Judgement: what the tide leaves on a wall, from its top down.
STAIN, SLIME, WEED = (0.11, 0.1, 0.08), (0.09, 0.1, 0.045), (0.035, 0.035, 0.015)
# Judgement: a balcony or eaves further than this shades no wall.
SHADE_M = 4.0
# Judgement: twice the most a pane's unit normal shifts per axis, so no two mirror one
# spot.
LEAN = 0.05
# Judgement: the share of windows that stand open.
OPEN_SHARE = 0.015


class _Window(NamedTuple):
    """Where on its wall a point falls, as masks, in storeys `above` the floor and in
    metres `below_m` the top; draws from 0 to 1 of its bay, and of
    its house; and its pane's normal.
    """

    pane: Num
    frame: Num
    surround: Num
    blind: Num
    reveal: Num
    drip: Num
    above: Num
    below_m: Num
    cloth: Num
    room: Num
    house: Num
    lean: bpy.types.NodeSocket


def add_buildings(
    name: str,
    footprints: Sequence[Footprint],
    style: Style,
    heat: Heat | None,
    rng: np.random.Generator,
    views: Sequence[View] | None = None,
    wall: thermal.Zone | None = None,
) -> bpy.types.Object:
    """Every structure of `footprints`, in one object.

    Args:
        name: The object's.
        footprints: Where each stands.
        style: How its region builds.
        heat: The LWIR build's surroundings; None in EO.
        rng: Spawns a stream for each, so drawing one plain changes no other.
        views: Draw plain blocks outside these; None draws every building whole.
        wall: What the walls are of; None takes the region's.
    """
    faces = Faces()
    plain = np.zeros(len(footprints), dtype=bool)
    if views is not None and footprints:
        plain = ~_seen(footprints, views)
    near = beside(footprints, ~plain)
    streams = rng.spawn(len(footprints))
    rings = [footprint.outline_m for footprint in footprints]
    for i, (footprint, own) in enumerate(zip(footprints, streams, strict=True)):
        if plain[i]:
            block(faces, footprint)
        else:
            grow(faces, footprint, style, own, [rings[k] for k in near[i]])
    return raised(name, faces, style, heat, wall)


def raised(
    name: str,
    faces: Faces,
    style: Style,
    heat: Heat | None,
    wall: thermal.Zone | None = None,
    rounded: bool = False,
) -> bpy.types.Object:
    """`faces` as one object, in the band's materials; where `rounded`, sides that turn
    under `ROUND_RAD` shade as one curve.
    """
    mesh = _mesh(name, faces)
    if rounded:
        _round(mesh)
    for part in Part:
        skin = SKINS.get(part, wall or WALLS[style])
        mesh.materials.append(_skin(part, skin, MANNERS[style].surround, heat))
    made = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(made)
    return made


def _seen(footprints: Sequence[Footprint], views: Sequence[View]) -> np.ndarray:
    """Which stand between the sides of any view's frame, (N,)."""
    low = np.array([(*f.outline_m.min(0), f.foot_m) for f in footprints])
    high = np.array([(*f.outline_m.max(0), _top_m(f)) for f in footprints])
    # Judgement: no balcony or eaves stand 8 m out.
    low -= np.array([8.0, 8.0, 0.0])
    high += np.array([8.0, 8.0, 0.0])
    seen = [boxes_framed(view, low, high) for view in views]
    return np.any(seen, axis=0)


def _top_m(footprint: Footprint) -> float:
    """The most any part of it stands up to in world."""
    towers_m = [tower.height_m or 0.0 for tower in footprint.towers]
    return footprint.ground_m + max([footprint.height_m + SPIRE_M, *towers_m])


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
    for key, values in ((SHOPS, looks[:, 2]), (WEAR, np.array(faces.wear, "f4"))):
        made = mesh.attributes.new(key, "FLOAT", "FACE")
        made.data.foreach_set("value", values)
    made = mesh.attributes.new(BAYS, "FLOAT_VECTOR", "CORNER")
    made.data.foreach_set("vector", bays.ravel())
    mesh.update(calc_edges=True)
    return mesh


def _round(mesh: bpy.types.Mesh) -> None:
    drawn = bmesh.new()
    drawn.from_mesh(mesh)
    bmesh.ops.remove_doubles(drawn, verts=drawn.verts, dist=1e-3)
    drawn.to_mesh(mesh)
    drawn.free()
    mesh.shade_smooth()
    mesh.set_sharp_from_angle(angle=ROUND_RAD)


def _skin(
    part: Part, wall: thermal.Zone, surround: Rgb | None, heat: Heat | None
) -> bpy.types.Material:
    material = bpy.data.materials.new(f"building_{part.name.lower()}")
    tree = material.node_tree
    tree.nodes.clear()
    rgb = attribute(tree, RGB).outputs["Color"]
    window = _window(tree) if part is Part.WALL else None
    if window and surround:
        rgb = _mixed(tree, window.surround, rgb, surround)
    damp = None
    moss = None
    colour = _aged(tree, part, wall, rgb, window)
    if part is Part.ROOF:
        colour, moss = _mossy(tree, colour)
    if part is Part.QUAY:
        colour, damp = _tidal(tree, colour)
    if part is Part.MASONRY:
        colour = _coursed(tree, colour)
    if heat is None:
        skin = _painted(tree, colour, window)
    else:
        skin = _radiating(tree, part, wall, colour, window, moss, heat)
        if damp is not None:
            skin = mix_shader(tree, damp.socket, skin, water(tree, heat))
    if part is Part.RAIL:
        clear = node(tree, "ShaderNodeBsdfTransparent").outputs["BSDF"]
        skin = mix_shader(tree, _barred(tree).socket, clear, skin)
    node(tree, "ShaderNodeOutputMaterial", {"Surface": skin})
    return material


def _barred(tree: bpy.types.NodeTree) -> Num:
    """1 on a rail's bars, foot and handrail, and 0 between them."""
    bay = attribute(tree, BAYS).outputs["Vector"]
    along, up, _ = (Num(tree, s) for s in separate(tree, bay))
    bars = (along / BAR_EVERY_M).op("FRACT").op("LESS_THAN", BAR_M / BAR_EVERY_M)
    ends = (up - RAIL_M / 2).op("ABSOLUTE").op("GREATER_THAN", RAIL_M / 2 - HANDRAIL_M)
    return bars.op("MAXIMUM", ends)


def _aged(
    tree: bpy.types.NodeTree,
    part: Part,
    wall: thermal.Zone,
    rgb: bpy.types.NodeSocket,
    window: _Window | None,
) -> bpy.types.NodeSocket:
    """The colour that weather leaves of `rgb`, on some buildings more than on others.
    Rain draws dirt down a wall, so its noise is fine across and long down.

    Judgement: every share and size here is set by hand to what tells an old harbour
    front from a new one some hundreds of metres off.
    """
    worn = Num(tree, attribute(tree, WEAR).outputs["Factor"])
    at = tree.nodes.new("ShaderNodeNewGeometry").outputs["Position"]
    faded = _noise(tree, at, 0.12)
    tone = 1.0 - faded * worn * 0.5
    colour = vector(tree, "SCALE", rgb, tone)
    blotches = _noise(tree, at, 0.45)
    if part in (Part.ROOF, Part.DECK):
        return _mixed(tree, blotches * worn * 0.9, colour, _sooty(tree, rgb))
    x, y, z = separate(tree, at)
    runs = _noise(tree, combine(tree, x, y, (Num(tree, z) * 0.08).socket), 0.6)
    if part is Part.IRON:
        return _rusty(tree, at, worn, _mixed(tree, runs * worn * 0.4, colour, SALT))
    if window is None:
        drips = _over(tree, _streaks(tree, at), 1.0 - worn * 0.75)
        dirt = Num(tree, clamped(tree, runs * worn * 0.9 + drips * 0.35))
        return _mixed(tree, dirt, colour, _sooty(tree, rgb))
    under_eaves = (1.0 - window.below_m / 5.0).op("MAXIMUM", 0.0)
    foot = Num(tree, clamped(tree, 1.0 - window.above * 0.8))
    wet = foot * 0.45 + blotches * 0.25
    peeled = _over(tree, _noise(tree, at, 1.8), 1.0 - worn * wet)
    if wall is thermal.BRICK:
        peeled = peeled * _rendered(tree, rgb)
    colour = _mixed(tree, peeled * 0.8, colour, BARE)
    dirt = runs * runs * (under_eaves * 0.7 + 0.7) + window.drip
    dirt = Num(tree, clamped(tree, dirt * worn * 1.2))
    colour = _mixed(tree, dirt, colour, _sooty(tree, rgb))
    damp = _over(tree, blotches - window.above * 1.4, 0.0) * worn * 0.9
    return _mixed(tree, damp, colour, ALGAE)


def _rusty(
    tree: bpy.types.NodeTree,
    at: bpy.types.NodeSocket,
    worn: Num,
    colour: bpy.types.NodeSocket,
) -> bpy.types.NodeSocket:
    """Painted iron's `colour` with rust that runs down it in patches, and weed where
    the sea wets it.

    Judgement: every share and size here is set by hand, against photographs of moored
    ships.
    """
    up_m = Num(tree, separate(tree, at)[2])
    over = _streaks(tree, at) + _noise(tree, at, 9.0) * 0.12 + worn * 0.65 - 1.06
    rusted = Num(tree, clamped(tree, over * 3.5))
    colour = _mixed(tree, rusted * 0.75, colour, RUST)
    frayed_m = up_m - _noise(tree, at, 0.8) * 0.6 - _noise(tree, at, 4.0) * 0.3
    weedy = 1.0 - _over(tree, frayed_m, 0.0)
    return _mixed(tree, weedy * worn, colour, SLIME)


def _streaks(tree: bpy.types.NodeTree, at: bpy.types.NodeSocket) -> Num:
    """What runs down a wall in thin lines, more in some places than in others."""
    x, y, z = separate(tree, at)
    along = combine(tree, x, y, (Num(tree, z) * 0.08).socket)
    lines = _noise(tree, along, 3.0) * 0.65 + _noise(tree, along, 11.0) * 0.35
    return lines * (_noise(tree, at, 0.25) * 0.8 + 0.4)


def _rendered(tree: bpy.types.NodeTree, rgb: bpy.types.NodeSocket) -> Num:
    """1 where a brick house is rendered or painted pale, 0 where its bricks show.

    Judgement: bricks reflect at least 1.6 times as much red as blue.
    """
    red, _, blue = separate(tree, rgb)
    return Num(tree, red).op("LESS_THAN", Num(tree, blue) * 1.6)


def _mossy(
    tree: bpy.types.NodeTree, colour: bpy.types.NodeSocket
) -> tuple[bpy.types.NodeSocket, Num]:
    """A pitched roof's `colour`, each tile a little its own, with moss tile by tile,
    thickest down by the gutter, where a roof stays wet longest; and how much moss.

    Judgement: a tile's size, and how much moss grows, are by hand.
    """
    worn = Num(tree, attribute(tree, WEAR).outputs["Factor"])
    here = tree.nodes.new("ShaderNodeNewGeometry")
    at, normal = here.outputs["Position"], here.outputs["Normal"]
    level = vector(tree, "CROSS_PRODUCT", normal, (0.0, 0.0, 1.0))
    steep = Num(tree, vector(tree, "LENGTH", level))
    ridge = vector(tree, "NORMALIZE", level)
    along_m = Num(tree, vector(tree, "DOT_PRODUCT", at, ridge))
    bay = attribute(tree, BAYS).outputs["Vector"]
    below_m = Num(tree, separate(tree, bay)[2])
    pitched = below_m.op("GREATER_THAN", 1e-3)
    course = (below_m / steep / 0.3).op("FLOOR")
    tile = (along_m / 0.3 + course * 0.5).op("FLOOR")
    drawn = _draws(tree, course, tile, course * 0.37)
    shade, grows, _ = (Num(tree, s) for s in separate(tree, drawn))
    colour = vector(tree, "SCALE", colour, 1.0 - shade * pitched * 0.25)
    low = (below_m / 5.0).op("MINIMUM", 1.0)
    patch = _noise(tree, at, 0.5) * _noise(tree, at, 0.14)
    share = patch * worn * (low * 1.7 + 0.1)
    mossed = _over(tree, share, grows) * pitched * 0.75
    return _mixed(tree, mossed, colour, MOSS), mossed


def _coursed(
    tree: bpy.types.NodeTree, colour: bpy.types.NodeSocket
) -> bpy.types.NodeSocket:
    """`colour` with each block of stone a little its own."""
    wide_m, tall_m = ASHLAR_M
    here = tree.nodes.new("ShaderNodeNewGeometry")
    at, normal = here.outputs["Position"], here.outputs["Normal"]
    ahead = vector(tree, "CROSS_PRODUCT", (0.0, 0.0, 1.0), normal)
    along_m = Num(tree, vector(tree, "DOT_PRODUCT", at, ahead))
    course = (Num(tree, separate(tree, at)[2]) / tall_m).op("FLOOR")
    block = (along_m / wide_m + course * 0.5).op("FLOOR")
    drawn = Num(tree, separate(tree, _draws(tree, course, block, course * 0.37))[0])
    return vector(tree, "SCALE", colour, 1.0 - drawn * ASHLAR_SHADE)


def _tidal(
    tree: bpy.types.NodeTree, colour: bpy.types.NodeSocket
) -> tuple[bpy.types.NodeSocket, Num]:
    """`colour` with what the tide leaves: weed to near its high water, a green edge and
    a dark stain over that; and how wet the wall still is.

    Judgement: the bands' heights and how they fray are set by hand.
    """
    bay = attribute(tree, BAYS).outputs["Vector"]
    over_m = Num(tree, separate(tree, bay)[1])
    at = tree.nodes.new("ShaderNodeNewGeometry").outputs["Position"]
    over_m = over_m + _noise(tree, at, 0.35) * 0.5 + _noise(tree, at, 1.6) * 0.25
    stained = 1.0 - _over(tree, over_m * 0.4, 0.1)
    colour = _mixed(tree, stained * 0.45, colour, STAIN)
    green = 1.0 - _over(tree, over_m, -0.5)
    colour = _mixed(tree, green * 0.6, colour, SLIME)
    weedy = 1.0 - _over(tree, over_m, -0.9)
    return _mixed(tree, weedy * 0.75, colour, WEED), weedy


def _sooty(tree: bpy.types.NodeTree, rgb: bpy.types.NodeSocket) -> bpy.types.NodeSocket:
    return vector(tree, "MULTIPLY", rgb, SOOT)


def _over(tree: bpy.types.NodeTree, x: Num, edge: Operand) -> Num:
    """0 up to `edge`, and 1 from a soft step past it."""
    return Num(tree, clamped(tree, (x - edge) * 6.0))


def _noise(tree: bpy.types.NodeTree, at: bpy.types.NodeSocket, per_m: float) -> Num:
    """From 0 to 1."""
    made = node(
        tree, "ShaderNodeTexNoise", {"Vector": at, "Scale": per_m, "Detail": 3.0}
    )
    return Num(tree, spread(tree, made.outputs["Factor"]))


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
    u, v, below_m = (Num(tree, s) for s in separate(tree, bay))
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
    on_frame = rim.op("LESS_THAN", 0.028).op("MAXIMUM", mullion)
    # Judgement: stone about 15 cm wide, on seven houses in ten.
    round_it = rim.op("GREATER_THAN", -0.05) * (1.0 - opening) * has_any
    round_it = round_it * upstairs * house.op("LESS_THAN", 0.7)
    drawn_down = (first - 0.5).op("MAXIMUM", 0.0) * 1.7
    blind = (head - up).op("LESS_THAN", tall * drawn_down) * upstairs
    under = sill - up
    drip = _between(across, wide * 0.36, wide * 0.6) * _between(under, 0.0, 0.33)
    return _Window(
        pane=opening * (1.0 - on_frame),
        frame=opening * on_frame,
        surround=round_it,
        blind=blind,
        reveal=((head - up) * 7.0).op("MINIMUM", 1.0).op("MAXIMUM", 0.3),
        drip=drip * (1.0 - under * 3.0) * has_any,
        above=v,
        below_m=below_m,
        cloth=second,
        room=third,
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
    colour: bpy.types.NodeSocket,
    window: _Window | None,
) -> bpy.types.NodeSocket:
    """The skin in EO: matte, but for the panes, which show a dim room, a curtain or a
    blind behind what they mirror.
    """
    if window is None:
        return node(tree, "ShaderNodeBsdfDiffuse", {"Color": colour}).outputs["BSDF"]
    # Judgement: white frames on most houses, dark on the rest.
    dark = window.house.op("GREATER_THAN", 0.75)
    frame = _mixed(tree, dark, (0.5, 0.49, 0.46), (0.1, 0.09, 0.08))
    colour = _mixed(tree, window.frame, colour, frame)
    matte = node(tree, "ShaderNodeBsdfDiffuse", {"Color": colour}).outputs["BSDF"]
    # Judgement: from an unlit room to a pale curtain, and white to beige blinds.
    room = _mixed(
        tree, window.room * window.room, (0.012, 0.014, 0.016), (0.13, 0.115, 0.095)
    )
    cloth = _mixed(tree, window.cloth, (0.5, 0.48, 0.43), (0.27, 0.25, 0.22))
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
    wall: thermal.Zone,
    colour: bpy.types.NodeSocket,
    window: _Window | None,
    moss: Num | None,
    heat: Heat,
) -> bpy.types.NodeSocket:
    """The skin in LWIR. A face absorbs the sun it doesn't reflect, so a pale wall runs
    cooler than a dark one, and a red one than a grey as dark. Moss spends some of that
    on vapour.

    Judgement: but for red, the visible reflectance stands for the whole sun's.
    """
    sheet = part in (Part.ROOF, Part.DECK)
    zone = wall
    if sheet:
        zone = thermal.TILE if part is Part.ROOF else thermal.ZONES["deck"]
    low, high = thermal.PAINT_ABSORPTANCE
    zone = replace(zone, absorptance_range=(low, high))
    pale = Num(tree, node(tree, "ShaderNodeRGBToBW", {"Color": colour}).outputs["Val"])
    red, green, _ = (Num(tree, s) for s in separate(tree, colour))
    pale = pale + (red - green).op("MAXIMUM", 0.0) * thermal.RED_GAIN
    taken = 1.0 - pale
    if moss is not None:
        taken = taken * (1.0 - moss * thermal.MOSS_VAPOUR)
    share = clamped(tree, (taken - low) / (high - low))
    normal = tree.nodes.new("ShaderNodeNewGeometry").outputs["Normal"]
    lit = 1.0 if sheet else _lit(tree, heat)
    glow = ranged(tree, zone, heat, f"building_{part.name}", normal, lit, share)
    skin = reflecting(tree, glow, zone.emissivity, None)
    if window is None:
        return skin
    glass = thermal.DOUBLE_GLAZING
    shining = emission(tree, glass, heat, "building_pane", lit=lit)
    pane = reflecting(tree, shining, glass.emissivity, "glass", window.lean)
    indoors = lwir.band_radiance(heat.env.interior_k("cabin"))
    room = node(tree, "ShaderNodeEmission", {"Strength": indoors})
    stands_open = window.room.op("LESS_THAN", OPEN_SHARE)
    pane = mix_shader(tree, stands_open.socket, pane, room.outputs["Emission"])
    return mix_shader(tree, window.pane.socket, skin, pane)


def _lit(tree: bpy.types.NodeTree, heat: Heat) -> Num:
    """1 where a wall sees the sun, 0 in the shadow of the eaves or a balcony."""
    ray = {
        "Position": tree.nodes.new("ShaderNodeNewGeometry").outputs["Position"],
        "Direction": combine(tree, *(heat.sun or (0.0, 0.0, 1.0))),
        "Length": SHADE_M,
    }
    hit = node(tree, "ShaderNodeRaycast", ray).outputs["Is Hit"]
    return 1.0 - Num(tree, hit)
