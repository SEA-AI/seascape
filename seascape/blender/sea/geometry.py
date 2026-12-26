"""The sea's grid, and the waves it draws: long ones displaced, the rest as normals."""

import math
from collections.abc import Callable, Mapping, Sequence

import bpy

from seascape.blender.blend import (
    Num,
    Operand,
    combine,
    feed,
    node,
    node_group,
    place,
    scalar,
    separate,
    vector,
)
from seascape.blender.rigs import View
from seascape.blender.sea.pixel import _footprint, _Pixel, _pixel_width
from seascape.config import Scenario, Sea
from seascape.physics.earth import earth_radius_m, horizon_m, sea_z_m
from seascape.physics.waves import Mesh, Wave, fade_axis

# A judgement: the shortest wave drawn as geometry. From a small boat's eye the ripples
# a frame shows are 0.5 to 4 m long, and only geometry hides one behind another.
DISPLACED_MIN_M = 0.5
# Judgement: the edge adaptive subdivision dices the sea to, in pixels' width. Memory
# grows as its inverse square: at 1 a narrow lens runs past 13 GB.
DICING_PX = 2.0
# Judgement: what a camera's `width_px^2 / fov / edge^2` may reach before its edges grow
# past `DICING_PX`. Micropolygons, and so memory, go as that number: edges that are a
# fixed angle put as many in each doubling of the range. This is just over the narrow
# Sentry lens's.
MESH_BUDGET = 2.7e6
# Judgement: the longest edge it dices to near the camera, an eighth of the shortest
# displaced wave, where a straight edge strays from a cosine by at most 1 - cos(pi / 8),
# 8 % of its amplitude.
DICED_EDGE_M = DISPLACED_MIN_M / 8
# Judgement: off-screen sea, behind and beside the camera, is diced this much coarser,
# as only reflections see it.
OFFSCREEN_DICING = 128.0


# Cells per side: enough for the tangent point to land on a face, not an accuracy
# knob. A cell's sagitta, width^2 / 8R, is far under a pixel at the horizon.
SEA_CELLS = 128

# Judgement: a margin on the horizon, or the grid's own edge becomes the horizon.
SEA_MARGIN = 1.5


def sea_reach_m(scenario: Scenario) -> float:
    """Half-width of the sea: a margin past the highest rig's horizon, plus the run
    `speed_mps * duration_s`, which a turn only shortens.
    """
    height_m = max(map(scenario.head_height_m, scenario.rigs))
    run_m = scenario.ownship.speed_mps * scenario.outputs.duration_s
    return SEA_MARGIN * horizon_m(height_m, scenario.sea.refraction_k) + run_m


def _diced_rad(view: View) -> float:
    """How far round a camera the sea is diced finely. Cycles coarsens what a pinhole
    leaves off-screen; a fisheye has no off-screen.
    """
    fisheye = view.mount.camera.lens.fisheye is not None
    return 2 * math.pi if fisheye else view.angle_x_rad


def mesh(views: Sequence[View], reach_m: float) -> Mesh:
    """The mesh the sea's longer waves move: as fine as `MESH_BUDGET` lets every camera
    have it.

    Args:
        views: The cameras' angles and pixels.
        reach_m: Half the grid's width, whose cells are halved down to the edge.
    """
    heaviest = max((_diced_rad(v) / v.pixel_rad**2 for v in views), default=0.0)
    cell_m = 2 * reach_m / SEA_CELLS
    return Mesh(
        shortest_m=DISPLACED_MIN_M,
        edge_px=max(DICING_PX, math.sqrt(heaviest / MESH_BUDGET)),
        edge_m=cell_m / 2 ** math.ceil(math.log2(cell_m / DICED_EDGE_M)),
    )


# Waves per lane-vector: a Vector Math node costs Cycles about what a Math node does.
LANES = 3

type Triple = tuple[Wave | None, ...]  # LANES long, None an empty lane


def _triples(field: tuple[Wave, ...]) -> list[Triple]:
    """`field` in consecutive threes, in field order, the last padded."""
    return [
        tuple(field[i : i + LANES]) + (None,) * (LANES - len(field[i : i + LANES]))
        for i in range(0, len(field), LANES)
    ]


def _total(
    tree: bpy.types.NodeTree, lanes: bpy.types.NodeSocket
) -> bpy.types.NodeSocket:
    return vector(tree, "DOT_PRODUCT", lanes, (1.0, 1.0, 1.0))


# What the pixel resolves: shared by every triple.
_FOOTPRINT = (("Along", "Vector"), ("Across Sq", "Float"), ("Stretch", "Float"))
# How each lane fades and calms.
_FADE = (
    ("Tx", "Vector"),
    ("Ty", "Vector"),
    ("Band", "Vector"),
    ("Half K Sq", "Vector"),
    ("Damped", "Vector"),
)
_SLOPE = (("Slope X", "Vector"), ("Slope Y", "Vector"))
_SUMS = (("Sum X", "Vector"), ("Sum Y", "Vector"), ("Sum Z", "Vector"))


def _fade(
    group: bpy.types.NodeTree, given: bpy.types.NodeOutputs, calm: bool
) -> bpy.types.NodeSocket:
    """How much of each lane the pixel draws, `waves.visibility` at its footprint
    along the wave, footprint^2 = across^2 + (along^2 - across^2) cos^2: sin(y) / y
    at y = footprint k / 2, held at 0 past pi; scaled by `Calm` in a `Damped` lane.

    cos^2 is `fade_axis`'s. A judgement: the wave fades at the band's RMS footprint,
    not by the band's mean visibility.

    Built alike in every group, so Cycles merges a triple's fade across them.
    """
    along_x, along_y, _ = separate(group, given["Along"])
    heading = vector(
        group,
        "MULTIPLY_ADD",
        given["Ty"],
        along_y,
        vector(group, "MULTIPLY", given["Tx"], along_x),
    )
    footprint_sq = vector(
        group,
        "MULTIPLY_ADD",
        vector(group, "MULTIPLY_ADD", heading, heading, given["Band"]),
        given["Stretch"],
        given["Across Sq"],
    )
    y = vector(
        group,
        "POWER",
        vector(group, "MULTIPLY", footprint_sq, given["Half K Sq"]),
        (0.5, 0.5, 0.5),
    )
    # An empty lane's y is 0, and Vector Math divides by 0 to 0.
    seen = vector(
        group,
        "DIVIDE",
        vector(group, "SINE", vector(group, "MINIMUM", y, (math.pi,) * 3)),
        y,
    )
    if calm:
        less = scalar(group, "SUBTRACT", given["Calm"], 1.0)
        scale = vector(group, "MULTIPLY_ADD", given["Damped"], less, (1.0, 1.0, 1.0))
        seen = vector(group, "MULTIPLY", seen, scale)
    return seen


def _wave_group(calm: bool) -> bpy.types.NodeTree:
    """Three waves, each as far as `_fade` says the pixel resolves it. Each adds its
    slope sin(phase) to `Sum X` and `Sum Y` and `Lift` cos(phase) to `Sum Z`, per lane:
    a downward acceleration in g when `Lift` is a k, a height when it is a.
    """
    name = "waves_calm" if calm else "waves"
    if name in bpy.data.node_groups:
        return bpy.data.node_groups[name]
    group, given, out = node_group(
        name,
        (
            ("Position", "Vector"),
            *_FOOTPRINT,
            ("Calm", "Float"),
            *_SUMS,
            ("Kx", "Vector"),
            ("Ky", "Vector"),
            ("W", "Vector"),
            ("Phase", "Vector"),
            *_FADE,
            *_SLOPE,
            ("Lift", "Vector"),
        ),
        _SUMS,
    )
    east, north, time_s = separate(group, given["Position"])
    phase = vector(
        group,
        "MULTIPLY_ADD",
        given["Kx"],
        east,
        vector(
            group,
            "MULTIPLY_ADD",
            given["Ky"],
            north,
            vector(group, "MULTIPLY_ADD", given["W"], time_s, given["Phase"]),
        ),
    )
    seen = _fade(group, given, calm)

    def shown(trig: str) -> bpy.types.NodeSocket:
        return vector(group, "MULTIPLY", vector(group, trig, phase), seen)

    sine = shown("SINE")
    # -d height / dx of a cos(phase) is a k_x sin(phase).
    for total, factor, wave in (
        ("Sum X", "Slope X", sine),
        ("Sum Y", "Slope Y", sine),
        ("Sum Z", "Lift", shown("COSINE")),
    ):
        group.links.new(
            vector(group, "MULTIPLY_ADD", wave, given[factor], given[total]),
            out[total],
        )
    return group


def _lanes(triple: Triple, value: Callable[[Wave], float]) -> tuple:
    return tuple(0.0 if wave is None else value(wave) for wave in triple)


def _set_triple(
    inputs: bpy.types.NodeInputs,
    triple: Triple,
    damped: frozenset[Wave],
    lift: Callable[[Wave], float],
) -> None:
    """Set the inputs of `_fade`, the phases that place three waves, and each wave's
    lift, split along its heading for the slopes. An empty lane has no amplitude, so
    whatever it fades adds 0.

    Args:
        inputs: A wave group node's inputs, set as constants.
        triple: The waves, one a lane; None leaves a lane empty.
        damped: The waves a slick calms.
        lift: What each wave adds up its lane: its amplitude for the surface, its
            slope for the normal.
    """
    axes = {w: fade_axis(w) for w in triple if w is not None}
    sets = {
        "Tx": _lanes(triple, lambda w: axes[w].tx),
        "Ty": _lanes(triple, lambda w: axes[w].ty),
        "Band": _lanes(triple, lambda w: axes[w].band),
        "Half K Sq": _lanes(triple, lambda w: (w.k_rad_m / 2) ** 2),
        "Damped": _lanes(triple, lambda w: float(w in damped)),
        "Kx": _lanes(triple, lambda w: w.k_east_rad_m),
        "Ky": _lanes(triple, lambda w: w.k_north_rad_m),
        "W": _lanes(triple, lambda w: -w.omega_rad_s),
        "Phase": _lanes(triple, lambda w: w.phase_rad),
        "Lift": _lanes(triple, lift),
        "Slope X": _lanes(triple, lambda w: lift(w) * math.sin(w.toward_rad)),
        "Slope Y": _lanes(triple, lambda w: lift(w) * math.cos(w.toward_rad)),
    }
    for name, value in sets.items():
        inputs[name].default_value = value


def _sums(
    tree: bpy.types.NodeTree,
    triples: list[Triple],
    given: Mapping[str, Operand],
    damped: frozenset[Wave],
    lift: Callable[[Wave], float],
    name: str,
) -> list[bpy.types.NodeOutputs]:
    """A wave group per triple, each adding to the last's sums: the running `_SUMS`.

    Args:
        tree: The tree the groups go in.
        triples: The waves, three a group.
        given: The groups' Position and footprint, and the Calm that scales the
            damped waves; without a Calm none is scaled.
        damped: The waves a slick calms.
        lift: As `_set_triple`'s.
        name: Names each group's node, with its place.
    """
    sums = []
    for i, triple in enumerate(triples):
        calmed = "Calm" in given and not damped.isdisjoint(triple)
        waves = tree.nodes.new("ShaderNodeGroup")
        waves.node_tree = _wave_group(calmed)
        waves.name = f"{name}_{i}"
        for of, socket in given.items():
            if of != "Calm" or calmed:
                feed(tree, waves.inputs[of], socket)
        if sums:
            for of, _ in _SUMS:
                feed(tree, waves.inputs[of], sums[-1][of])
        _set_triple(waves.inputs, triple, damped, lift)
        sums.append(waves.outputs)
    return sums


def _normal_group(
    triples: list[Triple], wind_triples: int, damped: frozenset[Wave]
) -> bpy.types.NodeTree:
    """The slope the pixel draws at `Position`, and the wind sea's downward
    acceleration in g. A group, as each node in a tree slows every edit to it.

    Args:
        triples: The waves, three a group, the wind sea's first.
        wind_triples: How many of the triples are the wind sea's.
        damped: The waves `Calm` scales.
    """
    group, given, out = node_group(
        "sea_waves",
        (("Position", "Vector"), *_FOOTPRINT, ("Calm", "Float")),
        (("Gradient", "Vector"), ("Acceleration", "Float")),
    )
    sockets = {name: given[name] for name in ("Position", *dict(_FOOTPRINT), "Calm")}
    sums = _sums(
        group, triples, sockets, damped, lambda w: w.amplitude_m * w.k_rad_m, "waves"
    )
    if wind_triples:
        wind_up = sums[wind_triples - 1]["Sum Z"]
        group.links.new(_total(group, wind_up), out["Acceleration"])
    if sums:
        gradient = combine(
            group, _total(group, sums[-1]["Sum X"]), _total(group, sums[-1]["Sum Y"])
        )
        group.links.new(gradient, out["Gradient"])
    return group


def _displacement(
    tree: bpy.types.NodeTree,
    tall: tuple[Wave, ...],
    mesh: Mesh,
    position: bpy.types.NodeSocket,
    calm: bpy.types.NodeSocket | None,
    damped: frozenset[Wave],
) -> bpy.types.NodeSocket:
    """The offset of a Gerstner surface from the flat sea: up a cos(phase), and -k_hat
    a sin(phase) along the sea (Gerstner 1802; Tessendorf 2001, eq. 29, with
    lambda = 1). Each wave fades as `Mesh.faded` does, by the mesh's edge and not by
    the length a footprint has along the view: at grazing views a pixel looks at the
    front of one wave, which hides the ones its footprint spans.

    Args:
        tree: The sea material's shader tree.
        tall: The waves drawn as geometry.
        mesh: Its edges set how short a wave they can carry.
        position: The flat sea's (east, north, time) the offset is taken at.
        calm: Scales the damped waves; None for no slick.
        damped: The waves a slick calms.
    """
    edge_m = (
        (Num(tree, _pixel_width(tree)) * mesh.edge_px).op("MAXIMUM", mesh.edge_m).socket
    )
    edge_m.node.name = "sea_mesh_edge"
    given = {
        "Position": position,
        "Across Sq": scalar(tree, "MULTIPLY", edge_m, edge_m),
        "Stretch": 0.0,
    }
    if calm is not None:
        given["Calm"] = calm
    sums = _sums(
        tree, _triples(tall), given, damped, lambda w: w.amplitude_m, "displaced"
    )
    if not sums:
        return combine(tree)
    x, y, z = (_total(tree, sums[-1][name]) for name, _ in _SUMS)
    return combine(
        tree, scalar(tree, "MULTIPLY", x, -1.0), scalar(tree, "MULTIPLY", y, -1.0), z
    )


def displaced(
    drawn: tuple[tuple[Wave, ...], tuple[Wave, ...]],
) -> tuple[tuple[Wave, ...], tuple[tuple[Wave, ...], tuple[Wave, ...]]]:
    """(the waves drawn as geometry, each sea's waves drawn as shading)."""
    tall = tuple(
        w
        for field in drawn
        for w in field
        if 2 * math.pi / w.k_rad_m >= DISPLACED_MIN_M
    )
    shaded = (
        tuple(w for w in drawn[0] if w not in tall),
        tuple(w for w in drawn[1] if w not in tall),
    )
    return tall, shaded


def _displace(
    material: bpy.types.Material,
    output: bpy.types.Node,
    offset_m: bpy.types.NodeSocket,
) -> None:
    """Move `material`'s surface by `offset_m`, in the object's frame."""
    tree = material.node_tree
    # Midlevel and Scale default to a fraction: 0.5 on some nodes, 0.01 on all.
    offset = node(
        tree,
        "ShaderNodeVectorDisplacement",
        {"Midlevel": 0.0, "Scale": 1.0, "Vector": offset_m},
        space="OBJECT",
    )
    tree.links.new(offset.outputs["Displacement"], output.inputs["Displacement"])
    material.displacement_method = "DISPLACEMENT"


def _flat(
    tree: bpy.types.NodeTree, time_s: bpy.types.NodeSocket
) -> bpy.types.NodeSocket:
    """(east, north, time) of the flat sea a point was displaced from: the UV map
    `water` writes, which displacement leaves where it was.
    """
    uv = node(tree, "ShaderNodeUVMap", uv_map="UVMap")
    east, north, _ = separate(tree, uv.outputs["UV"])
    xyt = combine(tree, east, north, time_s)
    xyt.node.name = "sea_rest"
    return xyt


def _normal(
    tree: bpy.types.NodeTree,
    wind: tuple[Wave, ...],
    swell: tuple[Wave, ...],
    position: bpy.types.NodeSocket,
    pixel: _Pixel,
    calm: bpy.types.NodeSocket | None,
    damped: frozenset[Wave],
) -> bpy.types.NodeSocket:
    """The normal of what the pixel resolves.

    Args:
        tree: The sea material's shader tree.
        wind: The wind sea's shaded waves.
        swell: The swell's shaded waves.
        position: The flat sea's (east, north, time) the normal is taken at.
        pixel: The footprint the waves fade by.
        calm: Scales the damped waves; None for no slick.
        damped: The waves a slick calms.
    """
    geometry = tree.nodes.new("ShaderNodeNewGeometry")
    # Each sea in triples of its own, so the wind's acceleration ends with its last.
    triples = _triples(wind) + _triples(swell)
    given = {"Position": position, **_footprint(tree, pixel)}
    if calm is not None:
        given["Calm"] = calm
    drawn = node(
        tree,
        "ShaderNodeGroup",
        given,
        node_tree=_normal_group(triples, len(_triples(wind)), damped),
    )
    tilted = vector(tree, "ADD", geometry.outputs["Normal"], drawn.outputs["Gradient"])
    return vector(tree, "NORMALIZE", tilted, name="wave_normal")


def water(
    sea: Sea, reach_m: float, material: bpy.types.Material, mesh: Mesh
) -> bpy.types.Object:
    """A grid curved to the earth, out to `reach_m`, diced as `mesh` says. The waves are
    in `material`.
    """
    bpy.ops.mesh.primitive_grid_add(
        x_subdivisions=SEA_CELLS, y_subdivisions=SEA_CELLS, size=2 * reach_m
    )
    water = bpy.context.object
    water.name = "sea"
    place(water, 0.0, 0.0, 0.0)
    radius_m = earth_radius_m(sea.refraction_k)
    for vertex in water.data.vertices:
        vertex.co.z = sea_z_m(vertex.co.x, vertex.co.y, radius_m)
    # The flat sea's east and north, which the waves are a function of.
    uv = water.data.uv_layers["UVMap"].data
    for loop in water.data.loops:
        co = water.data.vertices[loop.vertex_index].co
        uv[loop.index].uv = (co.x, co.y)
    dice = water.modifiers.new("dice", "SUBSURF")
    dice.subdivision_type = "SIMPLE"
    dice.levels = dice.render_levels = 0
    dice.use_adaptive_subdivision = True
    dice.adaptive_pixel_size = mesh.edge_px
    # Near the camera a pixel is millimetres, and dicing to it is most of the render.
    # Cycles caps the dicing in halvings of a cell.
    bpy.context.scene.cycles.max_subdivisions = round(
        math.log2(2 * reach_m / SEA_CELLS / mesh.edge_m)
    )
    bpy.context.scene.cycles.offscreen_dicing_scale = OFFSCREEN_DICING
    # Flat faces would show their edges in the specular.
    for face in water.data.polygons:
        face.use_smooth = True
    water.data.materials.append(material)
    return water
