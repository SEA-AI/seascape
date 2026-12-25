"""Islands and coasts: eroded rock and boulders under a forest."""

import math
from collections.abc import Callable
from functools import cache, partial
from typing import NamedTuple

import bmesh
import bpy
import numpy as np

from seascape import angles
from seascape.blender.blend import (
    Num,
    Operand,
    attribute,
    combine,
    feed,
    mix_shader,
    node,
    ramp,
    spread,
    vector,
)
from seascape.blender.heat import Heat, canopy_skin, ground_skin, sheltered
from seascape.blender.houses import TALLEST_M, houses
from seascape.config import Land, Scenario, substream
from seascape.physics import earth, terrain, thermal, trees

# Judgement: finer than a stand; the trees, not the facets, draw the skyline.
CELL_M = 5.0
# Judgement: deep enough that no wave's trough shows the edge of the ground.
SEABED_M = 5.0
# Judgement: bare rock the sea and its spray keep clear of trees.
SPRAY_M = 0.8
# Judgement: a ledge's height, how much of it is the drop to the next, and how far the
# rock's relief bends it off the level.
LEDGE_M = 4.0
DROP = 0.35
RELIEF_M = 12.0
# Judgement: granite's joints, m along, apart and deep, how much of a joint its crack
# takes, and the crack's depth.
JOINT_M = (5.0, 2.0, 1.0)
CRACK = 0.04
CRACK_M = 0.12
# Judgement: the longest clearing or stand.
STAND_M = 150.0
# Judgement: trees give up the lowest ground first, waves and ice having stripped its
# soil: how high that reaches, how far it outweighs the stands, and the longest cove or
# point, whose shelter or exposure moves that height by a factor e.
STRIPPED_M = 4.0
STRIPPED = 3.0
COVE_M = 300.0
# Judgement: the closest stems, over their mean height.
TREE_SPACING = 0.27
# Judgement: a mixed-age stand's shortest and tallest over its mean.
TREE_SPREAD = (0.55, 1.45)
# Judgement: undergrowth, over the trees' mean height, its spacing, and how much of its
# density strays past the wood of an island all forest.
BUSH_SPREAD = (0.08, 0.45)
BUSH_SPACING = 0.16
BUSH_STRAY = 0.4
# Judgement: how far a stem or a boulder leans, rad.
LEAN = 0.05
# Judgement: how many different trees of each species to grow; in spring, so some are
# bare.
STAND = {"pine": 6, "spruce": 3, "birch": 2, "bare": 1}
BUSHES = {"spruce": 1, "birch": 2, "bare": 1, "pine": 1}
# Judgement: boulders, m across, and the closest two.
BOULDER_M = (0.3, 3.5)
BOULDER_SPACING_M = 2.5
# Judgement: the share of the closest boulders that lie there.
BOULDER_COVER = 0.7
BOULDERS = 5
# Judgement: how many houses make a village, how far one spreads, the closest two, how
# high over the sea most stand and how far each keeps the trees.
VILLAGE = 15
VILLAGE_M = 40.0
HOUSE_SPACING_M = 12.0
HOUSE_RISE_M = 8.0
YARD_M = 9.0
# 1 at an island's vertices where trees stand, else 0.
FOREST = "forest"
# An island's height over the sea at its vertices, m.
HEIGHT = "height"
# What a leaf or needle does not absorb, linear RGB, darkest and lightest tree.
# Judgement: conifer needles near a twentieth and new birch leaves three times that,
# greenest.
LEAF_RGB = {
    "pine": ((0.028, 0.045, 0.022, 1.0), (0.07, 0.09, 0.04, 1.0)),
    "spruce": ((0.018, 0.034, 0.016, 1.0), (0.04, 0.062, 0.026, 1.0)),
    "birch": ((0.1, 0.12, 0.02, 1.0), (0.24, 0.25, 0.04, 1.0)),
    "bare": ((0.08, 0.075, 0.06, 1.0), (0.15, 0.14, 0.115, 1.0)),
}
BARK_RGB = {
    "pine": ((0.1, 0.06, 0.04, 1.0), (0.22, 0.12, 0.07, 1.0)),
    "spruce": ((0.06, 0.05, 0.04, 1.0), (0.12, 0.1, 0.08, 1.0)),
    "birch": ((0.1, 0.1, 0.09, 1.0), (0.3, 0.3, 0.28, 1.0)),
    "bare": ((0.12, 0.11, 0.1, 1.0), (0.25, 0.23, 0.2, 1.0)),
}
# Judgement: last year's grass and moss.
FLOOR_RGB = ((0.04, 0.045, 0.018, 1.0), (0.15, 0.15, 0.055, 1.0))
# Weathered granite, grey. Judgement: its cracks and lichens a third as bright.
ROCK_RGB = ((0.08, 0.083, 0.08, 1.0), (0.24, 0.24, 0.232, 1.0))
# The dark belt algae and lichen draw above the water. Judgement: its height and how
# much light it keeps.
SPLASH_M = 0.5
SPLASH = 0.3
# Leaf transmittance over reflectance plus transmittance. Judgement: a needle is
# opaque, a leaf passes about half.
PASSED = {"pine": 0.15, "spruce": 0.1, "birch": 0.45, "bare": 0.0}

# A surface's shader, by the normal it is lit at.
type Surface = Callable[
    [bpy.types.NodeTree, bpy.types.NodeSocket], bpy.types.NodeSocket
]


class Layer(NamedTuple):
    """What an island carries, instanced over it."""

    found: bpy.types.Collection  # 1 m tall or across
    spacing_m: float  # between the closest two
    size_m: tuple[float, float]
    wooded: float  # its density where trees stand, over the closest it packs
    bare: float  # and elsewhere


class Look(NamedTuple):
    """An island's surfaces; the leaves' and bark's by species."""

    rock: Surface
    stone: Surface  # a boulder's, above the splash
    floor: Surface
    leaf: dict[str, Surface]
    bark: dict[str, Surface]


def add_land(scenario: Scenario, radius_m: float, heat: Heat | None) -> list[float]:
    """Every island of `scenario`, on the curved sea; how high each can stand, trees
    included.

    Args:
        scenario: Its land and seed.
        radius_m: Earth's effective radius.
        heat: The LWIR build's surroundings; None in EO.
    """
    if not scenario.land:
        return []
    tops_m = []
    for i, land in enumerate(scenario.land):
        look = _surfaces(land, heat)
        stone = _material(f"stone_{i}", partial(_boulder, stone=look.stone))
        rocks = substream(scenario.seed, f"land/{i}/boulders")
        layers = [
            Layer(
                _boulders(f"boulders_{i}", stone, rocks),
                BOULDER_SPACING_M,
                BOULDER_M,
                wooded=0.0,
                bare=BOULDER_COVER,
            )
        ]
        ground = _material(
            f"ground_{i}", partial(_floor, rock=look.rock, forest=look.floor)
        )
        shape = substream(scenario.seed, f"land/{i}/ground")
        island = _ground(f"land_{i}", land, radius_m, ground, shape)
        if land.houses:
            _settle(island, land, heat, substream(scenario.seed, f"land/{i}/houses"))
        if land.tree_cover:
            looks = substream(scenario.seed, f"land/{i}/trees")
            tall = land.tree_height_m
            # Once a surface: in LWIR every species shares one.
            bark = cache(
                lambda s, i=i: _material(f"bark_{i}", partial(_lit, surface=s))
            )
            leaf = cache(
                lambda s, i=i: _material(f"leaf_{i}", partial(_crown, foliage=s))
            )
            looked = {k: (bark(look.bark[k]), leaf(s)) for k, s in look.leaf.items()}
            layers += [
                Layer(
                    _trees(f"trees_{i}", STAND, looked, looks),
                    TREE_SPACING * tall,
                    (TREE_SPREAD[0] * tall, TREE_SPREAD[1] * tall),
                    wooded=1.0,
                    bare=0.0,
                ),
                Layer(
                    _trees(f"bushes_{i}", BUSHES, looked, looks),
                    BUSH_SPACING * tall,
                    (BUSH_SPREAD[0] * tall, BUSH_SPREAD[1] * tall),
                    wooded=1.0,
                    bare=BUSH_STRAY * land.tree_cover,
                ),
            ]
        _plant(island, layers, substream(scenario.seed, f"land/{i}/planting"))
        tree_m = TREE_SPREAD[1] * land.tree_height_m
        tops_m.append(land.height_m + max(tree_m, TALLEST_M if land.houses else 0.0))
    return tops_m


def _surfaces(land: Land, heat: Heat | None) -> Look:
    if heat is None:
        return Look(
            _shore,
            _stone,
            _moss,
            {
                k: partial(_matte, ends=ends, passed=PASSED[k])
                for k, ends in LEAF_RGB.items()
            },
            {k: partial(_matte, ends=ends) for k, ends in BARK_RGB.items()},
        )
    canopy = thermal.canopy(land.tree_height_m)
    lee = sheltered(heat) if land.tree_cover or land.houses else heat
    skin = partial(canopy_skin, zone=canopy, heat=heat, name="canopy")
    rock = partial(ground_skin, zone=thermal.ROCK, heat=lee, name="rock")
    return Look(
        rock,
        rock,
        partial(ground_skin, zone=thermal.SOIL, heat=lee, name="floor"),
        dict.fromkeys(LEAF_RGB, skin),
        dict.fromkeys(LEAF_RGB, partial(_shaded, skin=skin)),
    )


def _shaded(
    tree: bpy.types.NodeTree, _: bpy.types.NodeSocket, skin: Surface
) -> bpy.types.NodeSocket:
    """`skin` out of the sun and sky, as a trunk is under its crown."""
    return skin(tree, combine(tree, 0.0, 0.0, -1.0))


def _material(
    name: str, surface: Callable[[bpy.types.NodeTree], bpy.types.NodeSocket]
) -> bpy.types.Material:
    material = bpy.data.materials.new(name)
    tree = material.node_tree
    tree.nodes.clear()
    node(tree, "ShaderNodeOutputMaterial", {"Surface": surface(tree)})
    return material


def _floor(
    tree: bpy.types.NodeTree, rock: Surface, forest: Surface
) -> bpy.types.NodeSocket:
    """Bare rock, and the forest's floor where trees stand, their border ragged."""
    where = tree.nodes.new("ShaderNodeNewGeometry").outputs["Position"]
    # Judgement: the border strays by tufts and boulders, a metre or so across.
    tufts = node(tree, "ShaderNodeTexNoise", {"Vector": where, "Scale": 1.0})
    share = Num(tree, attribute(tree, FOREST).outputs["Factor"])
    # Judgement: turf and heath fill hollows metres across in half of the bare rock.
    hollows = node(
        tree, "ShaderNodeTexNoise", {"Vector": where, "Scale": 0.15, "Detail": 4.0}
    )
    turf = Num(tree, hollows.outputs["Factor"]).op("GREATER_THAN", 0.5)
    above = Num(tree, attribute(tree, HEIGHT).outputs["Factor"]).op(
        "GREATER_THAN", STRIPPED_M / 2
    )
    wooded = (share + tufts.outputs["Factor"]).op("GREATER_THAN", 1.0)
    wooded = wooded.op("MAXIMUM", turf * above)
    normal = _ledges(tree)
    return mix_shader(tree, wooded.socket, rock(tree, normal), forest(tree, normal))


def _boulder(tree: bpy.types.NodeTree, stone: Surface) -> bpy.types.NodeSocket:
    return stone(tree, _ledges(tree))


def _ledges(tree: bpy.types.NodeTree) -> bpy.types.NodeSocket:
    """The normal of rock broken into ledges, cracks and grit."""
    where = tree.nodes.new("ShaderNodeNewGeometry").outputs["Position"]
    # Judgement: a ledge is about 5 m wide.
    lumps = node(
        tree,
        "ShaderNodeTexNoise",
        {"Vector": where, "Scale": 0.06, "Detail": 5.0, "Roughness": 0.45},
    )
    up = Num(tree, attribute(tree, HEIGHT).outputs["Factor"])
    ledges = up.madd(
        1.0 / LEDGE_M, Num(tree, lumps.outputs["Factor"]) * (RELIEF_M / LEDGE_M)
    )
    drop = ramp(tree, ledges.op("FRACT"), (1.0 - DROP, 0.0), (1.0, 1.0))
    height = ledges.op("FLOOR") + Num(tree, drop)
    bump = node(tree, "ShaderNodeBump", {"Height": height, "Distance": LEDGE_M})
    cut = node(
        tree,
        "ShaderNodeBump",
        {
            "Height": _cracks(tree),
            "Distance": CRACK_M,
            "Normal": bump.outputs["Normal"],
        },
    )
    return cut.outputs["Normal"]


def _cracks(tree: bpy.types.NodeTree) -> bpy.types.NodeSocket:
    """0 in a crack, 1 clear of one: granite's joints, longer than they are apart."""
    where = tree.nodes.new("ShaderNodeNewGeometry").outputs["Position"]
    warp = node(tree, "ShaderNodeTexNoise", {"Vector": where, "Scale": 0.3})
    bent = vector(tree, "ADD", where, vector(tree, "SCALE", warp.outputs["Color"], 3.0))
    # A texture's mapping turns what it scales; a point's would leave every joint along
    # the world's axes.
    laid = node(
        tree,
        "ShaderNodeMapping",
        {"Vector": bent, "Rotation": (0.2, 0.3, 0.5), "Scale": JOINT_M},
        vector_type="TEXTURE",
    )
    cells = node(
        tree,
        "ShaderNodeTexVoronoi",
        {"Vector": laid.outputs["Vector"], "Scale": 1.0},
        feature="DISTANCE_TO_EDGE",
    )
    return ramp(tree, cells.outputs["Distance"], (0.0, 0.0), (CRACK, 1.0))


def _stone(
    tree: bpy.types.NodeTree, normal: bpy.types.NodeSocket
) -> bpy.types.NodeSocket:
    """Granite: mottled by lichen, dark in its cracks."""
    return _granite(tree, normal, 1.0)


def _shore(
    tree: bpy.types.NodeTree, normal: bpy.types.NodeSocket
) -> bpy.types.NodeSocket:
    """Granite, dark in a ragged belt where the sea wets it."""
    up = Num(tree, attribute(tree, HEIGHT).outputs["Factor"])
    # Judgement: the belt's edge strays by 0.3 m.
    strayed = up + Num(tree, _lichen(tree)) * 0.6 - 0.3
    return _granite(tree, normal, ramp(tree, strayed, (0.0, SPLASH), (SPLASH_M, 1.0)))


def _lichen(tree: bpy.types.NodeTree) -> bpy.types.NodeSocket:
    where = tree.nodes.new("ShaderNodeNewGeometry").outputs["Position"]
    # Judgement: patches a metre or so across.
    noise = node(
        tree,
        "ShaderNodeTexNoise",
        {"Vector": where, "Scale": 0.7, "Detail": 6.0, "Roughness": 0.7},
    )
    return noise.outputs["Factor"]


def _granite(
    tree: bpy.types.NodeTree, normal: bpy.types.NodeSocket, kept: Operand
) -> bpy.types.NodeSocket:
    """`kept` is the light it keeps, over dry granite's."""
    colour = node(
        tree,
        "ShaderNodeMix",
        {"Factor": spread(tree, _lichen(tree)), "A": ROCK_RGB[0], "B": ROCK_RGB[1]},
        data_type="RGBA",
    )
    # Judgement: a crack keeps two thirds.
    kept = ramp(tree, _cracks(tree), (0.0, 0.65), (1.0, 1.0)) * Num(tree, kept)
    shade = vector(tree, "SCALE", colour.outputs["Result"], kept)
    return node(
        tree, "ShaderNodeBsdfDiffuse", {"Color": shade, "Normal": normal}
    ).outputs["BSDF"]


def _moss(
    tree: bpy.types.NodeTree, normal: bpy.types.NodeSocket
) -> bpy.types.NodeSocket:
    """The forest's floor, in patches."""
    colour = node(
        tree,
        "ShaderNodeMix",
        {"Factor": spread(tree, _lichen(tree)), "A": FLOOR_RGB[0], "B": FLOOR_RGB[1]},
        data_type="RGBA",
    )
    colours = {"Color": colour.outputs["Result"], "Normal": normal}
    return node(tree, "ShaderNodeBsdfDiffuse", colours).outputs["BSDF"]


def _lit(tree: bpy.types.NodeTree, surface: Surface) -> bpy.types.NodeSocket:
    return surface(tree, tree.nodes.new("ShaderNodeNewGeometry").outputs["Normal"])


def _crown(tree: bpy.types.NodeTree, foliage: Surface) -> bpy.types.NodeSocket:
    """`foliage` lit the way a spray's needles face, whichever side is in view."""
    geometry = tree.nodes.new("ShaderNodeNewGeometry").outputs
    outward = 1.0 - 2.0 * Num(tree, geometry["Backfacing"])
    return foliage(tree, vector(tree, "SCALE", geometry["Normal"], outward))


def _matte(
    tree: bpy.types.NodeTree,
    normal: bpy.types.NodeSocket,
    ends: tuple[tuple[float, ...], tuple[float, ...]],
    passed: float = 0.0,
) -> bpy.types.NodeSocket:
    """A matte surface mottled between two linear RGBA `ends`, by place and by tree."""
    where = tree.nodes.new("ShaderNodeNewGeometry").outputs["Position"]
    # Judgement: about a boulder's size.
    patches = node(tree, "ShaderNodeTexNoise", {"Vector": where, "Scale": 0.3})
    own = tree.nodes.new("ShaderNodeObjectInfo").outputs["Random"]
    share = Num(tree, patches.outputs["Factor"]).madd(0.4, Num(tree, own) * 0.8 - 0.1)
    colour = node(
        tree,
        "ShaderNodeMix",
        {"Factor": share, "A": ends[0], "B": ends[1]},
        data_type="RGBA",
    )
    colours = {"Color": colour.outputs["Result"], "Normal": normal}
    back = node(tree, "ShaderNodeBsdfDiffuse", colours).outputs["BSDF"]
    if not passed:
        return back
    through = node(tree, "ShaderNodeBsdfTranslucent", colours).outputs["BSDF"]
    return mix_shader(tree, passed, back, through)


def _ground(
    name: str,
    land: Land,
    radius_m: float,
    material: bpy.types.Material,
    rng: np.random.Generator,
) -> bpy.types.Object:
    """The island down to the seabed, in world axes, 1 in `FOREST` where trees stand."""
    x_m, y_m, height = terrain.island(
        land.width_m, land.depth_m, land.height_m, CELL_M, rng
    )
    # A cell of seabed all round: the island's own edge touches its shore, and would
    # show between waves.
    height = np.pad(height, 1, constant_values=-SEABED_M)
    x_m, y_m = (np.pad(v, 1, "reflect", reflect_type="odd") for v in (x_m, y_m))
    p_land = np.stack(np.meshgrid(x_m, y_m, indexing="ij"), axis=-1).reshape(-1, 2)
    plan = land.centre_m + p_land @ land.R_world_land.T
    n, m = height.shape
    up = np.maximum(height.ravel(), -SEABED_M)
    corner = (np.arange(n - 1)[:, None] * m + np.arange(m - 1)).ravel()
    faces = corner[:, None] + np.array([0, m, m + 1, 1])
    faces = faces[(up[faces] > -SEABED_M).any(axis=1)]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(
        np.column_stack([plan, up + earth.sea_z_m(*plan.T, radius_m)]),
        [],
        faces,
        shade_flat=False,
    )
    stands = terrain.fractal(height.shape, CELL_M, STAND_M, rng).ravel()
    inland = height.ravel() > SPRAY_M
    exposure = terrain.fractal(height.shape, CELL_M, COVE_M, rng).ravel()
    stands += STRIPPED * np.exp(-up / (STRIPPED_M * np.exp(exposure)))
    order = np.argsort(np.where(inland, stands, np.inf))
    forest = np.zeros(len(stands), dtype=np.float32)
    forest[order[: round(land.tree_cover * inland.sum())]] = 1.0
    mesh.attributes.new(FOREST, "FLOAT", "POINT").data.foreach_set("value", forest)
    mesh.attributes.new(HEIGHT, "FLOAT", "POINT").data.foreach_set(
        "value", up.astype(np.float32)
    )
    mesh.materials.append(material)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def _settle(
    island: bpy.types.Object, land: Land, heat: Heat | None, rng: np.random.Generator
) -> None:
    """Stand the land's houses in villages by its shore, facing the sea, and clear the
    trees around each.
    """
    mesh = island.data
    at = np.array([v.co for v in mesh.vertices])
    up, forest = (np.empty(len(at), np.float32) for _ in range(2))
    mesh.attributes[HEIGHT].data.foreach_get("value", up)
    mesh.attributes[FOREST].data.foreach_get("value", forest)
    dry = np.flatnonzero(up > SPRAY_M)
    if not len(dry):
        return
    # Judgement: a village stands on open ground, ten times as often as in the wood.
    log_low = -up[dry] / HOUSE_RISE_M - math.log(10.0) * forest[dry]
    low = np.exp(log_low)
    centres = at[rng.choice(dry, math.ceil(land.houses / VILLAGE), p=low / low.sum())]
    away = np.linalg.norm(at[dry, None, :2] - centres[None, :, :2], axis=2).min(axis=1)
    # Ordered as if drawn one by one, each by its weight (Efraimidis & Spirakis,
    # Information Processing Letters 97, 2006).
    log_weight = log_low - 0.5 * (away / VILLAGE_M) ** 2
    order = dry[np.argsort(np.log(rng.exponential(size=len(dry))) - log_weight)]
    lee = None if heat is None else sheltered(heat)
    kinds = houses(f"houses_{island.name}", lee, rng)
    free = np.ones(len(at), bool)
    left = land.houses
    for i in order:
        if not left:
            break
        if not free[i]:
            continue
        left -= 1
        site = at[i]
        apart = np.linalg.norm(at[:, :2] - site[:2], axis=1)
        free &= apart >= HOUSE_SPACING_M
        forest[apart < YARD_M] = 0.0
        kind = kinds[rng.integers(len(kinds))]
        house = bpy.data.objects.new(f"house_{island.name}", kind)
        house.location = site
        # Judgement: about square to the line of sight.
        house.rotation_euler.z = angles.yaw(land.bearing_deg) + rng.normal(scale=0.4)
        bpy.context.scene.collection.objects.link(house)
    mesh.attributes[FOREST].data.foreach_set("value", forest)


def _trees(
    name: str,
    mix: dict[str, int],
    looks: dict[str, tuple[bpy.types.Material, bpy.types.Material]],
    rng: np.random.Generator,
) -> bpy.types.Collection:
    """Trees 1 m tall to instance, `mix` of each species, in a collection the scene does
    not hold.
    """
    found = bpy.data.collections.new(name)
    for species, count in mix.items():
        for i in range(count):
            tree = trees.grow(trees.SPECIES[species], rng)
            mesh = bpy.data.meshes.new(f"{name}_{species}_{i}")
            mesh.from_pydata(tree.points, [], tree.faces, shade_flat=False)
            mesh.normals_split_custom_set_from_vertices(tree.normals)
            for material in looks[species]:
                mesh.materials.append(material)
            mesh.polygons.foreach_set("material_index", tree.leafy.astype(np.int32))
            found.objects.link(bpy.data.objects.new(mesh.name, mesh))
    return found


def _boulders(
    name: str, material: bpy.types.Material, rng: np.random.Generator
) -> bpy.types.Collection:
    """Split rocks 1 m across, at their widest, to instance."""
    found = bpy.data.collections.new(name)
    for i in range(BOULDERS):
        mesh = bpy.data.meshes.new(f"{name}_{i}")
        ball = bmesh.new()
        bmesh.ops.create_icosphere(ball, subdivisions=3, radius=1.0)
        ball.to_mesh(mesh)
        ball.free()
        ways = np.array([v.co for v in mesh.vertices])
        points = ways * terrain.boulder_radius(ways, rng)[:, None]
        points /= np.ptp(points, axis=0).max()
        mesh.vertices.foreach_set("co", points.astype(np.float32).ravel())
        mesh.materials.append(material)
        found.objects.link(bpy.data.objects.new(mesh.name, mesh))
    return found


def _plant(
    island: bpy.types.Object, layers: list[Layer], rng: np.random.Generator
) -> None:
    """Instance `layers` over the island's dry ground."""
    group = bpy.data.node_groups.new(f"{island.name}_planting", "GeometryNodeTree")
    for in_out in ("INPUT", "OUTPUT"):
        group.interface.new_socket(
            "Geometry", in_out=in_out, socket_type="NodeSocketGeometry"
        )
    ground = node(group, "NodeGroupInput").outputs["Geometry"]
    wooded = Num(
        group,
        node(
            group,
            "GeometryNodeInputNamedAttribute",
            {"Name": FOREST},
            data_type="FLOAT",
        ).outputs["Attribute"],
    )
    up = Num(
        group,
        node(
            group,
            "GeometryNodeInputNamedAttribute",
            {"Name": HEIGHT},
            data_type="FLOAT",
        ).outputs["Attribute"],
    )
    # Read at each stem: a cell's corners can stand either side of the shore.
    dry = (up - SPRAY_M).op("GREATER_THAN", 0.0)
    joined = group.nodes.new("GeometryNodeJoinGeometry")
    feed(group, joined.inputs["Geometry"], ground)
    for layer in layers:
        seeds = map(int, rng.integers(2**31, size=4))
        points = node(
            group,
            "GeometryNodeDistributePointsOnFaces",
            {
                "Mesh": ground,
                "Distance Min": layer.spacing_m,
                "Density Max": 1.0 / layer.spacing_m**2,
                "Density Factor": wooded * (layer.wooded - layer.bare) + layer.bare,
                "Seed": next(seeds),
            },
            distribute_method="POISSON",
        )
        pick = node(
            group,
            "GeometryNodeCollectionInfo",
            {"Collection": layer.found, "Separate Children": True},
        )
        turn = _drawn(group, 0.0, 2.0 * math.pi, next(seeds))
        tilt = _drawn(group, -LEAN, LEAN, next(seeds))
        size_m = _drawn(group, *layer.size_m, next(seeds))
        planted = node(
            group,
            "GeometryNodeInstanceOnPoints",
            {
                "Points": points.outputs["Points"],
                "Selection": dry,
                "Instance": pick.outputs["Instances"],
                "Pick Instance": True,
                "Rotation": combine(group, tilt, 0.0, turn),
                "Scale": combine(group, size_m, size_m, size_m),
            },
        )
        feed(group, joined.inputs["Geometry"], planted.outputs["Instances"])
    node(group, "NodeGroupOutput", {"Geometry": joined.outputs["Geometry"]})
    island.modifiers.new("planting", "NODES").node_group = group


def _drawn(
    group: bpy.types.NodeTree, low: float, high: float, seed: int
) -> bpy.types.NodeSocket:
    """A value for each point, uniform from `low` to `high`."""
    drawn = node(
        group,
        "FunctionNodeRandomValue",
        {"Min": low, "Max": high, "Seed": seed},
        data_type="FLOAT",
    )
    return drawn.outputs["Value"]
