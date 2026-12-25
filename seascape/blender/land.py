"""Islands and coasts: eroded rock under a conifer forest."""

import math
from collections.abc import Callable
from functools import partial

import bpy
import cv2
import numpy as np

from seascape.blender.blend import (
    Num,
    attribute,
    combine,
    feed,
    mix_shader,
    node,
    vector,
)
from seascape.blender.heat import Heat, canopy_skin, ground_skin
from seascape.config import Land, Scenario, substream
from seascape.physics import earth, terrain, thermal, trees

# Judgement: finer than a stand; the trees, not the facets, draw the skyline.
CELL_M = 5.0
# Judgement: deep enough that no wave's trough shows the edge of the ground.
SEABED_M = 5.0
# Judgement: bare rock the sea and its spray keep clear of trees.
SPRAY_M = 0.3
# Judgement: a ledge's or a boulder's height.
RELIEF_M = 1.0
# Judgement: the longest clearing or stand.
STAND_M = 150.0
# Judgement: the closest stems, over their mean height.
TREE_SPACING = 0.22
# Judgement: a mixed-age stand's shortest and tallest over its mean.
TREE_SPREAD = (0.3, 1.7)
VARIANTS = 3
# 1 at an island's vertices where trees stand, else 0.
FOREST = "forest"
# Visible reflectance, linear RGB. Judgement: a conifer stand's few percent, greenest,
# and weathered granite's quarter.
FOLIAGE_RGB = ((0.012, 0.022, 0.008, 1.0), (0.035, 0.05, 0.016, 1.0))
ROCK_RGB = ((0.09, 0.09, 0.085, 1.0), (0.27, 0.25, 0.23, 1.0))

# A surface's shader, by the normal it is lit at.
type Surface = Callable[
    [bpy.types.NodeTree, bpy.types.NodeSocket], bpy.types.NodeSocket
]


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
        rock, floor, foliage = _surfaces(land, heat)
        ground = _material(f"ground_{i}", partial(_floor, rock=rock, forest=floor))
        shape = substream(scenario.seed, f"land/{i}/ground")
        island = _ground(f"land_{i}", land, radius_m, ground, shape)
        if land.tree_cover:
            looks = substream(scenario.seed, f"land/{i}/trees")
            places = substream(scenario.seed, f"land/{i}/planting")
            leaves = _material(f"foliage_{i}", partial(_crown, foliage=foliage))
            planted = _trees(f"trees_{i}", leaves, looks)
            _plant(island, land, planted, int(places.integers(2**31)))
        tops_m.append(land.height_m + TREE_SPREAD[1] * land.tree_height_m)
    return tops_m


def _surfaces(land: Land, heat: Heat | None) -> tuple[Surface, Surface, Surface]:
    """Rock, the forest's floor and its foliage."""
    if heat is None:
        green = partial(_matte, ends=FOLIAGE_RGB)
        return partial(_matte, ends=ROCK_RGB), green, green
    canopy = thermal.canopy(land.tree_height_m)
    return (
        partial(ground_skin, zone=thermal.ROCK, heat=heat, name="rock"),
        partial(ground_skin, zone=canopy, heat=heat, name="floor"),
        partial(canopy_skin, zone=canopy, heat=heat, name="canopy"),
    )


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
    wooded = (share + tufts.outputs["Factor"]).op("GREATER_THAN", 1.0)
    normal = _ledges(tree)
    return mix_shader(tree, wooded.socket, rock(tree, normal), forest(tree, normal))


def _ledges(tree: bpy.types.NodeTree) -> bpy.types.NodeSocket:
    """The normal of rock broken into ledges."""
    where = tree.nodes.new("ShaderNodeNewGeometry").outputs["Position"]
    # Judgement: a ledge is about ten times as wide as it is high.
    lumps = node(
        tree,
        "ShaderNodeTexNoise",
        {"Vector": where, "Scale": 0.1 / RELIEF_M, "Detail": 4.0},
    )
    height = lumps.outputs["Factor"]
    bump = node(tree, "ShaderNodeBump", {"Height": height, "Distance": RELIEF_M})
    return bump.outputs["Normal"]


def _crown(tree: bpy.types.NodeTree, foliage: Surface) -> bpy.types.NodeSocket:
    """`foliage` lit the way a spray's needles face, whichever side is in view."""
    geometry = tree.nodes.new("ShaderNodeNewGeometry").outputs
    outward = 1.0 - 2.0 * Num(tree, geometry["Backfacing"])
    return foliage(tree, vector(tree, "SCALE", geometry["Normal"], outward))


def _matte(
    tree: bpy.types.NodeTree,
    normal: bpy.types.NodeSocket,
    ends: tuple[tuple[float, ...], tuple[float, ...]],
) -> bpy.types.NodeSocket:
    """A matte surface mottled between two linear RGBA `ends`, by place and by tree."""
    where = tree.nodes.new("ShaderNodeNewGeometry").outputs["Position"]
    # Judgement: about a boulder's size.
    patches = node(tree, "ShaderNodeTexNoise", {"Vector": where, "Scale": 0.3})
    own = tree.nodes.new("ShaderNodeObjectInfo").outputs["Random"]
    share = Num(tree, patches.outputs["Factor"]).madd(0.5, Num(tree, own) * 0.5)
    colour = node(
        tree,
        "ShaderNodeMix",
        {"Factor": share, "A": ends[0], "B": ends[1]},
        data_type="RGBA",
    )
    colours = {"Color": colour.outputs["Result"], "Normal": normal}
    return node(tree, "ShaderNodeBsdfDiffuse", colours).outputs["BSDF"]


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
    inland = cv2.erode(height, np.ones((3, 3))).ravel() > SPRAY_M
    order = np.argsort(np.where(inland, stands, np.inf))
    forest = np.zeros(len(stands), dtype=np.float32)
    forest[order[: round(land.tree_cover * inland.sum())]] = 1.0
    mesh.attributes.new(FOREST, "FLOAT", "POINT").data.foreach_set("value", forest)
    mesh.materials.append(material)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def _trees(
    name: str, foliage: bpy.types.Material, rng: np.random.Generator
) -> bpy.types.Collection:
    """Trees 1 m tall to instance, in a collection the scene does not hold."""
    found = bpy.data.collections.new(name)
    for species, outline in trees.SPECIES.items():
        for i in range(VARIANTS):
            points, faces, normals = trees.conifer(outline, rng)
            mesh = bpy.data.meshes.new(f"{species}_{i}")
            mesh.from_pydata(points, [], faces, shade_flat=False)
            mesh.normals_split_custom_set_from_vertices(normals)
            mesh.materials.append(foliage)
            found.objects.link(bpy.data.objects.new(mesh.name, mesh))
    return found


def _plant(
    island: bpy.types.Object, land: Land, trees: bpy.types.Collection, seed: int
) -> None:
    """Instance `trees` over the island's wooded faces, upright."""
    group = bpy.data.node_groups.new(f"{island.name}_forest", "GeometryNodeTree")
    for in_out in ("INPUT", "OUTPUT"):
        group.interface.new_socket(
            "Geometry", in_out=in_out, socket_type="NodeSocketGeometry"
        )
    ground = node(group, "NodeGroupInput").outputs["Geometry"]
    spacing_m = TREE_SPACING * land.tree_height_m
    wooded = node(
        group, "GeometryNodeInputNamedAttribute", {"Name": FOREST}, data_type="FLOAT"
    )
    points = node(
        group,
        "GeometryNodeDistributePointsOnFaces",
        {
            "Mesh": ground,
            "Distance Min": spacing_m,
            "Density Max": 1.0 / spacing_m**2,
            "Density Factor": wooded.outputs["Attribute"],
            "Seed": seed,
        },
        distribute_method="POISSON",
    )
    pick = node(
        group,
        "GeometryNodeCollectionInfo",
        {"Collection": trees, "Separate Children": True},
    )
    turn = _drawn(group, 0.0, 2.0 * math.pi, 1)
    height_m = _drawn(group, *(s * land.tree_height_m for s in TREE_SPREAD), 2)
    planted = node(
        group,
        "GeometryNodeInstanceOnPoints",
        {
            "Points": points.outputs["Points"],
            "Instance": pick.outputs["Instances"],
            "Pick Instance": True,
            "Rotation": combine(group, 0.0, 0.0, turn),
            "Scale": combine(group, height_m, height_m, height_m),
        },
    )
    joined = group.nodes.new("GeometryNodeJoinGeometry")
    for geometry in (ground, planted.outputs["Instances"]):
        feed(group, joined.inputs["Geometry"], geometry)
    node(group, "NodeGroupOutput", {"Geometry": joined.outputs["Geometry"]})
    island.modifiers.new("forest", "NODES").node_group = group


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
