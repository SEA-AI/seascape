"""Islands and coasts: eroded rock under a conifer forest."""

import math

import bpy
import numpy as np

from seascape.blender.blend import Num, combine, feed, node
from seascape.blender.heat import Heat, ground_skin
from seascape.config import Land, Scenario, substream
from seascape.physics import earth, terrain, thermal

# Judgement: finer than a stand; the trees, not the facets, draw the skyline.
CELL_M = 5.0
# Judgement: deep enough that no wave's trough shows the edge of the ground.
SEABED_M = 5.0
# Judgement: bare rock the sea and its spray keep clear of trees.
SPRAY_M = 1.5
# Judgement: the longest clearing or stand.
STAND_M = 150.0
# Judgement: a crown a fifth as wide as its tree is tall, as boreal pine and spruce
# grow, and the closest stems, in crowns.
CROWN_RATIO = 0.2
TREE_SPACING = 1.5 * CROWN_RATIO
# Judgement: a mixed-age stand's shortest and tallest over its mean.
TREE_SPREAD = (0.6, 1.4)
# A tree's outline, height and radius over its height and crown's radius: a spruce's
# spire and a pine's round crown on a bare trunk.
SPECIES = {
    "spruce": ((0.0, 0.1), (0.06, 0.1), (0.1, 1.0), (0.4, 0.75), (0.7, 0.4), (1.0, 0)),
    "pine": ((0.0, 0.1), (0.45, 0.1), (0.5, 0.7), (0.7, 1.1), (0.9, 0.75), (1.0, 0)),
}
# Judgement: whorls and sides of a crown, and how far each strays from its outline.
WHORLS, SIDES, RAGGED = 12, 9, 0.35
VARIANTS = 3
# The foliage's slot on an island's mesh, after the rock's.
WOODED = 1
# Visible reflectance, linear RGB. Judgement: a conifer stand's few percent, greenest,
# and weathered granite's quarter.
FOLIAGE_RGB = ((0.012, 0.022, 0.008, 1.0), (0.035, 0.05, 0.016, 1.0))
ROCK_RGB = ((0.09, 0.09, 0.085, 1.0), (0.27, 0.25, 0.23, 1.0))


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
    if heat is None:
        rock, foliage = _paint("rock", ROCK_RGB), _paint("foliage", FOLIAGE_RGB)
    else:
        rock = ground_skin("rock", thermal.ROCK, heat)
    tops_m = []
    for i, land in enumerate(scenario.land):
        if heat is not None:
            canopy = thermal.canopy(land.tree_height_m)
            foliage = ground_skin(f"foliage_{i}", canopy, heat)
        shape = substream(scenario.seed, f"land/{i}/ground")
        island = _ground(f"land_{i}", land, radius_m, rock, foliage, shape)
        if land.tree_cover:
            looks = substream(scenario.seed, f"land/{i}/trees")
            places = substream(scenario.seed, f"land/{i}/planting")
            trees = _trees(f"trees_{i}", foliage, looks)
            _plant(island, land, trees, int(places.integers(2**31)))
        tops_m.append(land.height_m + TREE_SPREAD[1] * land.tree_height_m)
    return tops_m


def _paint(
    name: str, ends: tuple[tuple[float, ...], tuple[float, ...]]
) -> bpy.types.Material:
    """A matte material mottled between two linear RGBA `ends`, by place and by tree."""
    material = bpy.data.materials.new(name)
    tree = material.node_tree
    tree.nodes.clear()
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
    matte = node(tree, "ShaderNodeBsdfDiffuse", {"Color": colour.outputs["Result"]})
    node(tree, "ShaderNodeOutputMaterial", {"Surface": matte.outputs["BSDF"]})
    return material


def _ground(
    name: str,
    land: Land,
    radius_m: float,
    rock: bpy.types.Material,
    foliage: bpy.types.Material,
    rng: np.random.Generator,
) -> bpy.types.Object:
    """The island down to the seabed, in world axes: `rock`, and `foliage` where forest
    stands.
    """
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
    inland = (up[faces] > SPRAY_M).all(axis=1)
    order = np.argsort(np.where(inland, stands[faces].mean(axis=1), np.inf))
    wooded = np.zeros(len(faces), dtype=np.int32)
    wooded[order[: round(land.tree_cover * inland.sum())]] = WOODED
    mesh.materials.append(rock)
    mesh.materials.append(foliage)
    mesh.polygons.foreach_set("material_index", wooded)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def _trees(
    name: str, foliage: bpy.types.Material, rng: np.random.Generator
) -> bpy.types.Collection:
    """Trees 1 m tall to instance, in a collection the scene does not hold."""
    trees = bpy.data.collections.new(name)
    turn = np.linspace(0.0, 2.0 * np.pi, SIDES, endpoint=False)
    for species, outline in SPECIES.items():
        up, wide = np.transpose(outline)
        for i in range(VARIANTS):
            z = np.union1d(up, np.linspace(0.0, 1.0, WHORLS))
            ragged = 1.0 + RAGGED * rng.uniform(-1.0, 1.0, (len(z), SIDES))
            r = CROWN_RATIO / 2 * np.interp(z, up, wide)[:, None] * ragged
            points = np.stack(
                [
                    r * np.cos(turn),
                    r * np.sin(turn),
                    np.broadcast_to(z[:, None], r.shape),
                ],
                axis=-1,
            )
            ring = np.arange(SIDES)
            beside = (ring + 1) % SIDES
            side = np.column_stack([ring, beside, beside + SIDES, ring + SIDES])
            faces = (side + SIDES * np.arange(len(z) - 1)[:, None, None]).reshape(-1, 4)
            mesh = bpy.data.meshes.new(f"{species}_{i}")
            mesh.from_pydata(points.reshape(-1, 3), [], faces)
            mesh.materials.append(foliage)
            trees.objects.link(bpy.data.objects.new(mesh.name, mesh))
    return trees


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
    slot = node(group, "GeometryNodeInputMaterialIndex").outputs["Material Index"]
    wooded = node(
        group,
        "FunctionNodeCompare",
        {"A": slot, "B": WOODED},
        data_type="INT",
        operation="EQUAL",
    )
    points = node(
        group,
        "GeometryNodeDistributePointsOnFaces",
        {
            "Mesh": ground,
            "Distance Min": spacing_m,
            "Density Max": 1.0 / spacing_m**2,
            "Density Factor": wooded.outputs["Result"],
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
