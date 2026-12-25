"""Islands and coasts: eroded rock under a conifer forest."""

import math

import bpy
import numpy as np

from seascape.blender.blend import Num, combine, feed, node
from seascape.blender.heat import Heat, ground_skin
from seascape.config import Land, Scenario, substream
from seascape.physics import earth, terrain, thermal, trees

VARIANTS = 3
# The foliage's slot on an island's mesh, after the rock's.
WOODED = 1


def add_land(scenario: Scenario, radius_m: float, heat: Heat | None) -> list[float]:
    """Add every island of `scenario`; return how high each can stand, trees included.

    Args:
        scenario: Its land and seed.
        radius_m: Earth's effective radius.
        heat: The LWIR build's surroundings; None in EO.
    """
    if not scenario.land:
        return []
    if heat is None:
        rock, foliage = (
            _paint("rock", terrain.ROCK_RGB),
            _paint("foliage", trees.FOLIAGE_RGB),
        )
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
            stock = _trees(f"trees_{i}", foliage, looks)
            _plant(island, land, stock, int(places.integers(2**31)))
        tops_m.append(land.height_m + trees.SPREAD[1] * land.tree_height_m)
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
    x_m, y_m, height = terrain.island(land.width_m, land.depth_m, land.height_m, rng)
    p_land = np.stack(np.meshgrid(x_m, y_m, indexing="ij"), axis=-1).reshape(-1, 2)
    p_world = land.centre_m + p_land @ land.R_world_land.T
    n, m = height.shape
    up = height.ravel()
    corner = (np.arange(n - 1)[:, None] * m + np.arange(m - 1)).ravel()
    faces = corner[:, None] + np.array([0, m, m + 1, 1])
    above = (up[faces] > -terrain.SEABED_M).any(axis=1)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(
        np.column_stack([p_world, up + earth.sea_z_m(*p_world.T, radius_m)]),
        [],
        faces[above],
        shade_flat=False,
    )
    wooded = terrain.wooded(height, land.tree_cover, rng).ravel()[above]
    mesh.materials.append(rock)
    mesh.materials.append(foliage)
    mesh.polygons.foreach_set("material_index", wooded * WOODED)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def _trees(
    name: str, foliage: bpy.types.Material, rng: np.random.Generator
) -> bpy.types.Collection:
    """Trees 1 m tall to instance, in a collection the scene does not hold."""
    stock = bpy.data.collections.new(name)
    for species, outline in trees.SPECIES.items():
        for i in range(VARIANTS):
            points, faces = trees.conifer(outline, rng)
            mesh = bpy.data.meshes.new(f"{species}_{i}")
            mesh.from_pydata(points, [], faces)
            mesh.materials.append(foliage)
            stock.objects.link(bpy.data.objects.new(mesh.name, mesh))
    return stock


def _plant(
    island: bpy.types.Object, land: Land, stock: bpy.types.Collection, seed: int
) -> None:
    """Instance `stock` over the island's wooded faces, upright."""
    group = bpy.data.node_groups.new(f"{island.name}_forest", "GeometryNodeTree")
    for in_out in ("INPUT", "OUTPUT"):
        group.interface.new_socket(
            "Geometry", in_out=in_out, socket_type="NodeSocketGeometry"
        )
    ground = node(group, "NodeGroupInput").outputs["Geometry"]
    spacing_m = trees.SPACING * land.tree_height_m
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
        {"Collection": stock, "Separate Children": True},
    )
    turn = _drawn(group, 0.0, 2.0 * math.pi, 1)
    height_m = _drawn(group, *(s * land.tree_height_m for s in trees.SPREAD), 2)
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
