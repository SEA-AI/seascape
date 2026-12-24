"""Islands and coasts: eroded rock under a conifer forest."""

import math

import bpy
import numpy as np

from seascape import angles
from seascape.blender.blend import Num, combine, feed, node
from seascape.blender.heat import Heat, ground_skin
from seascape.config import Land, Scenario, substream
from seascape.physics import earth, terrain, thermal

# Judgement: under a tree's spacing, so trees and not facets draw the skyline.
CELL_M = 5.0
# Judgement: deep enough that no wave's trough shows the edge of the ground.
SEABED_M = 5.0
# Judgement: bare rock the sea and its spray keep clear of trees.
SPRAY_M = 1.5
# Judgement: the longest clearing or stand.
STAND_M = 150.0
# Judgement: a crown a fifth as wide as its tree is tall, as boreal pine and spruce
# grow, and stems no closer than a crown, some 500 to a hectare.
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
# Visible reflectance, linear RGB. Judgement: a conifer stand's few percent, greenest,
# and weathered granite's quarter.
FOLIAGE_RGB = ((0.012, 0.022, 0.008, 1.0), (0.035, 0.05, 0.016, 1.0))
ROCK_RGB = ((0.09, 0.09, 0.085, 1.0), (0.27, 0.25, 0.23, 1.0))


def add_land(scenario: Scenario, radius_m: float, heat: Heat | None) -> list[float]:
    """Every island of `scenario`, on the curved sea; each one's top, trees included.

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
        foliage = ground_skin("foliage", thermal.CANOPY, heat)
    trees = _trees(foliage, substream(scenario.seed, "land/trees"))
    tops_m = []
    for i, land in enumerate(scenario.land):
        rng = substream(scenario.seed, f"land/{i}")
        island = _ground(f"land_{i}", land, radius_m, rng)
        # In `_ground`'s order: bare, then wooded.
        island.data.materials.append(rock)
        island.data.materials.append(foliage)
        if land.tree_cover:
            _plant(island, land, trees, int(rng.integers(2**31)))
        tops_m.append(land.height_m + TREE_SPREAD[1] * land.tree_height_m)
    return tops_m


def _paint(
    name: str, ends: tuple[tuple[float, ...], tuple[float, ...]]
) -> bpy.types.Material:
    """A matte material mottled between two linear RGBA `ends`: over the ground, and
    from tree to tree.
    """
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
    name: str, land: Land, radius_m: float, rng: np.random.Generator
) -> bpy.types.Object:
    """The island down to the seabed, in world axes. Where forest stands, the attribute
    `forest` is 1 and the floor takes the second material.
    """
    along, across, height = terrain.island(
        land.width_m, land.depth_m, land.height_m, CELL_M, rng
    )
    right = angles.direction(land.bearing_deg + 90.0, 0.0)[:2]
    ahead = angles.direction(land.bearing_deg, 0.0)[:2]
    x, y = (g.ravel() for g in np.meshgrid(along, across, indexing="ij"))
    plan = np.asarray(land.centre_m) + x[:, None] * right + y[:, None] * ahead
    up = np.maximum(height.ravel(), -SEABED_M)
    n, m = height.shape
    corner = (np.arange(n - 1)[:, None] * m + np.arange(m - 1)).ravel()
    faces = corner[:, None] + np.array([0, m, m + 1, 1])
    faces = faces[(up[faces] > -SEABED_M).any(axis=1)]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(
        np.column_stack([plan, up + earth.sea_z_m(*plan.T, radius_m)]), [], faces
    )
    mesh.shade_smooth()
    stands = terrain.fractal(height.shape, CELL_M, STAND_M, rng).ravel()
    wooded = (stands <= np.quantile(stands, land.tree_cover)) & (up > SPRAY_M)
    wooded = wooded[faces].all(axis=1)
    forest = mesh.attributes.new("forest", "FLOAT", "FACE")
    forest.data.foreach_set("value", wooded.astype(np.float32))
    mesh.polygons.foreach_set("material_index", wooded.astype(np.int32))
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def _trees(
    foliage: bpy.types.Material, rng: np.random.Generator
) -> bpy.types.Collection:
    """Trees 1 m tall to instance, in a collection the scene does not hold."""
    trees = bpy.data.collections.new("trees")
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
    """Instance `trees` over the island's `forest`, upright."""
    group = bpy.data.node_groups.new(f"{island.name}_forest", "GeometryNodeTree")
    for in_out in ("INPUT", "OUTPUT"):
        group.interface.new_socket(
            "Geometry", in_out=in_out, socket_type="NodeSocketGeometry"
        )
    ground = node(group, "NodeGroupInput").outputs["Geometry"]
    spacing_m = TREE_SPACING * land.tree_height_m
    forest = node(group, "GeometryNodeInputNamedAttribute", {"Name": "forest"})
    points = group.nodes.new("GeometryNodeDistributePointsOnFaces")
    points.distribute_method = "POISSON"
    feed(group, points.inputs["Mesh"], ground)
    feed(group, points.inputs["Distance Min"], spacing_m)
    feed(group, points.inputs["Density Max"], 1.0 / spacing_m**2)
    feed(group, points.inputs["Density Factor"], forest.outputs["Attribute"])
    feed(group, points.inputs["Seed"], seed)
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
        group.links.new(geometry, joined.inputs["Geometry"])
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
