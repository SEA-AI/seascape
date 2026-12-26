"""Islands and coasts: eroded rock and boulders under a forest."""

import math
from collections.abc import Callable, Mapping
from functools import partial
from typing import NamedTuple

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
from seascape.blender.heat import Heat, sheltered
from seascape.blender.houses import TALLEST_M, houses
from seascape.blender.land_heat import bark_skin, canopy_skin, ground_skin, tree_tone
from seascape.config import Land, Scenario, substream
from seascape.physics import earth, terrain, thermal, trees

# Judgement: a ledge's height, how much of it is the drop to the next, and how far the
# rock's relief bends it off the level.
LEDGE_M = 4.0
DROP = 0.35
RELIEF_M = 12.0
# Judgement: how long, wide and deep the blocks between granite's joints are, and how
# the joints lie, about each axis.
JOINT_M = (5.0, 2.0, 1.0)
JOINT_TURN_RAD = (0.2, 0.3, 0.5)
# Judgement: a crack's share of the way to the middle of a block.
CRACK = 0.04
# Judgement: a crack's depth.
CRACK_M = 0.12
# Judgement: the light a crack keeps.
CRACK_SHADE = 0.65
# The dark belt algae and lichen draw above the water. Judgement: its height, how far
# its edge strays, and the light it keeps.
SPLASH_M = 0.5
SPLASH_STRAY_M = 0.3
SPLASH_SHADE = 0.3
# Judgement: how far a stem or a boulder leans about its own X.
LEAN_RAD = 0.05
# Judgement: how many different boulders to split.
BOULDERS = 5
# Judgement: past twice the trees' mean height, what stands around hides little sky.
SHADE_REACH = 2.0
# Judgement: what shades a leaf from the sun is mostly its own crown, this far around it
# over the trees' mean height.
CROWN_REACH = 0.2
# Judgement: how many houses make a village, how far one spreads, the closest two, how
# high over the sea most stand and how far each keeps the trees.
VILLAGE = 15
VILLAGE_M = 40.0
HOUSE_SPACING_M = 12.0
HOUSE_RISE_M = 8.0
YARD_M = 9.0
FOREST = "forest"
HEIGHT = "height_m"

type Surface = Callable[
    [bpy.types.NodeTree, bpy.types.NodeSocket], bpy.types.NodeSocket
]


class Layer(NamedTuple):
    """Things 1 m tall or across, instanced over an island.

    `spacing_m` parts the closest two. `wooded` and `bare` are the shares of the places
    that spacing leaves that hold one, where trees stand and elsewhere.
    """

    found: bpy.types.Collection
    spacing_m: float
    size_m: tuple[float, float]
    wooded: float
    bare: float


class Look(NamedTuple):
    """An island's materials."""

    ground: bpy.types.Material
    stone: bpy.types.Material
    leaf: Mapping[trees.SpeciesName, bpy.types.Material]
    bark: Mapping[trees.SpeciesName, bpy.types.Material]


def add_land(scenario: Scenario, radius_m: float, heat: Heat | None) -> list[float]:
    """Add every island of `scenario`; return how high each can stand, trees included.

    Args:
        scenario: Its land and seed.
        radius_m: Earth's effective radius.
        heat: The LWIR build's surroundings; None in EO.
    """
    if not scenario.land:
        return []
    looks = (
        [_painted()] * len(scenario.land)
        if heat is None
        else [_radiating(land.tree_height_m, heat) for land in scenario.land]
    )
    rocks = _boulders(substream(scenario.seed, "land/boulders"))
    grown = substream(scenario.seed, "land/trees")
    wooded = any(land.tree_cover for land in scenario.land)
    stand, undergrowth = (
        _grown(mix if wooded else {}, grown) for mix in (trees.STAND, trees.BUSHES)
    )
    forests_m2 = sum(land.forest_m2 for land in scenario.land)
    closest_bush_m = math.sqrt(forests_m2 / trees.BUSHES_MAX)
    tops_m = []
    for i, (land, look) in enumerate(zip(scenario.land, looks, strict=True)):
        shape = substream(scenario.seed, f"land/{i}/ground")
        island = _ground(f"land_{i}", land, radius_m, look.ground, shape)
        tall_m = land.tree_height_m
        stones = _collection(f"boulders_{i}", [(rock, [look.stone]) for rock in rocks])
        layers = [
            Layer(
                found=stones,
                spacing_m=terrain.BOULDER_SPACING_M,
                size_m=terrain.BOULDER_M,
                wooded=0.0,
                bare=terrain.BOULDER_COVER,
            )
        ]
        if land.houses:
            _settle(island, land, heat, substream(scenario.seed, f"land/{i}/houses"))
        if land.tree_cover:
            layers += [
                Layer(
                    found=_wood(f"trees_{i}", stand, look),
                    spacing_m=trees.SPACING * tall_m,
                    size_m=(trees.SPREAD[0] * tall_m, trees.SPREAD[1] * tall_m),
                    wooded=1.0,
                    bare=0.0,
                ),
                Layer(
                    found=_wood(f"bushes_{i}", undergrowth, look),
                    spacing_m=max(trees.BUSH_SPACING * tall_m, closest_bush_m),
                    size_m=(
                        trees.BUSH_SPREAD[0] * tall_m,
                        trees.BUSH_SPREAD[1] * tall_m,
                    ),
                    wooded=1.0,
                    bare=trees.BUSH_STRAY * land.tree_cover,
                ),
            ]
        _plant(island, layers, substream(scenario.seed, f"land/{i}/planting"))
        tree_m = trees.SPREAD[1] * tall_m
        tops_m.append(land.height_m + max(tree_m, TALLEST_M if land.houses else 0.0))
    return tops_m


def _painted() -> Look:
    """What an EO camera sees; the same on every island."""
    return Look(
        ground=_material("ground", partial(_floor, rock=_shore, forest=_moss)),
        stone=_material("stone", partial(_boulder, stone=_stone)),
        leaf={
            name: _material(
                f"leaf_{name}",
                partial(
                    _crown,
                    foliage=partial(_matte, ends=kind.leaf_rgb, passed=kind.passed),
                ),
            )
            for name, kind in trees.SPECIES.items()
        },
        bark={
            name: _material(
                f"bark_{name}",
                partial(_lit, surface=partial(_matte, ends=kind.bark_rgb)),
            )
            for name, kind in trees.SPECIES.items()
        },
    )


def _radiating(tree_height_m: float, heat: Heat) -> Look:
    """What an LWIR camera sees, under trees of that mean height."""
    # Judgement: birches keep a conifer's heat balance.
    canopy = thermal.canopy(tree_height_m)
    crown = partial(
        canopy_skin,
        zone=canopy,
        heat=heat,
        name="canopy",
        shade_m=CROWN_REACH * tree_height_m,
    )
    under = partial(_patchy, heat=sheltered(heat), shade_m=SHADE_REACH * tree_height_m)
    rock = partial(under, zone=thermal.ROCK, name="rock")
    floor = partial(under, zone=thermal.SOIL, name="floor")
    leaf = _material("leaf", partial(_crown, foliage=crown))
    bark = _material("bark", partial(bark_skin, zone=canopy, heat=heat, name="bark"))
    return Look(
        ground=_material("ground", partial(_floor, rock=rock, forest=floor)),
        stone=_material("stone", partial(_boulder, stone=rock)),
        leaf=dict.fromkeys(trees.SPECIES, leaf),
        bark=dict.fromkeys(trees.SPECIES, bark),
    )


def _patchy(
    tree: bpy.types.NodeTree,
    normal: bpy.types.NodeSocket,
    zone: thermal.Zone,
    heat: Heat,
    name: str,
    shade_m: float,
) -> bpy.types.NodeSocket:
    """Ground warmest in the patches EO draws darkest."""
    dark = 1.0 - Num(tree, spread(tree, _lichen(tree)))
    return ground_skin(tree, normal, zone, heat, name, shade_m, dark.socket)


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
        "GREATER_THAN", terrain.STRIPPED_M / 2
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
    # A Texture mapping turns what it scales; a Point one would leave every joint along
    # the world's axes:
    # https://docs.blender.org/manual/en/latest/render/shader_nodes/vector/mapping.html
    laid = node(
        tree,
        "ShaderNodeMapping",
        {"Vector": bent, "Rotation": JOINT_TURN_RAD, "Scale": JOINT_M},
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
    strayed = up + (Num(tree, _lichen(tree)) * 2.0 - 1.0) * SPLASH_STRAY_M
    kept = ramp(tree, strayed, (0.0, SPLASH_SHADE), (SPLASH_M, 1.0))
    return _granite(tree, normal, kept)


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
    cracked = ramp(tree, _cracks(tree), (0.0, CRACK_SHADE), (1.0, 1.0))
    shade = cracked * Num(tree, kept)
    colour = vector(tree, "SCALE", _patched(tree, terrain.ROCK_RGB), shade)
    return node(
        tree, "ShaderNodeBsdfDiffuse", {"Color": colour, "Normal": normal}
    ).outputs["BSDF"]


def _moss(
    tree: bpy.types.NodeTree, normal: bpy.types.NodeSocket
) -> bpy.types.NodeSocket:
    """The forest's floor."""
    colours = {"Color": _patched(tree, terrain.FLOOR_RGB), "Normal": normal}
    return node(tree, "ShaderNodeBsdfDiffuse", colours).outputs["BSDF"]


def _patched(
    tree: bpy.types.NodeTree, ends: tuple[tuple[float, ...], tuple[float, ...]]
) -> bpy.types.NodeSocket:
    """Patches between two linear RGBA `ends`."""
    return _mixed(tree, spread(tree, _lichen(tree)), ends)


def _mixed(
    tree: bpy.types.NodeTree,
    share: Operand,
    ends: tuple[tuple[float, ...], tuple[float, ...]],
) -> bpy.types.NodeSocket:
    colour = node(
        tree,
        "ShaderNodeMix",
        {"Factor": share, "A": ends[0], "B": ends[1]},
        data_type="RGBA",
    )
    return colour.outputs["Result"]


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
    """A matte surface mottled between two linear RGBA `ends`, by place and by tree,
    that lets `passed` of what it does not absorb through.
    """
    where = tree.nodes.new("ShaderNodeNewGeometry").outputs["Position"]
    # Judgement: about a boulder's size.
    patches = node(tree, "ShaderNodeTexNoise", {"Vector": where, "Scale": 0.3})
    share = Num(tree, patches.outputs["Factor"]).madd(0.4, tree_tone(tree) * 0.8 - 0.1)
    colours = {"Color": _mixed(tree, share, ends), "Normal": normal}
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
    """The island down to the seabed, in world axes. Each vertex carries its `HEIGHT`
    over the sea, and 1 in `FOREST` where trees stand, else 0.
    """
    x_m, y_m, height = terrain.island(land.width_m, land.depth_m, land.height_m, rng)
    p_land = np.stack(np.meshgrid(x_m, y_m, indexing="ij"), axis=-1).reshape(-1, 2)
    p_world = land.centre_m + p_land @ land.R_world_land.T
    up = height.ravel()
    faces = terrain.quads(*height.shape)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(
        np.column_stack([p_world, up + earth.sea_z_m(*p_world.T, radius_m)]),
        [],
        faces[(up[faces] > -terrain.SEABED_M).any(axis=1)],
        shade_flat=False,
    )
    wooded = terrain.wooded(height, land.tree_cover, rng).ravel()
    for key, values in ((FOREST, wooded), (HEIGHT, up)):
        mesh.attributes.new(key, "FLOAT", "POINT").data.foreach_set(
            "value", values.astype(np.float32)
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
    dry = np.flatnonzero(up > terrain.SPRAY_M)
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


def _grown(
    mix: Mapping[trees.SpeciesName, int], rng: np.random.Generator
) -> list[tuple[trees.SpeciesName, bpy.types.Mesh]]:
    """Trees 1 m tall, `mix` of each species, with a slot for bark, then for leaves."""
    grown = []
    for species, count in mix.items():
        for _ in range(count):
            tree = trees.grow(trees.SPECIES[species], rng)
            mesh = bpy.data.meshes.new(species)
            mesh.from_pydata(tree.points, [], tree.faces, shade_flat=False)
            mesh.normals_split_custom_set_from_vertices(tree.normals)
            for _slot in ("bark", "leaf"):
                mesh.materials.append(None)
            mesh.polygons.foreach_set("material_index", tree.leafy.astype(np.int32))
            grown.append((species, mesh))
    return grown


def _boulders(rng: np.random.Generator) -> list[bpy.types.Mesh]:
    """Boulders 1 m across, with one slot."""
    made = []
    for _ in range(BOULDERS):
        mesh = bpy.data.meshes.new("boulder")
        points, faces = terrain.boulder(rng)
        mesh.from_pydata(points, [], faces)
        mesh.materials.append(None)
        made.append(mesh)
    return made


def _wood(
    name: str,
    grown: list[tuple[trees.SpeciesName, bpy.types.Mesh]],
    look: Look,
) -> bpy.types.Collection:
    return _collection(
        name,
        [(mesh, [look.bark[kind], look.leaf[kind]]) for kind, mesh in grown],
    )


def _collection(
    name: str, parts: list[tuple[bpy.types.Mesh, list[bpy.types.Material]]]
) -> bpy.types.Collection:
    """An object for each mesh and the materials of its slots, in a collection the scene
    does not hold. Islands share the meshes, so the materials are the object's.
    """
    found = bpy.data.collections.new(name)
    for mesh, materials in parts:
        obj = bpy.data.objects.new(f"{name}_{mesh.name}", mesh)
        for slot, material in zip(obj.material_slots, materials, strict=True):
            slot.link = "OBJECT"
            slot.material = material
        found.objects.link(obj)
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
    wooded = _named(group, FOREST)
    # Numerics: a cell's corners can stand either side of the shore, so it is read at
    # each stem.
    dry = _named(group, HEIGHT).op("GREATER_THAN", terrain.SPRAY_M)
    joined = group.nodes.new("GeometryNodeJoinGeometry")
    feed(group, joined.inputs["Geometry"], ground)
    for layer in layers:
        points = node(
            group,
            "GeometryNodeDistributePointsOnFaces",
            {
                "Mesh": ground,
                "Distance Min": layer.spacing_m,
                "Density Max": 1.0 / layer.spacing_m**2,
                "Density Factor": wooded * (layer.wooded - layer.bare) + layer.bare,
                "Seed": int(rng.integers(2**31)),
            },
            distribute_method="POISSON",
        )
        pick = node(
            group,
            "GeometryNodeCollectionInfo",
            {"Collection": layer.found, "Separate Children": True},
        )
        turn = _drawn(group, 0.0, 2.0 * math.pi, rng)
        tilt = _drawn(group, -LEAN_RAD, LEAN_RAD, rng)
        size_m = _drawn(group, *layer.size_m, rng)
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


def _named(group: bpy.types.NodeTree, name: str) -> Num:
    """The mesh's own `name`, a float."""
    kept = node(
        group, "GeometryNodeInputNamedAttribute", {"Name": name}, data_type="FLOAT"
    )
    return Num(group, kept.outputs["Attribute"])


def _drawn(
    group: bpy.types.NodeTree, low: float, high: float, rng: np.random.Generator
) -> bpy.types.NodeSocket:
    """A value for each point, uniform from `low` to `high`."""
    drawn = node(
        group,
        "FunctionNodeRandomValue",
        {"Min": low, "Max": high, "Seed": int(rng.integers(2**31))},
        data_type="FLOAT",
    )
    return drawn.outputs["Value"]
