"""Islands and coasts: eroded rock and boulders under a forest."""

import math
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from typing import NamedTuple

import bpy
import cv2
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
from seascape.blender.faces import floats
from seascape.blender.heat import Heat, sheltered
from seascape.blender.houses import houses
from seascape.blender.land_heat import bark_skin, canopy_skin, ground_skin, tree_tone
from seascape.blender.rigs import View, framed
from seascape.config import Land, Scenario, Sky, substream
from seascape.physics import earth, sight, terrain, thermal, trees

# Judgement: a ledge's height, how much of it is the drop to the next, and how far the
# rock's relief bends it off the level.
LEDGE_M = 4.0
DROP = 0.35
RELIEF_M = 12.0
# Judgement: how long, wide and deep the blocks between granite's joints are, and how
# the joints lie, about each axis.
JOINT_M = (5.0, 2.0, 1.0)
JOINT_TURN_RAD = (0.2, 0.3, 0.5)
# Judgement: a crack's share of the way to the middle of a block, its depth, and the
# light it keeps.
CRACK = 0.04
CRACK_M = 0.12
CRACK_SHADE = 0.65
# The dark belt above the water: algae and lichen on rock, or wet shingle. Judgement:
# its height, how far its edge strays, and the light it keeps.
SPLASH_M = 0.5
SPLASH_STRAY_M = 0.3
SPLASH_SHADE = 0.3
# Judgement: the lumps feet and waves leave in shingle and turf, and how high they are.
LUMPS_PER_M = 0.8
LUMP_M = 0.25
# Judgement: the weed the last tides left: how high over the sea it lies, half its
# width, and the light it keeps.
STRAND_M = 1.3
STRAND_HALF_M = 0.2
STRAND_SHADE = 0.55
# Judgement: where a noise of 0 to 1 is under this, gardens and verges take a town's
# ground: a quarter of it.
VERGES = 0.35
LEAN_RAD = 0.05
BOULDERS = 5
# Judgement: past twice the trees' mean height, what stands around hides little sky.
SHADE_REACH = 2.0
# Judgement: what shades a leaf from the sun is mostly its own crown, this far around it
# over the trees' mean height.
CROWN_REACH = 0.2
HOUSE_TURN_RAD = 0.4
# Judgement: how far a camera moves before the hills are tested again. With a hill 1 km
# off, a step moves its sight line 250 m behind it by 5 m at most.
EYE_STEP_M = 20.0
# Judgement: how many points of a shadow's edge are tested against the hills. Under a
# sun at 5 deg, a tree 60 m above the sea is tested every 45 m.
SHADOW_STEPS = 16
# Judgement: under 1 by more than single precision loses between three corners at 1.
ALL_HIDDEN = 0.999
FOREST = "forest"
HEIGHT = "height_m"
YARD = "yard"
BEACH = "beach"

type Grown = list[tuple[trees.SpeciesName, bpy.types.Mesh]]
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

    @property
    def hidden(self) -> str:
        """The ground attribute that is 1 where no view needs this layer; without it,
        all of it stands.
        """
        return f"hidden_{self.found.name}"


class Island(NamedTuple):
    """Bare ground, and what will grow on it."""

    obj: bpy.types.Object
    hill: sight.Hill
    layers: list[Layer]
    rng: np.random.Generator


class Look(NamedTuple):
    """An island's materials."""

    ground: bpy.types.Material
    stone: bpy.types.Material
    leaf: Mapping[trees.SpeciesName, bpy.types.Material]
    bark: Mapping[trees.SpeciesName, bpy.types.Material]


def add_land(
    scenario: Scenario,
    radius_m: float,
    heat: Heat | None,
    views: Sequence[View] | None = None,
) -> list[float]:
    """Add every island of `scenario`; return how high each can stand, trees
    included; no house stands taller.

    Args:
        scenario: Its land and seed.
        radius_m: Earth's effective radius.
        heat: The LWIR build's surroundings; None in EO.
        views: Plant only what these see, and what shades it; None plants it all.
    """
    if not scenario.land:
        return []
    looks = (
        [painted()] * len(scenario.land)
        if heat is None
        else [radiating(land.tree_height_m, heat) for land in scenario.land]
    )
    rocks = boulder_meshes(substream(scenario.seed, "land/boulders"))
    grown = {
        name: grown_woods(trees.WOODS[name], substream(scenario.seed, "land/trees"))
        for name in dict.fromkeys(
            land.woods for land in scenario.land if land.tree_cover
        )
    }
    kinds = []
    if any(land.houses for land in scenario.land):
        lee = None if heat is None else sheltered(heat)
        kinds = houses(lee, substream(scenario.seed, "land/houses"))
    forests_m2 = sum(land.forest_m2 for land in scenario.land)
    closest_bush_m = trees.spacing_m(forests_m2, trees.BUSHES_MAX)
    tops_m = []
    islands: list[Island] = []
    for i, (land, look) in enumerate(zip(scenario.land, looks, strict=True)):
        shape = substream(scenario.seed, f"land/{i}/ground")
        settling = substream(scenario.seed, f"land/{i}/houses")
        obj, hill, sites = _island(
            f"land_{i}", land, radius_m, look.ground, shape, settling
        )
        _house(f"house_land_{i}", kinds, sites, land, settling)
        tall_m = land.tree_height_m
        layers = [stones(str(i), rocks, look, terrain.BOULDER_COVER)]
        if land.tree_cover:
            stray = trees.WOODS[land.woods].stray * land.tree_cover
            layers += wood(
                str(i), grown[land.woods], look, tall_m, closest_bush_m, stray
            )
        planting = substream(scenario.seed, f"land/{i}/planting")
        islands.append(Island(obj, hill, layers, planting))
        tops_m.append(land.height_m + trees.SPREAD[1] * tall_m)
    plant(islands, scenario.sky, heat, views)
    return tops_m


def plant(
    islands: Sequence[Island],
    sky: Sky,
    heat: Heat | None,
    views: Sequence[View] | None,
) -> None:
    """Grow each island's layers: only what `views` see, or what shades it, if given."""
    if views is not None:
        shines = heat is None and sky.sun_elevation_deg is not None and sky.sun_up
        _hide(islands, views, sky.sun_vector if shines else None)
    for island in islands:
        _plant(island.obj, island.layers, island.rng)


def stones(name: str, rocks: list[bpy.types.Mesh], look: Look, cover: float) -> Layer:
    """Boulders on `cover` of the places for one on bare rock."""
    return Layer(
        found=_collection(f"boulders_{name}", [(rock, [look.stone]) for rock in rocks]),
        spacing_m=terrain.BOULDER_SPACING_M,
        size_m=terrain.BOULDER_M,
        wooded=0.0,
        bare=cover,
    )


def wood(
    name: str,
    grown: tuple[Grown, Grown],
    look: Look,
    tall_m: float,
    closest_bush_m: float,
    stray: float,
) -> list[Layer]:
    """A forest `tall_m` on average, of `grown`'s trees over its bushes, which `stray`
    onto that share of the open ground.
    """
    stand, undergrowth = grown
    return [
        treetops(name, stand, look, tall_m),
        Layer(
            found=_wood(f"bushes_{name}", undergrowth, look),
            spacing_m=max(trees.BUSH_SPACING * tall_m, closest_bush_m),
            size_m=(trees.BUSH_SPREAD[0] * tall_m, trees.BUSH_SPREAD[1] * tall_m),
            wooded=1.0,
            bare=stray,
        ),
    ]


def treetops(
    name: str,
    stand: Grown,
    look: Look,
    tall_m: float,
    closest_m: float = 0.0,
    stray: float = 0.0,
) -> Layer:
    """A forest's trees alone, at least `closest_m` apart, on `stray` of the open
    ground's places too.
    """
    return Layer(
        found=_wood(f"trees_{name}", stand, look),
        spacing_m=max(trees.SPACING * tall_m, closest_m),
        size_m=(trees.SPREAD[0] * tall_m, trees.SPREAD[1] * tall_m),
        wooded=1.0,
        bare=stray,
    )


def painted(shore: terrain.Shore = "rock") -> Look:
    """What an EO camera sees."""
    moss = partial(_mottled, ends=terrain.FLOOR_RGB)
    if shore == "rock":
        floor = partial(_floor, rock=_shore, turf=moss, forest=moss)
    else:
        turf = partial(_mottled, ends=terrain.FIELD_RGB)
        paving = partial(_mottled, ends=terrain.PAVING_RGB)
        floor = partial(_downs, shingle=_shingle, turf=turf, paving=paving, forest=moss)
    return Look(
        ground=material("ground", floor),
        stone=material("stone", partial(_boulder, stone=_stone)),
        leaf={
            name: material(
                f"leaf_{name}",
                partial(
                    crown,
                    foliage=partial(matte, ends=kind.leaf_rgb, passed=kind.passed),
                ),
            )
            for name, kind in trees.SPECIES.items()
        },
        bark={
            name: material(
                f"bark_{name}",
                partial(lit, surface=partial(matte, ends=kind.bark_rgb)),
            )
            for name, kind in trees.SPECIES.items()
        },
    )


def radiating(tree_height_m: float, heat: Heat, shore: terrain.Shore = "rock") -> Look:
    """What an LWIR camera sees, under trees of that mean height. Limitation:
    broadleaves keep a conifer's heat balance,
    https://github.com/SEA-AI/seascape/issues/657.
    """
    canopy = thermal.canopy(tree_height_m)
    leaves = partial(
        canopy_skin,
        zone=canopy,
        heat=heat,
        name="canopy",
        shade_m=CROWN_REACH * tree_height_m,
    )
    under = partial(_patchy, shade_m=SHADE_REACH * tree_height_m)
    rock = partial(under, zone=thermal.ROCK, heat=heat, name="rock")
    shingle = partial(under, zone=thermal.SHINGLE, heat=heat, name="shingle")
    paving = partial(under, zone=thermal.PAVING, heat=sheltered(heat), name="paving")
    turf = partial(under, zone=thermal.SOIL, heat=heat, name="turf")
    floor = partial(under, zone=thermal.SOIL, heat=sheltered(heat), name="floor")
    leaf = material("leaf", partial(crown, foliage=leaves))
    bark = material("bark", partial(bark_skin, zone=canopy, heat=heat, name="bark"))
    return Look(
        ground=material(
            "ground",
            partial(_floor, rock=rock, turf=turf, forest=floor)
            if shore == "rock"
            else partial(
                _downs, shingle=shingle, turf=turf, paving=paving, forest=floor
            ),
        ),
        stone=material("stone", partial(_boulder, stone=rock)),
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


def material(
    name: str, surface: Callable[[bpy.types.NodeTree], bpy.types.NodeSocket]
) -> bpy.types.Material:
    """A material whose nodes `surface` makes."""
    material = bpy.data.materials.new(name)
    tree = material.node_tree
    tree.nodes.clear()
    node(tree, "ShaderNodeOutputMaterial", {"Surface": surface(tree)})
    return material


def _floor(
    tree: bpy.types.NodeTree, rock: Surface, turf: Surface, forest: Surface
) -> bpy.types.NodeSocket:
    """Bare rock under patches of turf, and the forest's floor, their borders ragged."""
    where = tree.nodes.new("ShaderNodeNewGeometry").outputs["Position"]
    # Judgement: the border strays by tufts and boulders, a metre or so across.
    tufts = node(tree, "ShaderNodeTexNoise", {"Vector": where, "Scale": 1.0})
    share = Num(tree, attribute(tree, FOREST).outputs["Factor"])
    # Judgement: turf and heath cover half of the bare rock, in patches metres across.
    patches = node(
        tree, "ShaderNodeTexNoise", {"Vector": where, "Scale": 0.15, "Detail": 4.0}
    )
    grown = Num(tree, patches.outputs["Factor"]).op("GREATER_THAN", 0.5)
    above = Num(tree, attribute(tree, HEIGHT).outputs["Factor"]).op(
        "GREATER_THAN", terrain.TURF_M
    )
    wooded = (share + tufts.outputs["Factor"]).op("GREATER_THAN", 1.0)
    normal = _ledges(tree)
    bare = mix_shader(
        tree, (grown * above).socket, rock(tree, normal), turf(tree, normal)
    )
    return mix_shader(tree, wooded.socket, bare, forest(tree, normal))


def _downs(
    tree: bpy.types.NodeTree,
    shingle: Surface,
    turf: Surface,
    paving: Surface,
    forest: Surface,
) -> bpy.types.NodeSocket:
    """A beach under grass, a town's paving between its gardens, and the forest's
    floor, their borders ragged.
    """
    where = tree.nodes.new("ShaderNodeNewGeometry").outputs["Position"]
    # Judgement: a border strays by tufts 2.5 m across, over the middle half of its
    # mask's fade.
    tufts = node(
        tree, "ShaderNodeTexNoise", {"Vector": where, "Scale": 0.4, "Detail": 4.0}
    )
    stray = Num(tree, spread(tree, tufts.outputs["Factor"])) * 0.5 + 0.25
    # Judgement: gardens and streets alternate over some 15 m.
    plots = node(tree, "ShaderNodeTexNoise", {"Vector": where, "Scale": 0.06})
    paved = Num(tree, spread(tree, plots.outputs["Factor"])).op("GREATER_THAN", VERGES)

    def over(name: str) -> Num:
        return Num(tree, attribute(tree, name).outputs["Factor"]).op(
            "GREATER_THAN", stray
        )

    lumps = _lumps(tree)
    ground = mix_shader(
        tree, over(BEACH).socket, turf(tree, lumps), shingle(tree, lumps)
    )
    ground = mix_shader(tree, (over(YARD) * paved).socket, ground, lit(tree, paving))
    return mix_shader(tree, over(FOREST).socket, ground, forest(tree, lumps))


def _lumps(tree: bpy.types.NodeTree) -> bpy.types.NodeSocket:
    """The normal of ground feet and waves have turned over."""
    where = tree.nodes.new("ShaderNodeNewGeometry").outputs["Position"]
    lumps = node(
        tree,
        "ShaderNodeTexNoise",
        {"Vector": where, "Scale": LUMPS_PER_M, "Detail": 6.0, "Roughness": 0.6},
    )
    bump = node(
        tree,
        "ShaderNodeBump",
        {"Height": lumps.outputs["Factor"], "Distance": LUMP_M},
    )
    return bump.outputs["Normal"]


def _boulder(tree: bpy.types.NodeTree, stone: Surface) -> bpy.types.NodeSocket:
    return stone(tree, _ledges(tree))


def _ledges(tree: bpy.types.NodeTree) -> bpy.types.NodeSocket:
    """The normal of rock broken into ledges, cracks and grit."""
    where = tree.nodes.new("ShaderNodeNewGeometry").outputs["Position"]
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


def _shingle(
    tree: bpy.types.NodeTree, normal: bpy.types.NodeSocket
) -> bpy.types.NodeSocket:
    """Pebbles, dark where the sea wets them and along the tide's line of weed."""
    up = Num(tree, attribute(tree, HEIGHT).outputs["Factor"])
    off = (up + _stray_m(tree) - STRAND_M).op("ABSOLUTE")
    weed = ramp(tree, off, (0.0, STRAND_SHADE), (STRAND_HALF_M, 1.0))
    shade = Num(tree, _splashed(tree)) * weed
    return _mottled(tree, normal, terrain.SHINGLE_RGB, shade)


def _shore(
    tree: bpy.types.NodeTree, normal: bpy.types.NodeSocket
) -> bpy.types.NodeSocket:
    """Granite, dark in a ragged belt where the sea wets it."""
    return _granite(tree, normal, _splashed(tree))


def _splashed(tree: bpy.types.NodeTree) -> bpy.types.NodeSocket:
    """The light ground keeps for being wet, over dry ground's."""
    up = Num(tree, attribute(tree, HEIGHT).outputs["Factor"])
    return ramp(tree, up + _stray_m(tree), (0.0, SPLASH_SHADE), (SPLASH_M, 1.0))


def _stray_m(tree: bpy.types.NodeTree) -> Num:
    """How far the sea's marks on a shore stray from their height."""
    return (Num(tree, _lichen(tree)) * 2.0 - 1.0) * SPLASH_STRAY_M


def _lichen(tree: bpy.types.NodeTree) -> bpy.types.NodeSocket:
    where = tree.nodes.new("ShaderNodeNewGeometry").outputs["Position"]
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
    return _mottled(tree, normal, terrain.ROCK_RGB, shade)


def _mottled(
    tree: bpy.types.NodeTree,
    normal: bpy.types.NodeSocket,
    ends: tuple[tuple[float, ...], tuple[float, ...]],
    kept: Operand = 1.0,
) -> bpy.types.NodeSocket:
    """Matte ground in patches between two linear RGBA `ends`, `kept` of their light."""
    patched = _mixed(tree, spread(tree, _lichen(tree)), ends)
    colours = {"Color": vector(tree, "SCALE", patched, kept), "Normal": normal}
    return node(tree, "ShaderNodeBsdfDiffuse", colours).outputs["BSDF"]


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


def lit(tree: bpy.types.NodeTree, surface: Surface) -> bpy.types.NodeSocket:
    """`surface` facing the way its mesh does."""
    return surface(tree, tree.nodes.new("ShaderNodeNewGeometry").outputs["Normal"])


def crown(tree: bpy.types.NodeTree, foliage: Surface) -> bpy.types.NodeSocket:
    """`foliage` lit the way a spray's needles face, whichever side is in view."""
    geometry = tree.nodes.new("ShaderNodeNewGeometry").outputs
    outward = 1.0 - 2.0 * Num(tree, geometry["Backfacing"])
    return foliage(tree, vector(tree, "SCALE", geometry["Normal"], outward))


def matte(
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


def _island(
    name: str,
    land: Land,
    radius_m: float,
    material: bpy.types.Material,
    rng: np.random.Generator,
    settling: np.random.Generator,
) -> tuple[bpy.types.Object, sight.Hill, np.ndarray]:
    """The island down to the seabed, in world axes, its grid, and its houses' floors
    (N, 3).
    Each vertex carries its `HEIGHT` over the sea, 1 in `FOREST` where trees stand and 1
    in `YARD` around a house, else 0.
    """
    x_m, y_m, height = terrain.island(land.width_m, land.depth_m, land.height_m, rng)
    wooded = terrain.wooded(height, land.tree_cover, rng)
    sites, lift_m, yard = terrain.settled(
        x_m, y_m, height, wooded, land.houses, settling
    )
    masks = {FOREST: wooded & ~yard, YARD: yard}
    pose = land.centre_m, land.R_world_land
    obj, hill = ground(name, (x_m, y_m, height), pose, radius_m, masks, material)
    n = len(obj.data.vertices)
    points = floats(obj.data.vertices, "co", 3 * n).reshape(-1, 3)
    return obj, hill, points[sites] + lift_m[:, None] * [0.0, 0.0, 1.0]


def ground(
    name: str,
    grid: tuple[np.ndarray, np.ndarray, np.ndarray],
    pose: tuple[tuple[float, float], np.ndarray],
    radius_m: float,
    masks: Mapping[str, np.ndarray],
    material: bpy.types.Material,
) -> tuple[bpy.types.Object, sight.Hill]:
    """Ground down to the seabed, in world axes, and its grid. Each vertex carries its
    `HEIGHT` over the sea.

    Args:
        name: The object's.
        grid: x (N,) and y (M,) in the ground's own frame, and its height over the sea
            (N, M).
        pose: That frame's origin and rotation (2, 2) in world.
        radius_m: Earth's effective radius.
        masks: (N, M) each, by the attribute that carries 1 where it holds.
        material: Its skin.
    """
    x_m, y_m, height = grid
    p_world_land, R_world_land = pose
    p_land = np.stack(np.meshgrid(x_m, y_m, indexing="ij"), axis=-1).reshape(-1, 2)
    p_world = p_world_land + p_land @ R_world_land.T
    up = height.ravel()
    points = np.column_stack([p_world, up + earth.sea_z_m(*p_world.T, radius_m)])
    faces = terrain.quads(*height.shape)
    faces = faces[(up[faces] > -terrain.SEABED_M).any(axis=1)]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(points.tolist(), [], faces.tolist(), shade_flat=False)
    for key, values in (*masks.items(), (HEIGHT, height)):
        mesh.attributes.new(key, "FLOAT", "POINT").data.foreach_set(
            "value", values.ravel().astype(np.float32)
        )
    mesh.materials.append(material)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    hill = sight.Hill(
        x_m, y_m, points[:, 2].reshape(height.shape), p_world_land, R_world_land
    )
    return obj, hill


def _hide(
    islands: Sequence[Island],
    views: Sequence[View],
    sun: tuple[float, float, float] | None,
) -> None:
    """Set `layer.hidden` to 1 where the layer's tallest, and its shadow, would be out
    of every frame or behind the hills, and too far to shade anything seen.

    Every eye is raised to the highest view's, which hides less. What hides a layer
    hides every lower one, so each looks only where the next taller is seen.

    Args:
        islands: Each with what grows on it.
        views: Every camera's pose in every frame.
        sun: The unit vector towards a sun that casts shadows; None casts none.
    """
    highest_m = max(view.matrix.translation.z for view in views)
    eyes: list[np.ndarray] = []
    for view in views:
        eye = np.array([*view.matrix.translation.xy, highest_m])
        if all(np.linalg.norm(eye - e) > EYE_STEP_M for e in eyes):
            eyes.append(eye)
    skylines = [sight.Skyline(eye, [island.hill for island in islands]) for eye in eyes]
    for obj, hill, layers, _ in islands:
        n = len(obj.data.vertices)
        ground = floats(obj.data.vertices, "co", 3 * n).reshape(-1, 3)
        up_m = floats(obj.data.attributes[HEIGHT].data, "value", n)
        seen = up_m > 0.0
        for layer in sorted(layers, key=lambda layer: -layer.size_m[1]):
            tallest_m = layer.size_m[1]
            tops = ground.copy()
            tops[:, 2] += tallest_m
            ends = tops.copy()
            if sun is not None:
                over_sea_m = np.maximum(up_m, 0.0) + tallest_m
                ends -= np.outer(over_sea_m / sun[2], sun)
            seen[seen] = _shown(views, skylines, tops[seen], ends[seen])
            unseen = np.uint8(~seen).reshape(hill.z_m.shape)
            cells = cv2.distanceTransform(unseen, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
            hidden = cells * hill.cell_m > SHADE_REACH * tallest_m
            kept = obj.data.attributes.new(layer.hidden, "FLOAT", "POINT")
            kept.data.foreach_set("value", hidden.ravel().astype(np.float32))


def _shown(
    views: Sequence[View],
    skylines: Sequence[sight.Skyline],
    starts: np.ndarray,
    ends: np.ndarray,
) -> np.ndarray:
    """Which lines from `starts` to `ends`, (N, 3) each, cross any view's frame and
    clear the hills somewhere.
    """
    outside = np.arange(len(starts))
    for view in views:
        outside = outside[~framed(view, starts[outside], ends[outside])]
    shown = np.ones(len(starts), dtype=bool)
    shown[outside] = False
    behind = np.flatnonzero(shown)
    steps = SHADOW_STEPS if np.any(starts != ends) else 1
    for skyline in skylines:
        for along in np.linspace(0.0, 1.0, steps):
            points = starts[behind] + along * (ends[behind] - starts[behind])
            behind = behind[~skyline.clears(points)]
    shown[behind] = False
    return shown


def _house(
    name: str,
    kinds: list[bpy.types.Mesh],
    sites: np.ndarray,
    land: Land,
    rng: np.random.Generator,
) -> None:
    """Stand one of `kinds` at each of `sites` (N, 3), in world."""
    for site in sites:
        house = bpy.data.objects.new(name, kinds[rng.integers(len(kinds))])
        house.location = site
        turn = rng.normal(scale=HOUSE_TURN_RAD)
        house.rotation_euler.z = angles.yaw(land.bearing_deg) + turn
        bpy.context.scene.collection.objects.link(house)


def grown_woods(woods: trees.Woods, rng: np.random.Generator) -> tuple[Grown, Grown]:
    """Its trees and its bushes."""
    return grown_trees(woods.stand, rng), grown_trees(woods.bushes, rng)


def grown_trees(
    mix: Mapping[trees.SpeciesName, int], rng: np.random.Generator
) -> Grown:
    """Trees 1 m tall, `mix` of each species, with a slot for bark, then for leaves."""
    grown = []
    for species, count in mix.items():
        for _ in range(count):
            mesh = tree_mesh(species, trees.grow(trees.SPECIES[species], rng))
            grown.append((species, mesh))
    return grown


def tree_mesh(name: str, tree: trees.Tree) -> bpy.types.Mesh:
    """`tree` with a slot for bark, then for leaves."""
    mesh = bpy.data.meshes.new(name)
    # As lists: from_pydata walks its arguments in Python, slowly over arrays.
    # https://docs.blender.org/api/current/bpy.types.Mesh.html
    mesh.from_pydata(tree.points.tolist(), [], tree.faces.tolist(), shade_flat=False)
    mesh.normals_split_custom_set_from_vertices(tree.normals.tolist())
    for _slot in ("bark", "leaf"):
        mesh.materials.append(None)
    mesh.polygons.foreach_set("material_index", tree.leafy.astype(np.int32))
    return mesh


def boulder_meshes(rng: np.random.Generator) -> list[bpy.types.Mesh]:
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
    grown: Grown,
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
    """Instance `layers` over the island's dry ground, clear of its yards and
    beaches.
    """
    group = bpy.data.node_groups.new(f"{island.name}_planting", "GeometryNodeTree")
    for in_out in ("INPUT", "OUTPUT"):
        group.interface.new_socket(
            "Geometry", in_out=in_out, socket_type="NodeSocketGeometry"
        )
    ground = node(group, "NodeGroupInput").outputs["Geometry"]
    wooded = _named(group, FOREST)
    dry = _named(group, HEIGHT).op("GREATER_THAN", terrain.SPRAY_M)
    open_ground = dry
    for mask in (YARD, BEACH):
        open_ground *= _named(group, mask).op("LESS_THAN", 0.5)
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
                "Selection": open_ground
                * _named(group, layer.hidden).op("LESS_THAN", ALL_HIDDEN),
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
