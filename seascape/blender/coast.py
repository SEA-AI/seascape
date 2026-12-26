"""A real coast around the ownship: its ground, woods, town and far hills."""

import math
from collections.abc import Sequence
from functools import partial

import bpy
import numpy as np

from seascape.assets import coasts as library
from seascape.blender.buildings import add_buildings
from seascape.blender.heat import Heat, emission, reflecting, sheltered
from seascape.blender.land import (
    FOREST,
    YARD,
    Island,
    boulder_meshes,
    canopy,
    ground,
    grown_woods,
    lit,
    material,
    matte,
    painted,
    plant,
    radiating,
    stones,
    wood,
)
from seascape.blender.rigs import View
from seascape.blender.vessels import Footprint as Hull
from seascape.blender.vessels import OverlapError
from seascape.config import Coast, Scenario, substream
from seascape.physics import coasts, sight, terrain, thermal, trees

# Judgement: hedgerow and garden trees, over the places a wood would fill.
FIELD_TREES = 0.06
# Judgement: grass and crops, linear, from the darkest to the lightest.
FIELD_RGB = ((0.05, 0.075, 0.02, 1.0), (0.15, 0.145, 0.055, 1.0))


def add_coast(
    scenario: Scenario,
    coast: Coast,
    radius_m: float,
    heat: Heat | None,
    hulls: Sequence[Hull],
    views: Sequence[View] | None = None,
) -> list[float]:
    """Add `coast`; return how high its ground with trees, its walls and its
    hills stand.

    Args:
        scenario: Its seed and sky.
        coast: The one its place has.
        radius_m: Earth's effective radius.
        heat: The LWIR build's surroundings; None in EO.
        hulls: What must stay afloat, in every frame.
        views: Plant only what these see, and what shades it; None plants it all.

    Raises:
        OverlapError: Nowhere on its water keeps every hull off the land.
    """
    seed = scenario.seed
    chart = library.load(coast.chart)
    spot = coasts.spot(
        chart,
        coast.range_m,
        math.radians(coast.bearing_deg),
        [(hull.radius_m, hull.p_world_m) for hull in hulls],
        substream(seed, "coast/spot"),
    )
    if spot is None:
        raise OverlapError(
            f"no water off {coast.chart} has a shore at {coast.range_m:.0f} m and keeps"
            " every hull afloat: take a shorter range_m or bring the objects nearer"
        )
    tall_m = coast.tree_height_m
    look = painted() if heat is None else radiating(tall_m, heat)
    land = coasts.ground(chart, substream(seed, "coast/ground"))
    obj, hill = ground(
        "coast",
        (land.x_m, land.x_m, land.up_m),
        spot,
        radius_m,
        {FOREST: land.wooded, YARD: land.built},
        look.ground,
    )
    grown = grown_woods(coast.woods, substream(seed, "coast/trees"))
    forest_m2 = land.wooded.sum() * hill.cell_m**2
    layers = [
        stones(
            "coast",
            boulder_meshes(substream(seed, "coast/boulders")),
            look,
            coast.boulders,
        ),
        *wood(
            "coast",
            grown,
            look,
            tall_m,
            math.sqrt(forest_m2 / trees.BUSHES_MAX),
            trees.WOODS[coast.woods].stray,
        ),
    ]
    island = Island(obj, hill, layers, substream(seed, "coast/planting"))
    plant([island], scenario.sky, heat, views)
    draws = substream(seed, "coast/buildings")
    town = [coasts.founded(s, land, spot, radius_m, draws) for s in chart.structures]
    style = library.library()[coast.chart].style
    add_buildings("coast_town", town, style, heat and sheltered(heat), draws)
    first = next(iter(trees.WOODS[coast.woods].stand))
    leaf_rgb = trees.SPECIES[first].leaf_rgb
    skins = (
        look.ground,
        _far("far_canopy", leaf_rgb, thermal.canopy(tall_m), heat),
        _far("far_fields", FIELD_RGB, thermal.SOIL, heat),
    )
    hills, far_hill, far_m = _hills(chart, spot, radius_m, skins)
    far = chart.far
    places = np.where(far.cover == coasts.TREES, 1.0, FIELD_TREES)[~far.sea].sum()
    closest_m = math.sqrt(places * far.cell_m**2 / trees.FAR_MAX)
    layer = canopy("coast_hills", grown[0], look, tall_m, closest_m, FIELD_TREES)
    planting = substream(seed, "coast/hills")
    plant([Island(hills, far_hill, [layer], planting)], scenario.sky, heat, views)
    return [
        float(land.up_m.max()) + trees.SPREAD[1] * tall_m,
        *(b.ground_m + b.height_m for b in town),
        far_m + trees.SPREAD[1] * tall_m,
    ]


def _hills(
    chart: coasts.Chart,
    spot: coasts.Spot,
    radius_m: float,
    skins: tuple[bpy.types.Material, bpy.types.Material, bpy.types.Material],
) -> tuple[bpy.types.Object, sight.Hill, float]:
    """The land around the chart's square, its grid, and its summit's height. Its skin
    is bare ground's, or a forest's or fields' where its cover is those.
    """
    far = chart.far
    middles_m = far.middles_m
    p_chart = np.stack(np.meshgrid(middles_m, middles_m, indexing="ij"), axis=-1)
    # A cell further in, or its slope up from the seabed shows as a strip of water:
    # test_no_water_parts_the_square_from_the_land_around_it.
    outside = np.abs(p_chart).max(axis=-1) > chart.half_m - far.cell_m
    dry_m = np.maximum(far.ground_m, coasts.SHORE_M)
    up_m = np.where(far.sea | ~outside, -terrain.SEABED_M, dry_m)
    dry = up_m > 0.0
    wooded = dry & (far.cover == coasts.TREES)
    grid = middles_m, middles_m, up_m
    masks = {FOREST: wooded, YARD: ~dry}
    obj, hill = ground("coast_hills", grid, spot, radius_m, masks, skins[0])
    corners = np.empty(4 * len(obj.data.polygons), np.int32)
    obj.data.polygons.foreach_get("vertices", corners)
    worn = np.zeros(len(obj.data.polygons), np.int32)
    covers = far.cover == coasts.TREES, np.isin(far.cover, coasts.FIELDS)
    for slot, cover in enumerate(covers, start=1):
        obj.data.materials.append(skins[slot])
        worn[cover.ravel()[corners.reshape(-1, 4)].mean(axis=1) >= 1 / 2] = slot
    obj.data.polygons.foreach_set("material_index", worn)
    return obj, hill, float(up_m.max())


def _far(
    name: str,
    ends: tuple[trees.Rgba, trees.Rgba],
    zone: thermal.Zone,
    heat: Heat | None,
) -> bpy.types.Material:
    """Leaves or grass too far to tell apart, between two linear RGBA `ends`."""
    if heat is None:
        return material(name, partial(lit, surface=partial(matte, ends=ends)))
    return material(
        name,
        lambda tree: reflecting(
            tree, emission(tree, zone, heat, name), zone.emissivity, None
        ),
    )
