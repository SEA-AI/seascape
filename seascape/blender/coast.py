"""A real coast around the ownship: its ground, woods, town and far hills."""

import math
from collections.abc import Sequence
from functools import partial

import bpy
import numpy as np

from seascape.assets import coasts as library
from seascape.blender.buildings import add_buildings
from seascape.blender.heat import Heat, emission, reflecting
from seascape.blender.land import (
    FOREST,
    YARD,
    Island,
    Look,
    boulder_meshes,
    ground,
    grown_trees,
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
from seascape.physics import coasts, earth, terrain, thermal, trees
from seascape.physics.buildings import Footprint


def add_coast(
    scenario: Scenario,
    coast: Coast,
    radius_m: float,
    heat: Heat | None,
    hulls: Sequence[Hull],
    views: Sequence[View] | None = None,
) -> list[float]:
    """Add `coast`; return how high it can stand, trees and buildings included.

    Args:
        scenario: Its seed and sky.
        coast: The one its place has.
        radius_m: Earth's effective radius.
        heat: The LWIR build's surroundings; None in EO.
        hulls: What must stay afloat, in every frame.
        views: Plant only what these see, and what shades it, and draw buildings outside
            them as plain blocks; None draws it all.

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
    grown = substream(seed, "coast/trees")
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
            (grown_trees(trees.STAND, grown), grown_trees(trees.BUSHES, grown)),
            look,
            tall_m,
            math.sqrt(forest_m2 / trees.BUSHES_MAX),
            trees.BUSH_STRAY,
        ),
    ]
    island = Island(obj, hill, layers, substream(seed, "coast/planting"))
    plant([island], scenario.sky, heat, views)
    draws = substream(seed, "coast/buildings")
    town = [_founded(s, land, spot, radius_m, draws) for s in chart.structures]
    style = library.library()[coast.chart].style
    built = add_buildings("coast_town", town, style, heat, draws, views)
    far_m = _hills(chart, spot, radius_m, look, tall_m, heat)
    return [
        float(land.up_m.max()) + trees.SPREAD[1] * tall_m,
        max(corner[2] for corner in built.bound_box),
        far_m,
    ]


def _founded(
    structure: coasts.Structure,
    land: coasts.Ground,
    spot: coasts.Spot,
    radius_m: float,
    rng: np.random.Generator,
) -> Footprint:
    """A structure in world, on the ground under its corners; a pier's deck over the
    sea.
    """
    outline = spot.world(structure.outline_m)
    height_m = coasts.walls_m(structure, rng)
    if structure.kind == "pier":
        quay = structure.area_m2 > coasts.PIER_M2
        floor_m = coasts.QUAY_M - height_m if quay else coasts.DECK_M
        foot_m = -coasts.FOOTING_M if quay else floor_m
    else:
        under_m = land.at(structure.outline_m)
        floor_m = max(float(np.median(under_m)), coasts.DECK_M)
        foot_m = min(float(under_m.min()), floor_m) - coasts.FOOTING_M
    sea_m = float(earth.sea_z_m(*outline.mean(axis=0), radius_m))
    return Footprint(outline, sea_m + floor_m, sea_m + foot_m, height_m, structure.kind)


def _hills(
    chart: coasts.Chart,
    spot: coasts.Spot,
    radius_m: float,
    look: Look,
    tall_m: float,
    heat: Heat | None,
) -> float:
    """The land around the chart's square, bare under the look of its cover; return its
    summit's height.
    """
    far = chart.far
    n = len(far.cover)
    middles_m = far.middles_m
    p_chart = np.stack(np.meshgrid(middles_m, middles_m, indexing="ij"), axis=-1)
    outside = np.abs(p_chart).max(axis=-1) > chart.half_m
    sea = np.isin(far.cover, (coasts.WATER, coasts.NONE)) | np.isnan(far.ground_m)
    up_m = np.where(sea | ~outside, -terrain.SEABED_M, np.nan_to_num(far.ground_m))
    wooded = far.cover == coasts.TREES
    masks = {FOREST: np.zeros((n, n)), YARD: np.zeros((n, n))}
    grid = middles_m, middles_m, up_m
    obj, _ = ground("coast_hills", grid, spot, radius_m, masks, look.ground)
    obj.data.materials.append(_canopy(tall_m, heat))
    corners = np.empty(4 * len(obj.data.polygons), np.int32)
    obj.data.polygons.foreach_get("vertices", corners)
    leafy = wooded.ravel()[corners.reshape(-1, 4)].mean(axis=1) >= 1 / 2
    obj.data.polygons.foreach_set("material_index", leafy.astype(np.int32))
    return float(up_m.max())


def _canopy(tall_m: float, heat: Heat | None) -> bpy.types.Material:
    """A forest too far to tell its trees apart."""
    if heat is None:
        needles = partial(matte, ends=trees.SPECIES["pine"].leaf_rgb)
        return material("far_canopy", partial(lit, surface=needles))
    zone = thermal.canopy(tall_m)
    return material(
        "far_canopy",
        lambda tree: reflecting(
            tree, emission(tree, zone, heat, "far_canopy"), zone.emissivity, None
        ),
    )
