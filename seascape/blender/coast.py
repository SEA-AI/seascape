"""A real coast around the ownship: its ground, woods, town and far hills."""

import math
from collections.abc import Sequence
from functools import partial

import bpy
import numpy as np
from mathutils.geometry import delaunay_2d_cdt

from seascape.assets import coasts as library
from seascape.blender.buildings import add_buildings, raised
from seascape.blender.heat import Heat, emission, reflecting, sheltered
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
from seascape.blender.rigs import View, boxes_framed
from seascape.blender.vessels import Footprint as Hull
from seascape.blender.vessels import OverlapError
from seascape.config import Coast, Scenario, substream
from seascape.physics import coasts, earth, quays, terrain, thermal, trees
from seascape.physics.buildings import Faces, Part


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
        views: Plant only what these see, and what shades it, and draw buildings and
            quays outside them plain; None draws it all.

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
    walls = quays.runs(chart, land)
    dug_m, land = quays.laid(land, walls)
    obj, hill = ground(
        "coast",
        (land.x_m, land.x_m, dug_m),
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
    town = [
        coasts.founded(structure, land, spot, radius_m, draws)
        for structure in chart.structures
        if not structure.quay
    ]
    entry = library.library()[coast.chart]
    style = entry.style
    around = heat and sheltered(heat)
    faces = quays.dressed(
        chart,
        walls,
        entry.high_water_m,
        _in_view(walls, spot, views),
        substream(seed, "coast/quays"),
    )
    _pave(faces, walls)
    if faces.corners:
        at = np.array(faces.corners)
        at[:, :2] = spot.world(at[:, :2])
        at[:, 2] += earth.sea_z_m(*at[:, :2].T, radius_m)
        faces.corners = at.tolist()
        # Nothing shelters a quay from the sea's wind.
        raised("coast_quays", faces, style, heat)
    built = add_buildings("coast_town", town, style, around, draws, views)
    far_m = _hills(chart, spot, radius_m, look, tall_m, heat)
    return [
        float(land.up_m.max()) + trees.SPREAD[1] * tall_m,
        max(corner[2] for corner in built.bound_box),
        far_m,
    ]


def _pave(faces: Faces, walls: Sequence[quays.Run]) -> None:
    """Lays every wall's paving as one sheet: Cycles draws two at one height black,
    test_a_quay_is_paved_once.
    """
    if not walls:
        return
    pieces = np.concatenate([run.paving_m for run in walls])
    halves = pieces[:, [[0, 1, 2], [0, 2, 3]]].reshape(-1, 3, 2)
    (ax, ay), (bx, by) = (
        np.moveaxis(halves[:, i] - halves[:, 0], -1, 0) for i in (1, 2)
    )
    # Twice each half's area, positive when anticlockwise.
    turn_m2 = ax * by - ay * bx
    halves[turn_m2 < 0.0] = halves[turn_m2 < 0.0, ::-1]
    halves = halves[np.abs(turn_m2) > 1e-3]
    corners = np.arange(3 * len(halves)).reshape(-1, 3).tolist()
    p_chart, _, sheet, _, _, of = delaunay_2d_cdt(
        halves.reshape(-1, 2).tolist(), [], corners, 1, 1e-3
    )
    # Blender also gives a dock ringed by paving to some half's face, so each face must
    # lie in one it names: test_paving_leaves_a_dock_open.
    sheet = np.array(p_chart)[np.array(sheet)]
    named = np.repeat(np.arange(len(sheet)), [len(ids) for ids in of])
    half = halves[np.concatenate([np.array(ids, int) for ids in of])]
    inner = sheet[named].mean(axis=1)[:, None] - half
    side = np.roll(half, -1, axis=1) - half
    inside = (side[..., 0] * inner[..., 1] > side[..., 1] * inner[..., 0]).all(axis=1)
    faces.worn = 0.7
    for face in sheet[np.unique(named[inside])]:
        at = np.c_[face, np.full(3, quays.FLOOR_M)]
        faces.add(at.tolist(), Part.DECK, quays.PAVING)


def _in_view(
    walls: Sequence[quays.Run], spot: coasts.Spot, views: Sequence[View] | None
) -> np.ndarray:
    """Which of `walls` stand between the sides of any view's frame, (N,)."""
    if views is None or not walls:
        return np.ones(len(walls), dtype=bool)
    lines = [spot.world(run.edge_m) for run in walls]
    # Judgement: nothing along a quay stands further off it, or higher.
    low = np.array([(*line.min(0) - 10.0, -10.0) for line in lines])
    high = np.array([(*line.max(0) + 10.0, 15.0) for line in lines])
    return np.any([boxes_framed(view, low, high) for view in views], axis=0)


def _hills(
    chart: coasts.Chart,
    spot: coasts.Spot,
    radius_m: float,
    look: Look,
    tall_m: float,
    heat: Heat | None,
) -> float:
    """The land around the chart's square, without plants: forest where its cover is
    trees, else ground. Return its summit's height.
    """
    far = chart.far
    middles_m = far.middles_m
    p_chart = np.stack(np.meshgrid(middles_m, middles_m, indexing="ij"), axis=-1)
    # A cell further in, or its slope up from the seabed shows as a strip of water:
    # test_no_water_parts_the_square_from_the_land_around_it.
    outside = np.abs(p_chart).max(axis=-1) > chart.half_m - far.cell_m
    dry_m = np.maximum(far.ground_m, coasts.SHORE_M)
    up_m = np.where(far.sea | ~outside, -terrain.SEABED_M, dry_m)
    wooded = far.cover == coasts.TREES
    grid = middles_m, middles_m, up_m
    obj, _ = ground("coast_hills", grid, spot, radius_m, {}, look.ground)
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
