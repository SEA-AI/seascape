"""A real coast around the ownship: its ground, woods, town and far hills."""

import math
from collections.abc import Sequence
from functools import partial

import bpy
import numpy as np
from mathutils import Matrix

from seascape.angles import yaw
from seascape.assets import coasts as library
from seascape.blender.blend import mesh_objects
from seascape.blender.buildings import add_buildings
from seascape.blender.heat import Heat, emission, reflecting, sheltered, zone_skin
from seascape.blender.land import (
    BEACH,
    FOREST,
    YARD,
    Island,
    boulder_meshes,
    ground,
    grown_woods,
    lit,
    material,
    matte,
    painted,
    plant,
    radiating,
    stones,
    treetops,
    wood,
)
from seascape.blender.meshes import box_corners, load_mesh, prefix_names
from seascape.blender.rigs import View
from seascape.blender.vessels import Footprint as Hull
from seascape.blender.vessels import OverlapError
from seascape.config import Coast, Scenario, substream
from seascape.physics import coasts, earth, terrain, thermal, trees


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
    described = library.library()[coast.chart]
    shore = described.shore
    look = painted(shore) if heat is None else radiating(tall_m, heat, shore)
    land = coasts.ground(chart, substream(seed, "coast/ground"), shore)
    obj, hill = ground(
        "coast",
        (land.x_m, land.x_m, land.up_m),
        spot,
        radius_m,
        {FOREST: land.wooded, YARD: land.built, BEACH: land.beach},
        look.ground,
    )
    woods = trees.WOODS[described.woods]
    grown = grown_woods(woods, substream(seed, "coast/trees"))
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
            trees.spacing_m(forest_m2, trees.BUSHES_MAX),
            woods.stray,
        ),
    ]
    island = Island(obj, hill, layers, substream(seed, "coast/planting"))
    draws = substream(seed, "coast/buildings")
    town = [coasts.founded(s, land, spot, radius_m, draws) for s in chart.structures]
    around = heat and sheltered(heat)
    built = add_buildings("coast_town", town, described.style, around, draws, views)
    far = coasts.hills(chart)
    canopy, soil = thermal.canopy(tall_m), thermal.SOIL
    hills = ground(
        "coast_hills",
        (far.x_m, far.x_m, far.up_m),
        spot,
        radius_m,
        {FOREST: far.wooded, BEACH: far.up_m < 0.0},
        look.ground,
    )
    paving = _far("far_town", terrain.PAVING_RGB, thermal.PAVING, around)
    _skin(hills[0], far.built, paving)
    _skin(hills[0], far.fields, _far("far_fields", terrain.FIELD_RGB, soil, heat))
    _skin(hills[0], far.wooded, _far("far_canopy", woods.canopy_rgb, canopy, heat))
    places = np.where(far.wooded, 1.0, trees.FIELD_TREES)[far.up_m > 0.0].sum()
    closest_m = max(
        trees.spacing_m(tried * hills[1].cell_m ** 2, most)
        for tried, most in (
            (places, trees.FAR_MAX),
            (far.up_m.size, trees.FAR_TRIED),
        )
    )
    layer = treetops(
        "coast_hills", grown[0], look, tall_m, closest_m, trees.FIELD_TREES
    )
    planting = substream(seed, "coast/hills")
    plant([island, Island(*hills, [layer], planting)], scenario.sky, heat, views)
    return [
        float(land.up_m.max()) + trees.SPREAD[1] * tall_m,
        max(corner[2] for corner in built.bound_box),
        float(far.up_m.max()) + trees.SPREAD[1] * tall_m,
        *(
            _landmark(coast.chart, which, land, spot, radius_m, heat)
            for which in described.landmarks
        ),
    ]


def _landmark(
    chart: str,
    which: str,
    land: coasts.Ground,
    spot: coasts.Spot,
    radius_m: float,
    heat: Heat | None,
) -> float:
    """Stand the landmark `which` on its ground; return how high it reaches."""
    mark = library.library()[chart].landmarks[which]
    objects = load_mesh(library.landmark(chart, which))
    parts = [obj for obj in objects if obj.parent is None]
    p_chart = np.array([[mark.east_m, mark.north_m]])
    ((east_m, north_m),) = spot.world(p_chart)
    sea_m = float(earth.sea_z_m(east_m, north_m, radius_m))
    foot_m = max(float(land.at(p_chart)[0]), coasts.DECK_M)
    R_world_chart = np.eye(3)
    R_world_chart[:2, :2] = spot.R_world_chart
    # A glTF's front, +Z, comes in as -Y: test_a_landmark_faces_as_mapped.
    T_world_landmark = (
        Matrix.Translation((east_m, north_m, sea_m + foot_m))
        @ Matrix(R_world_chart).to_4x4()
        @ Matrix.Rotation(yaw(mark.facing_deg - 180.0), 4, "Z")
    )
    for part in parts:
        part.matrix_world = T_world_landmark @ part.matrix_world
    if heat is None:
        prefix_names(which, parts)
    else:
        for mesh in mesh_objects(parts):
            for slot in mesh.material_slots:
                slot.material = zone_skin(mark.zones[slot.name], heat, wet=False)
    bpy.context.view_layer.update()
    return max(corner.z for corner in box_corners(objects)) - sea_m


def _skin(obj: bpy.types.Object, covered: np.ndarray, skin: bpy.types.Material) -> None:
    """Give `skin` to the faces with half their corners or more on `covered`."""
    faces = obj.data.polygons
    corners = np.empty(4 * len(faces), np.int32)
    faces.foreach_get("vertices", corners)
    worn = np.empty(len(faces), np.int32)
    faces.foreach_get("material_index", worn)
    worn[covered.ravel()[corners.reshape(-1, 4)].mean(axis=1) >= 1 / 2] = len(
        obj.data.materials
    )
    obj.data.materials.append(skin)
    faces.foreach_set("material_index", worn)


def _far(
    name: str,
    ends: tuple[trees.Rgba, trees.Rgba],
    zone: thermal.Zone,
    heat: Heat | None,
) -> bpy.types.Material:
    """Ground too far to tell its parts, between two linear RGBA `ends`."""
    if heat is None:
        return material(name, partial(lit, surface=partial(matte, ends=ends)))
    return material(
        name,
        lambda tree: reflecting(
            tree, emission(tree, zone, heat, name), zone.emissivity, None
        ),
    )
