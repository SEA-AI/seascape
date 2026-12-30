"""A real coast around the ownship: its ground, woods, town and far hills."""

import math
from collections.abc import Sequence
from functools import partial
from typing import NamedTuple

import bpy
import numpy as np
from mathutils import Matrix
from mathutils.geometry import delaunay_2d_cdt

from seascape.assets import coasts as library
from seascape.blender.blend import mesh_objects
from seascape.blender.buildings import add_buildings, raised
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
from seascape.blender.meshes import load_mesh, prefix_names, triangles
from seascape.blender.palms import add_palms
from seascape.blender.rigs import View, boxes_framed
from seascape.blender.vessels import Footprint as Hull
from seascape.blender.vessels import OverlapError
from seascape.config import Coast, Scenario, substream
from seascape.physics import (
    boats,
    coasts,
    cranes,
    earth,
    keeps,
    lighthouses,
    quays,
    ships,
    terrain,
    thermal,
    trees,
)
from seascape.physics.buildings import Faces, Part, Style

# The importer brings a glTF's front, +Z, in as -Y: test_a_landmark_faces_as_mapped.
T_LANDMARK_GLTF = Matrix.Rotation(math.pi, 4, "Z")
# Judgement: a landmark stands on its corners this near its lowest.
FOOT_M = 0.1
# Judgement: two containers, the tallest goods on a quay, stand 5.2 m high.
GOODS_M = 5.2


def add_coast(
    scenario: Scenario,
    coast: Coast,
    radius_m: float,
    heat: Heat | None,
    hulls: Sequence[Hull],
    views: Sequence[View] | None = None,
) -> list[float]:
    """Add `coast`; return how high its ground with trees, its walls, its hills,
    its palms and each of its landmarks stand.

    Args:
        scenario: Its seed and sky.
        coast: The one its place has.
        radius_m: Earth's effective radius.
        heat: The LWIR build's surroundings; None in EO.
        hulls: What must stay afloat, in every frame.
        views: Plant only what these see, and what shades it, and draw buildings and
            quays outside them plain; None draws it all. Palms always stand.

    Raises:
        OverlapError: Nowhere on its water keeps every hull off the land.
    """
    seed = scenario.seed
    chart = library.load(coast.chart)
    described = library.library()[coast.chart]
    # Before the coast's own materials, which would rename a landmark's:
    # test_landmarks_radiate_as_their_zones.
    landmarks = {
        which: _landmark(
            coast.chart,
            which,
            mark,
            described.style,
            heat,
            substream(seed, f"coast/landmarks/{which}"),
        )
        for which, mark in described.landmarks.items()
    }
    plots = [
        coasts.plot(
            (mark.east_m, mark.north_m),
            math.radians(mark.facing_deg),
            landmarks[which].kept_m,
        )
        for which, mark in described.landmarks.items()
    ]
    kept = [coasts.Structure(plan, "boat", None) for plan in plots]
    fleet = coasts.moored(chart, substream(seed, "coast/moored"), kept)
    moored = [boat for boat, _ in fleet]
    spot = coasts.spot(
        chart._replace(structures=[*chart.structures, *moored, *kept]),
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
    shore = described.shore
    look = painted(shore) if heat is None else radiating(tall_m, heat, shore)
    land = coasts.ground(chart, substream(seed, "coast/ground"), shore)
    walls = quays.runs(chart, land)
    dug_m, land = quays.laid(land, walls)
    obj, hill = ground(
        "coast",
        (land.x_m, land.x_m, dug_m),
        spot,
        radius_m,
        {FOREST: land.wooded, YARD: land.built, BEACH: land.beach},
        look.ground,
    )
    woods = trees.WOODS[described.woods]
    grown = grown_woods(woods, substream(seed, "coast/trees"))
    forest_m2 = land.wooded.sum() * hill.cell_m**2
    # The map shows where trees grow, so no undergrowth strays past its woods:
    # test_nothing_grows_where_the_map_has_no_trees. Limitation: real scrub outside
    # them is missing, https://github.com/SEA-AI/seascape/issues/694.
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
            stray=0.0,
        ),
    ]
    island = Island(obj, hill, layers, substream(seed, "coast/planting"))
    stands = coasts.standing(chart, substream(seed, "coast/buildings"), plots)
    town = [
        (coasts.founded(structure, land, spot, radius_m, own), own)
        for structure, own in stands
    ]
    around = heat and sheltered(heat)
    faces = quays.dressed(
        chart,
        walls,
        described.high_water_m,
        _in_view(walls, spot, views),
        substream(seed, "coast/quays"),
        plots,
    )
    _pave(faces, walls)
    if faces.corners:
        at = np.array(faces.corners)
        at[:, :2] = spot.world(at[:, :2])
        at[:, 2] += earth.sea_z_m(*at[:, :2].T, radius_m)
        faces.corners = at.tolist()
        raised("coast_quays", faces, described.style, heat)
    built = add_buildings("coast_town", town, described.style, around, views)
    berthed = [
        (coasts.founded(boat, land, spot, radius_m, own), own) for boat, own in fleet
    ]
    afloat = add_buildings(
        "coast_boats",
        berthed,
        described.style,
        heat,
        views,
        thermal.ZONES["wood_composite"],
    )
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
        max(corner[2] for made in (built, afloat) for corner in made.bound_box),
        float(far.up_m.max()) + trees.SPREAD[1] * tall_m,
        *add_palms(
            described.palms, land, spot, radius_m, heat, substream(seed, "coast/palms")
        ),
        *(
            _stand(described.landmarks[which], built, land, spot, radius_m)
            for which, built in landmarks.items()
        ),
    ]


class _Built(NamedTuple):
    """A landmark's parts and, as built at the origin, the corners it stands on, (N, 2),
    those whose plan nothing else may enter, (M, 2), and its height.
    """

    parts: list[bpy.types.Object]
    base_m: np.ndarray
    kept_m: np.ndarray
    high_m: float


def _landmark(
    chart: str,
    which: str,
    mark: library.Landmark,
    style: Style,
    heat: Heat | None,
    rng: np.random.Generator,
) -> _Built:
    """The landmark `which` in the band's materials, its foot at the origin and its
    front to +Y.
    """
    if isinstance(mark, library.Lighthouse):
        faces = lighthouses.grown(mark.tower)
        rounded = mark.tower.sides == lighthouses.ROUND
        parts = [raised(which, faces, style, heat, thermal.BRICK, rounded=rounded)]
    elif isinstance(mark, library.MooredShip):
        hull = thermal.ZONES["paint_hull"]
        parts = [raised(which, ships.grown(mark.ship), style, heat, hull, rounded=True)]
    elif isinstance(mark, library.Crane):
        faces = cranes.grown(mark.crane, rng)
        tyres = thermal.ZONES["rubber"]
        parts = [raised(which, faces, style, heat, tyres, rounded=True)]
    elif isinstance(mark, library.StoneKeep):
        faces = keeps.grown(mark.keep)
        parts = [raised(which, faces, style, heat, thermal.BRICK, rounded=True)]
    elif isinstance(mark, library.MooredBoat):
        faces = boats.grown(mark.boat, rng)
        fenders = thermal.ZONES["rubber"]
        parts = [raised(which, faces, style, heat, fenders, rounded=True)]
    else:
        parts = _loaded(chart, which, mark, heat)
    corners_m = triangles(mesh_objects(parts)).reshape(-1, 3)
    up_m = corners_m[:, 2] - corners_m[:, 2].min()
    clear_m = math.inf if isinstance(mark, library.MooredBoat) else GOODS_M
    plans_m = (corners_m[up_m < high_m, :2] for high_m in (FOOT_M, clear_m))
    return _Built(parts, *plans_m, float(corners_m[:, 2].max()))


def _loaded(
    chart: str, which: str, mark: library.Modelled, heat: Heat | None
) -> list[bpy.types.Object]:
    """The parts of a landmark's mesh, each material prefixed with its name in EO."""
    objects = load_mesh(library.landmark(chart, which, mark))
    parts = [obj for obj in objects if obj.parent is None]
    meshes = mesh_objects(parts)
    found = {
        skin.name if skin else "(none)"
        for mesh in meshes
        for skin in (list(mesh.data.materials) or [None])
    }
    if found != set(mark.zones):
        raise ValueError(
            f"{which}: materials {sorted(found)}, zones {sorted(mark.zones)}"
        )
    prefix_names(which, parts)
    for part in parts:
        part.matrix_world = T_LANDMARK_GLTF @ part.matrix_world
    bpy.context.view_layer.update()
    if heat is not None:
        for slot in (s for mesh in meshes for s in mesh.material_slots):
            zone = mark.zones[slot.name.partition("/")[2]]
            slot.material = zone_skin(zone, heat, wet=False)
    return parts


def _stand(
    mark: library.Landmark,
    built: _Built,
    land: coasts.Ground,
    spot: coasts.Spot,
    radius_m: float,
) -> float:
    """Stand a landmark on its ground; return how high it reaches."""
    facing_rad = math.radians(mark.facing_deg)
    at_m = (mark.east_m, mark.north_m)
    afloat = isinstance(mark, library.MooredShip | library.MooredBoat)
    T_world_landmark = coasts.stood(
        at_m, facing_rad, built.base_m, None if afloat else land, spot, radius_m
    )
    for part in built.parts:
        part.matrix_world = Matrix(T_world_landmark) @ part.matrix_world
    return T_world_landmark[2, 3] + built.high_m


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
    twice_area_m2 = ax * by - ay * bx
    halves[twice_area_m2 < 0.0] = halves[twice_area_m2 < 0.0, ::-1]
    halves = halves[np.abs(twice_area_m2) > 1e-3]
    corners = np.arange(3 * len(halves)).reshape(-1, 3).tolist()
    p_chart, _, sheet, _, _, of = delaunay_2d_cdt(
        halves.reshape(-1, 2).tolist(), [], corners, 1, 1e-3
    )
    # Blender also gives a dock ringed by paving to some half's face, so each face must
    # lie in one it names: test_paving_leaves_docks_open.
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
    reach_m = quays.REACH_M
    low = np.array([(*line.min(0) - reach_m, -reach_m) for line in lines])
    high = np.array([(*line.max(0) + reach_m, reach_m) for line in lines])
    return np.any([boxes_framed(view, low, high) for view in views], axis=0)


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
