"""Real coasts, on a made-up chart: no test downloads one."""

import math
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Any

import bpy
import cv2
import numpy as np
import pytest
from mathutils import Matrix, Vector

from seascape import angles
from seascape.assets import coasts as library
from seascape.assets import digest
from seascape.blender import coast, land, scene, vessels
from seascape.blender.buildings import BAYS, RGB, add_buildings
from seascape.blender.heat import Heat, surroundings
from seascape.blender.meshes import box_corners, load_mesh, triangles
from seascape.config import Coast, substream
from seascape.config.scenario import Scenario
from seascape.physics import boats, coasts, earth, quays, ships, thermal, trees
from seascape.physics.buildings import BellTower, Look, Part, Style
from seascape.physics.coasts import Chart, Kind, Relief, Structure
from seascape.physics.colour import srgb_hex_decode
from seascape.physics.cranes import CraneName
from seascape.physics.keeps import Row, Turret
from seascape.physics.lighthouses import Stage, Tower
from seascape.physics.ships import Funnel, Mast, Ports, Yard
from tests.scenarios import target, variant

HALF_M = 1000.0
RADIUS_M = earth.earth_radius_m(variant().sea.refraction_k)
MIDDLES_M = np.arange(-998.0, HALF_M, 4.0)


def _square(
    x_m: float, y_m: float, wide_m: float = 12.0, deep_m: float = 10.0
) -> np.ndarray:
    signs = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    return np.array([x_m, y_m]) + signs * (wide_m / 2, deep_m / 2)


def _chart(structures: Sequence[Structure] = (), up_m: float = 30.0) -> Chart:
    """Land in the chart's north, past y = 0, `up_m` high and wooded in its west; its
    east is town.
    """
    _, y = np.meshgrid(MIDDLES_M, MIDDLES_M, indexing="ij")
    near = np.arange(-1195.0, 1200.0, 10.0)
    east, north = np.meshgrid(near, near, indexing="ij")
    cover = np.where(east < 0.0, coasts.TREES, coasts.BUILT)
    cover = np.where(north > 0.0, cover, coasts.WATER).astype(np.uint8)
    far = np.arange(-2970.0, 3000.0, 60.0)
    _, beyond = np.meshgrid(far, far, indexing="ij")
    hills = np.where(beyond > 0.0, coasts.TREES, coasts.WATER).astype(np.uint8)
    return Chart(
        HALF_M,
        y > 0.0,
        Relief(1200.0, np.where(north > 0.0, up_m, np.nan), cover),
        Relief(3000.0, np.where(beyond > 0.0, 60.0, np.nan), hills),
        structures,
    )


def _spot(
    seed: int, hulls: Sequence[tuple[float, np.ndarray]] = (), **aim: float
) -> coasts.Spot | None:
    given = {"range_m": 300.0, "bearing_deg": 0.0} | aim
    rng = substream(seed, "spot")
    return coasts.spot(
        _chart(), given["range_m"], math.radians(given["bearing_deg"]), hulls, rng
    )


def _chart_point(spot: coasts.Spot, p_world: np.ndarray) -> np.ndarray:
    return (p_world - spot.p_world_chart) @ spot.R_world_chart


def _boats(chart: Chart, kept: Sequence[Structure] = ()) -> list[Structure]:
    return [boat for boat, _ in coasts.moored(chart, np.random.default_rng(0), kept)]


def test_boats_berth_clear_of_land_piers_and_each_other() -> None:
    pontoons = [
        Structure(_square(0.0, -60.0, 2.4, 110.0), "pier", None),
        Structure(_square(22.0, -60.0, 2.4, 110.0), "pier", None),
    ]
    quay = Structure(_square(-60.0, -60.0, 20.0, 110.0), "pier", None)
    boats = _boats(_chart([*pontoons, quay]))
    # By hand: a side of 110 m has room for 23 boats of 12.5 m with 0.7 m between.
    assert len(boats) > 23
    spread = np.zeros((1200, 1200), np.uint8)
    for solid in (*pontoons, *boats):
        plan = np.zeros_like(spread)
        corners = (solid.outline_m[:, ::-1] + [120.0, 60.0]) * 10.0
        cv2.fillPoly(plan, [np.round(corners).astype(np.int32)], 1)
        spread += plan
    assert spread.max() == 1
    ends = np.vstack([boat.outline_m for boat in boats])
    land_cell_m = 4.0
    assert ends[:, 1].max() < land_cell_m
    assert np.abs(ends[:, 0] - 11.0).max() < 11.0 + 1.2 + 0.7 + 12.5


def _berth(plan: np.ndarray) -> Structure:
    return Structure(plan, "boat", None)


@pytest.mark.parametrize(
    ("east_m", "wide_m"), [(8.0, 6.0), pytest.param(2.5, 1.0, id="at-their-sterns")]
)
def test_boats_berth_clear_of_a_landmark(east_m: float, wide_m: float) -> None:
    pontoon = Structure(_square(0.0, -60.0, 2.4, 110.0), "pier", None)
    kept = _square(east_m, -60.0, wide_m, 30.0)
    boats = _boats(_chart([pontoon]), [_berth(kept)])
    assert boats
    plots = [cv2.convexHull(boat.outline_m.astype(np.float32)) for boat in boats]
    kept = kept.astype(np.float32)
    assert max(cv2.intersectConvexConvex(plot, kept)[0] for plot in plots) == 0.0


def test_no_boat_berths_with_only_its_stern_on_land() -> None:
    # By hand: the pontoon's edge is 1 m up the shore, a stern 0.3 m.
    pontoon = Structure(_square(0.0, 2.2, 110.0, 2.4), "pier", None)
    assert not _boats(_chart([pontoon]))


@pytest.mark.parametrize("x_m", [4.0 - HALF_M, HALF_M - 4.0])
def test_no_boat_berths_past_the_chart_s_edge(x_m: float) -> None:
    pontoon = Structure(_square(x_m, -200.0, 2.4, 110.0), "pier", None)
    boats = _boats(_chart([pontoon]))
    assert boats
    assert max(np.abs(boat.outline_m).max() for boat in boats) <= HALF_M


@pytest.mark.parametrize("bearing_deg", [30.0, -90.0])
def test_the_shore_lies_at_its_range_and_bearing(bearing_deg: float) -> None:
    turn = math.radians(bearing_deg)
    ahead = np.array([math.sin(turn), math.cos(turn)])
    for seed in range(5):
        spot = _spot(seed, bearing_deg=bearing_deg)
        assert spot is not None
        aim = _chart_point(spot, 300.0 * ahead)
        # By hand: a shore cell's middle is within 8 m of the line y = 0.
        assert 0.0 <= aim[1] < 8.0


def test_a_church_s_tower_stands_on_its_cells_too() -> None:
    belfry = BellTower(_square(15.0, 0.0, 8.0, 8.0), None)
    church = Structure(_square(0.0, 0.0, 30.0, 15.0), "church", None, (belfry,))
    stood = coasts.built_on([church], 100, -49.5, 1.0)
    # By hand: a cell 2.5 m past the church's end, inside the tower's 4 m.
    assert stood[67, 50] == 1


def test_no_other_land_lies_before_the_shore() -> None:
    """A skerry 100 m off the shore, all along its west."""
    chart = _chart()
    skerry = np.ix_(MIDDLES_M < 0.0, np.abs(MIDDLES_M + 100.0) < 10.0)
    chart.land[skerry] = True
    for seed in range(20):
        spot = coasts.spot(chart, 300.0, 0.0, [], substream(seed, "spot"))
        assert spot is not None
        ahead = np.array([[0.0, along] for along in range(280)])
        x_m, y_m = _chart_point(spot, ahead).T
        assert not ((x_m < -4.0) & (np.abs(y_m + 100.0) < 6.0)).any()
        eye = _chart_point(spot, np.zeros(2))
        assert not (eye[0] < 0.0 and abs(eye[1] + 100.0) < coasts.OFFING_M)


@pytest.mark.parametrize("kind", ["pier", "boat"])
def test_no_boat_starts_at_a_pier_or_a_moored_boat(kind: Kind) -> None:
    """Such all along the shore, 300 m off it, where the ownship would lie."""
    piers = [
        Structure(_square(x_m, -300.0, 20.0, 20.0), kind, None)
        for x_m in range(-900, 1000, 100)
    ]
    chart = _chart(piers)
    beside = np.array([[80.0, 0.0]])
    for seed in range(20):
        spot = coasts.spot(chart, 350.0, 0.0, [(20.0, beside)], substream(seed, "spot"))
        assert spot is not None
        for reach_m, p_world in ((coasts.OFFING_M, np.zeros(2)), (20.0, beside[0])):
            at = _chart_point(spot, p_world)
            gaps = [np.abs(at - p.outline_m.mean(axis=0)) - 10.0 for p in piers]
            nearest_m = min(np.hypot(*np.maximum(gap, 0.0)) for gap in gaps)
            # By hand: a cell's half diagonal.
            assert nearest_m > reach_m - 3.0


@pytest.mark.parametrize("radius_m", [24.0, 60.0])
def test_no_hull_reaches_land_past_the_square(radius_m: float) -> None:
    """Islets one far cell wide lie past the square's west side."""
    chart = _chart()
    chart.land[MIDDLES_M > -400.0] = False
    far = chart.far
    x_m, y_m = np.meshgrid(far.middles_m, far.middles_m, indexing="ij")
    row, column = np.indices(x_m.shape)
    islets = (x_m < -HALF_M) & (y_m < 0.0) & (row % 4 == 0) & (column % 4 == 0)
    far.cover[islets] = coasts.TREES
    far.ground_m[islets] = 60.0
    middles_m = np.column_stack([x_m[islets], y_m[islets]])
    near = 0
    for seed in range(300):
        beside = np.array([[-350.0 - 1.5 * seed, -150.0]])
        spot = coasts.spot(
            chart, 300.0, 0.0, [(radius_m, beside)], substream(seed, "spot")
        )
        assert spot is not None
        gap_m = np.abs(_chart_point(spot, beside[0]) - middles_m) - 30.0
        clear_m = np.hypot(*np.maximum(gap_m, 0.0).T).min()
        near += clear_m < 200.0
        assert clear_m > radius_m
    assert near


def test_no_hull_past_the_square_reaches_land_inside_it() -> None:
    """A spit along the square's west edge, which the satellite took for water."""
    chart = _chart()
    chart.land[MIDDLES_M > -400.0] = False
    chart.land[:5] = True
    past = 0
    for seed in range(100):
        beside = np.array([[-450.0 - 2.0 * seed, -150.0]])
        spot = coasts.spot(chart, 300.0, 0.0, [(60.0, beside)], substream(seed, "spot"))
        assert spot is not None
        gap_m = -HALF_M - _chart_point(spot, beside[0])[0]
        past += 0.0 < gap_m < 150.0
        # By hand: past the square, or east of a spit 20 m wide.
        assert gap_m > 60.0 or gap_m < -20.0 - 60.0
    assert past


def test_a_pier_may_cross_the_view() -> None:
    pier = Structure(_square(0.0, -100.0, 2000.0, 10.0), "pier", None)
    assert coasts.spot(_chart([pier]), 300.0, 0.0, [], substream(0, "spot"))


def test_every_seed_faces_its_own_shore() -> None:
    spots = [_spot(seed) for seed in range(8)]
    assert len({spot.p_world_chart for spot in spots if spot is not None}) == 8


def test_no_hull_runs_aground_in_any_frame() -> None:
    """One boat ahead steams towards the shore, another lies abeam."""
    ahead = np.column_stack([np.zeros(3), [50.0, 120.0, 200.0]])
    abeam = np.array([[250.0, 0.0]])
    for seed in range(20):
        spot = _spot(seed, [(20.0, ahead), (10.0, abeam)])
        assert spot is not None
        assert _chart_point(spot, ahead)[:, 1].max() < -20.0
        assert _chart_point(spot, abeam)[:, 1].max() < -10.0


def test_no_spot_is_made_up_where_none_fits() -> None:
    assert _spot(0, [(20.0, np.array([[0.0, 300.0]]))]) is None


def test_half_the_views_face_what_is_built() -> None:
    chart = _chart([Structure(_square(600.0, 100.0, 40.0, 40.0), "block", 30.0)])
    aims = []
    for seed in range(200):
        spot = coasts.spot(chart, 100.0, 0.0, [], substream(seed, "spot"))
        assert spot is not None
        aims.append(_chart_point(spot, np.array([0.0, 100.0]))[0])
    near = np.mean(np.abs(np.array(aims) - 600.0) < 150.0)
    # By hand: half of 200, and an eighth of the rest, at three standard deviations.
    assert near == pytest.approx(0.56, abs=0.11)


def test_the_ground_is_the_satellite_s_inland_and_the_sea_s_at_the_shore() -> None:
    ground = coasts.ground(_chart(), substream(0, "ground"))
    y_m = ground.x_m
    assert ground.up_m[:, y_m > 100.0] == pytest.approx(30.0)
    assert (ground.up_m[:, y_m < -4.0] < 0.0).all()
    assert (ground.up_m[:, y_m > 4.0] > 0.0).all()


def test_a_beach_lies_along_the_shore_but_not_before_a_town() -> None:
    ground = coasts.ground(_chart(), substream(0, "ground"), "shingle")
    x_m = ground.x_m
    west, east = x_m < -100.0, x_m > 100.0
    shore, inland = np.abs(x_m) < 8.0, x_m > 2 * coasts.BEACH_M
    assert ground.beach[np.ix_(west, shore)].min() > 0.5
    assert not ground.beach[np.ix_(west, inland)].any()
    assert not ground.wooded[ground.beach > 0.5].any()
    assert not ground.beach[np.ix_(east, x_m > 0.0)].any()


def test_woods_and_streets_grow_where_the_cover_has_them() -> None:
    house = Structure(_square(-500.0, 500.0, 40.0, 40.0), "block", None)
    ground = coasts.ground(_chart([house]), substream(0, "ground"))
    x_m = ground.x_m
    inland = x_m > 100.0
    west, east = x_m < -50.0, x_m > 50.0
    plot = np.abs(x_m + 500.0) < 20.0
    lot = np.abs(x_m - 500.0) < 20.0
    assert not ground.wooded[np.ix_(plot, lot)].any()
    assert ground.wooded[np.ix_(west, inland)].mean() > 0.95
    assert ground.built[np.ix_(east, inland)].all()
    assert not ground.wooded[np.ix_(east, inland)].any()


@pytest.mark.parametrize(
    ("kind", "mapped_m", "low_m", "high_m"),
    [
        ("block", 33.0, 33.0, 33.0),
        ("house", None, 3.0, 8.0),
        ("shed", None, 2.0, 4.0),
        ("church", None, 3.0, 4.0),
        ("church", 6.2, 6.2, 6.2),
    ],
)
def test_walls_stand_as_mapped_or_as_their_kind(
    kind: coasts.Kind, mapped_m: float | None, low_m: float, high_m: float
) -> None:
    structure = Structure(_square(0.0, 0.0, 6.0, 6.0), kind, mapped_m)
    spot = coasts.Spot((0.0, 0.0), np.eye(2))
    ground = coasts.ground(_chart(), substream(0, "ground"))
    walls = substream(0, "walls")
    height_m = coasts.founded(structure, ground, spot, RADIUS_M, walls).height_m
    assert low_m <= height_m <= high_m


def _mapped(
    monkeypatch: pytest.MonkeyPatch,
    chart: Chart,
    landmarks: Mapping[str, library.Landmark] = MappingProxyType({}),
    palms: Sequence[library.PalmRow] = (),
) -> None:
    """Give every coast this chart and what stands on it, not its downloads."""
    monkeypatch.setattr("seascape.assets.coasts.load", lambda _: chart)
    described = {
        name: found.model_copy(
            update={"landmarks": dict(landmarks), "palms": list(palms)}
        )
        for name, found in library.library().items()
    }
    monkeypatch.setattr("seascape.assets.coasts.library", lambda: described)


@pytest.fixture
def charted(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every coast's chart, in place of its download."""
    chart = _chart(
        [
            Structure(_square(300.0, 40.0), "house", None),
            Structure(_square(0.0, -10.0, 3.0, 30.0), "pier", None),
            Structure(_square(400.0, 300.0, 25.0, 25.0), "block", 90.0),
        ]
    )
    _mapped(monkeypatch, chart)


SHORE = Coast(chart="sandhamn", range_m=300.0)


def _planted(layer: str) -> list[tuple[str, Matrix]]:
    """The species and pose of everything `layer` planted."""
    names = re.compile(rf"{layer}_([a-z]+)(\.\d+)?")
    return [
        (named[1], i.matrix_world.copy())
        for i in bpy.context.evaluated_depsgraph_get().object_instances
        if i.is_instance and (named := names.fullmatch(i.instance_object.name))
    ]


def _ashore(**fields: Any) -> Scenario:
    return variant(place={"name": "here", "coast": SHORE}, **fields)


@pytest.mark.usefixtures("charted")
def test_a_place_s_land_stands_around_the_ownship() -> None:
    built = scene.build(_ashore(), "eo", cull=True)
    names = {obj.name for obj in bpy.data.objects}
    assert {"coast", "coast_town", "coast_hills"} <= names
    ground = bpy.data.objects["coast"].data
    p_world = np.array([v.co for v in ground.vertices])
    up_m = p_world[:, 2] - earth.sea_z_m(*p_world[:, :2].T, RADIUS_M)
    dry = p_world[up_m > 0.0]
    assert np.hypot(*dry[:, :2].T).min() > coasts.OFFING_M
    camera = next(iter(built.cameras.values())).data
    assert camera.clip_end > 3000.0


def test_a_culled_coast_is_simpler_out_of_view(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Low ground, which the hills show over."""
    chart = _chart([Structure(_square(300.0, 40.0), "house", None)], up_m=3.0)
    _mapped(monkeypatch, chart)
    faces, hill_trees = [], []
    for cull in (False, True):
        scene.build(_ashore(), "eo", cull=cull)
        faces.append(len(bpy.data.objects["coast_town"].data.polygons))
        hill_trees.append(len(_planted("trees_coast_hills")))
    assert faces[1] < faces[0]
    assert 0 < hill_trees[1] < hill_trees[0] / 2


@pytest.mark.usefixtures("empty_blend", "charted")
def test_a_building_stands_on_its_ground_and_a_pier_over_the_sea() -> None:
    summits_m = coast.add_coast(_ashore(), SHORE, RADIUS_M, None, hulls=[], views=None)
    town = np.array([v.co for v in bpy.data.objects["coast_town"].data.vertices])
    up_m = town[:, 2] - earth.sea_z_m(*town[:, :2].T, RADIUS_M)
    # Judgement: what stands on a flat roof is lower than 12 m.
    assert 30.0 + 90.0 <= up_m.max() < 30.0 + 90.0 + 12.0
    assert max(summits_m) >= town[:, 2].max()
    deck = up_m[np.isclose(up_m, coasts.DECK_M + 0.6, atol=0.05)]
    assert len(deck) == 4 * 3
    boats = np.array([v.co for v in bpy.data.objects["coast_boats"].data.vertices])
    keel_m = boats[:, 2] - earth.sea_z_m(*boats[:, :2].T, RADIUS_M)
    assert keel_m.min() < 0.0
    assert keel_m.max() > 7.0


@pytest.mark.usefixtures("empty_blend", "charted")
def test_a_pier_stands_in_the_water() -> None:
    coast.add_coast(_ashore(), SHORE, RADIUS_M, None, hulls=[], views=None)
    town = np.array([v.co for v in bpy.data.objects["coast_town"].data.vertices])
    up_m = town[:, 2] - earth.sea_z_m(*town[:, :2].T, RADIUS_M)
    assert up_m.min() < -1.0


@pytest.fixture
def harboured(monkeypatch: pytest.MonkeyPatch) -> None:
    """The chart with a mole off its town, and quays offshore."""
    mole = Structure(_square(250.0, -40.0, 20.0, 120.0), "pier", None)
    offshore = [
        Structure(_square(x_m, -300.0, 60.0, 40.0), "pier", None)
        for x_m in (-700.0, 0.0, 800.0)
    ]
    house = Structure(_square(700.0, 60.0), "house", None)
    chart = _chart([mole, house, *offshore])
    monkeypatch.setattr("seascape.assets.coasts.load", lambda _: chart)


def _placed(monkeypatch: pytest.MonkeyPatch) -> dict[str, np.ndarray]:
    """Each built object's corners in `chart`, (N, 3), up from the sea there."""
    spots = []
    spot = coasts.spot
    monkeypatch.setattr(
        "seascape.physics.coasts.spot",
        lambda *args: spots.append(spot(*args)) or spots[-1],
    )
    coast.add_coast(_ashore(), SHORE, RADIUS_M, None, hulls=[], views=None)
    (at,) = spots
    found = {}
    for name in ("coast", "coast_town", "coast_quays"):
        p_world = np.array([v.co for v in bpy.data.objects[name].data.vertices])
        up_m = p_world[:, 2] - earth.sea_z_m(*p_world[:, :2].T, RADIUS_M)
        p_chart = (p_world[:, :2] - at.p_world_chart) @ at.R_world_chart
        found[name] = np.c_[p_chart, up_m]
    return found


def _paving(corners: np.ndarray) -> np.ndarray:
    """The built quays' paving as triangles, (N, 3, 3), of their placed `corners`. The
    tops of cars and containers have four corners.
    """
    polygons = bpy.data.objects["coast_quays"].data.polygons
    decks = [p.vertices for p in polygons if p.material_index == Part.DECK]
    return corners[[deck for deck in decks if len(deck) == 3]]


@pytest.mark.usefixtures("empty_blend", "harboured")
def test_a_quay_is_paved_once(monkeypatch: pytest.MonkeyPatch) -> None:
    paving = _paving(_placed(monkeypatch)["coast_quays"])
    assert paving[..., 2] == pytest.approx(quays.FLOOR_M, abs=0.01)
    step_m = np.arange(0.5, 900.0, 3.0)
    at = np.stack(np.meshgrid(step_m, step_m - 200.0, indexing="ij"), -1).reshape(-1, 2)
    over = np.zeros(len(at), int)
    for corners in paving[..., :2]:
        near = ((at >= corners.min(axis=0)) & (at <= corners.max(axis=0))).all(axis=1)
        side = np.roll(corners, -1, axis=0) - corners
        inner = at[near][:, None] - corners
        turn = side[:, 0] * inner[..., 1] - side[:, 1] * inner[..., 0]
        over[near] += (turn > 0.0).all(axis=1)
    assert over.max() == 1


@pytest.mark.usefixtures("empty_blend", "harboured")
def test_a_quay_takes_the_place_of_ground_and_pier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    placed = _placed(monkeypatch)
    ground = placed["coast"]
    mole = (np.abs(ground[:, :2] - [250.0, -60.0]) < [10.0, 40.0]).all(axis=1)
    assert ground[mole, 2].max() < 0.0
    assert np.abs(placed["coast_town"][:, :2] - [700.0, 60.0]).max() < 20.0


@pytest.mark.usefixtures("empty_blend")
def test_paving_leaves_docks_open(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two docks dug in a town, a narrow wall between them."""
    chart = _chart([Structure(_square(700.0, 60.0), "house", None)])
    east, north = np.meshgrid(MIDDLES_M, MIDDLES_M, indexing="ij")
    for y_m, half_m in ((80.0, 60.0), (168.0, 14.0)):
        dock = (np.abs(east - 500.0) < 100.0) & (np.abs(north - y_m) < half_m)
        chart.land[dock] = False
    monkeypatch.setattr("seascape.assets.coasts.load", lambda _: chart)
    middles = _paving(_placed(monkeypatch)["coast_quays"])[..., :2].mean(axis=1)
    inland = coasts.inland_m(chart.land, chart.cell_m)
    assert coasts.sampled(inland, HALF_M, middles[:, None]).min() > -4.0


@pytest.mark.usefixtures("harboured")
def test_a_quay_no_camera_sees_is_built_plain() -> None:
    faces = []
    for cull in (False, True):
        scene.build(_ashore(), "eo", cull=cull)
        polygons = bpy.data.objects["coast_quays"].data.polygons
        faces.append([p.material_index for p in polygons].count(Part.TRIM))
    assert 0 < faces[1] < faces[0]


@pytest.mark.usefixtures("empty_blend", "charted")
def test_the_tide_marks_a_quay_as_high_as_its_coast_has_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    corners = _placed(monkeypatch)["coast_quays"]
    mesh = bpy.data.objects["coast_quays"].data
    walls = [p.vertices for p in mesh.polygons if p.material_index == Part.QUAY]
    up_m = corners[np.concatenate(walls), 2]
    marks = np.array([mark.vector for mark in mesh.attributes[BAYS].data])
    over_m = marks[np.concatenate(walls), 1]
    high_water_m = library.library()[SHORE.chart].high_water_m
    assert high_water_m > 0.0
    assert over_m == pytest.approx(up_m - high_water_m, abs=0.01)


@pytest.mark.usefixtures("charted")
def test_a_coast_is_drawn_in_thermal_too() -> None:
    scene.build(_ashore(), "ir", cull=True)
    skins = {
        obj: bpy.data.objects[obj].data.materials
        for obj in ("coast", "coast_hills", "coast_quays")
    }
    for materials in skins.values():
        for skin in materials:
            kinds = {node.bl_idname for node in skin.node_tree.nodes}
            assert "ShaderNodeEmission" in kinds
            assert "ShaderNodeBsdfPrincipled" not in kinds


@pytest.mark.usefixtures("charted")
def test_a_town_is_out_of_the_sea_s_wind_and_its_boats_are_not(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    winds = {}

    def felt(
        name: str, town: list[Any], style: Style, heat: Heat, *rest: Any
    ) -> bpy.types.Object:
        winds[name] = heat.env.wind_m_s
        return add_buildings(name, town, style, heat, *rest)

    monkeypatch.setattr("seascape.blender.coast.add_buildings", felt)
    scenario = _ashore()
    scene.build(scenario, "ir", cull=True)
    sea_m_s = scenario.sea.wind_speed_mps
    assert winds["coast_town"] == pytest.approx(thermal.sheltered_wind_m_s(sea_m_s))
    assert winds["coast_boats"] == pytest.approx(sea_m_s)


@pytest.mark.usefixtures("empty_blend")
def test_no_water_parts_the_square_from_the_land_around_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chart = _chart([Structure(_square(300.0, 40.0), "house", None)])
    chart.far.ground_m[chart.far.ground_m > 0.0] = 0.0
    _mapped(monkeypatch, chart)
    scenario = _ashore()
    coast.add_coast(scenario, SHORE, RADIUS_M, None, hulls=[], views=None)
    draws = substream(scenario.seed, "coast/spot")
    spot = coasts.spot(chart, 300.0, 0.0, [], draws)
    assert spot is not None
    bpy.context.view_layer.update()
    hills = bpy.data.objects["coast_hills"]
    for x_m, y_m in ((1003.0, 500.0), (-1003.0, 500.0), (0.0, 1003.0)):
        x, y = spot.world(np.array([x_m, y_m]))
        hit, at, *_ = hills.ray_cast((x, y, 500.0), (0.0, 0.0, -1.0))
        assert hit
        assert at.z > earth.sea_z_m(x, y, RADIUS_M)


@pytest.mark.usefixtures("empty_blend")
def test_low_land_far_off_stays_dry(monkeypatch: pytest.MonkeyPatch) -> None:
    chart = _chart([Structure(_square(300.0, 40.0), "house", None)])
    chart.far.ground_m[chart.far.ground_m > 0.0] = -2.0
    _mapped(monkeypatch, chart)
    coast.add_coast(_ashore(), SHORE, RADIUS_M, None, hulls=[], views=None)
    hills = np.array([v.co for v in bpy.data.objects["coast_hills"].data.vertices])
    up_m = hills[:, 2] - earth.sea_z_m(*hills[:, :2].T, RADIUS_M)
    assert up_m.max() == pytest.approx(coasts.SHORE_M, abs=0.01)


@pytest.mark.usefixtures("empty_blend")
def test_trees_stand_on_the_hills_thick_in_woods_and_sparse_in_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chart = _chart([Structure(_square(300.0, 40.0), "house", None)])
    east = chart.far.middles_m > 0.0
    chart.far.cover[east] = np.where(
        chart.far.cover[east] == coasts.TREES, coasts.GRASS, coasts.WATER
    )
    _mapped(monkeypatch, chart)
    scenario = _ashore()
    coast.add_coast(scenario, SHORE, RADIUS_M, None, hulls=[], views=None)
    spot = coasts.spot(chart, 300.0, 0.0, [], substream(scenario.seed, "coast/spot"))
    assert spot is not None
    feet = np.array([m.translation.xy for _, m in _planted("trees_coast_hills")])
    x_m, y_m = _chart_point(spot, feet).T
    assert y_m.min() > -60.0
    assert np.maximum(np.abs(x_m), np.abs(y_m)).min() > HALF_M - 60.0
    in_woods, in_fields = np.sum(x_m < -60.0), np.sum(x_m > 60.0)
    # Judgement: half to twice the share, as a wood's trees crowd each other out.
    assert 0.5 < in_fields / in_woods / trees.FIELD_TREES < 2.0


@pytest.mark.parametrize("name", ["portsmouth", "sandhamn"])
@pytest.mark.usefixtures("empty_blend")
def test_a_coast_grows_its_own_woods(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    chart = _chart([Structure(_square(300.0, 40.0), "house", None)])
    _mapped(monkeypatch, chart)
    there = SHORE.model_copy(update={"chart": name})
    summits_m = coast.add_coast(_ashore(), there, RADIUS_M, None, hulls=[], views=None)
    woods = trees.WOODS[library.library()[name].woods]
    near, far = _planted("trees_coast"), _planted("trees_coast_hills")
    assert {species for species, _ in near} == set(woods.stand)
    assert {species for species, _ in far} == set(woods.stand)
    assert {species for species, _ in _planted("bushes_coast")} == set(woods.bushes)
    tops_m = [
        m.translation.z - earth.sea_z_m(*m.translation.xy, RADIUS_M) + m.to_scale().z
        for _, m in far
    ]
    assert max(tops_m) <= max(summits_m)


@pytest.mark.usefixtures("empty_blend")
def test_the_hills_wear_their_cover(monkeypatch: pytest.MonkeyPatch) -> None:
    chart = _chart([Structure(_square(300.0, 40.0), "house", None)])
    worn = {
        coasts.TREES: "far_canopy",
        coasts.GRASS: "far_fields",
        coasts.CROPS: "far_fields",
        coasts.BUILT: "far_town",
    }
    dry = chart.far.cover != coasts.WATER
    bands = np.repeat(list(worn), len(dry) // 4)[:, None]
    chart.far.cover[:] = np.where(dry, bands, coasts.WATER)
    _mapped(monkeypatch, chart)
    scenario = _ashore()
    coast.add_coast(scenario, SHORE, RADIUS_M, None, hulls=[], views=None)
    spot = coasts.spot(chart, 300.0, 0.0, [], substream(scenario.seed, "coast/spot"))
    assert spot is not None
    ground = bpy.data.objects["coast_hills"].data
    seen = {}
    for cover, x_m in zip(worn, (-2250.0, -750.0, 750.0, 2250.0), strict=True):
        at = spot.world(np.array([x_m, 2000.0]))
        face = min(ground.polygons, key=lambda f: math.dist(f.center.xy, at))
        seen[cover] = ground.materials[face.material_index].name
    assert seen == worn


@pytest.mark.usefixtures("empty_blend", "charted")
@pytest.mark.parametrize("band", ["eo", "ir"])
def test_a_coast_wears_its_own_shore(band: str) -> None:
    around = surroundings(_ashore()) if band == "ir" else None
    built = {}
    for name in ("portsmouth", "sandhamn"):
        there = SHORE.model_copy(update={"chart": name})
        coast.add_coast(_ashore(), there, RADIUS_M, around, hulls=[], views=None)
        nodes = bpy.data.objects["coast"].active_material.node_tree.nodes
        built[name] = {n.attribute_name for n in nodes if n.type == "ATTRIBUTE"}
        bpy.ops.wm.read_factory_settings(use_empty=True)
    assert built["portsmouth"] - built["sandhamn"] == {land.BEACH, land.YARD}


@pytest.mark.usefixtures("empty_blend")
def test_nothing_grows_where_the_map_has_no_trees(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Woods in the west, grass in the middle."""
    chart = _chart([Structure(_square(300.0, 40.0), "house", None)])
    grassy = np.abs(chart.near.middles_m) < 400.0
    chart.near.cover[grassy] = np.where(
        chart.near.cover[grassy] == coasts.WATER, coasts.WATER, coasts.GRASS
    )
    _mapped(monkeypatch, chart)
    scenario = _ashore()
    coast.add_coast(scenario, SHORE, RADIUS_M, None, hulls=[], views=None)
    spot = coasts.spot(chart, 300.0, 0.0, [], substream(scenario.seed, "coast/spot"))
    assert spot is not None
    feet = np.array([m.translation.xy for _, m in _planted("(?:trees|bushes)_coast")])
    x_m, _ = _chart_point(spot, feet).T
    # By hand: a wood thins out over the cell past its last.
    assert x_m.max() < -400.0 + coasts.CELL_M


@pytest.mark.usefixtures("empty_blend")
def test_nothing_grows_on_a_shingle_beach(monkeypatch: pytest.MonkeyPatch) -> None:
    chart = _chart([Structure(_square(300.0, 40.0), "house", None)])
    _mapped(monkeypatch, chart)
    scenario = _ashore()
    spot = coasts.spot(chart, 300.0, 0.0, [], substream(scenario.seed, "coast/spot"))
    assert spot is not None
    nearest_m = {}
    for name in ("portsmouth", "sandhamn"):
        there = SHORE.model_copy(update={"chart": name})
        coast.add_coast(scenario, there, RADIUS_M, None, hulls=[], views=None)
        feet = [m.translation.xy for _, m in _planted("(?:trees|bushes)_coast")]
        x_m, y_m = _chart_point(spot, np.array(feet)).T
        nearest_m[name] = y_m[x_m < -100.0].min()
        bpy.ops.wm.read_factory_settings(use_empty=True)
    assert nearest_m["portsmouth"] > coasts.BEACH_M - coasts.CELL_M
    assert nearest_m["sandhamn"] < coasts.CELL_M


@pytest.mark.usefixtures("empty_blend", "charted")
@pytest.mark.parametrize(("limit", "most"), [("FAR_MAX", 2000), ("FAR_TRIED", 2500)])
def test_the_hills_hold_no_more_trees_than_memory_does(
    monkeypatch: pytest.MonkeyPatch, limit: str, most: int
) -> None:
    monkeypatch.setattr(trees, limit, most)
    coast.add_coast(_ashore(), SHORE, RADIUS_M, None, hulls=[], views=None)
    # Judgement: a wood fills more of its places.
    assert 400 < len(_planted("trees_coast_hills")) < most


@pytest.mark.usefixtures("empty_blend", "charted")
def test_the_whole_coast_turns_to_its_bearing() -> None:
    east = SHORE.model_copy(update={"bearing_deg": 90.0})
    scenario = _ashore()
    coast.add_coast(scenario, east, RADIUS_M, None, hulls=[], views=None)
    draws = substream(scenario.seed, "coast/spot")
    spot = coasts.spot(library.load("sandhamn"), 300.0, math.pi / 2, [], draws)
    assert spot is not None
    dry = {}
    for name in ("coast", "coast_town", "coast_hills"):
        vertices = bpy.data.objects[name].data.vertices
        points = np.array([v.co for v in vertices if v.co.z > 3.0])
        dry[name] = _chart_point(spot, points[:, :2])
    assert 0.0 <= _chart_point(spot, np.array([300.0, 0.0]))[1] < 8.0
    assert dry["coast"][:, 1].min() > 0.0
    assert np.abs(dry["coast_hills"]).max(axis=1).min() > HALF_M - 60.0
    block = dry["coast_town"][:, 1] > 200.0
    # Judgement: 12.5 m to its walls, and balconies up to 1.7 m deep.
    assert np.abs(dry["coast_town"][block] - [400.0, 300.0]).max() < 14.5


def test_a_chart_is_read_from_its_two_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A block with a courtyard, then a shed mapped as 0 m high."""
    yard = _square(0.0, 0.0, 4.0, 4.0)[::-1]
    rings = [_square(0.0, 0.0), yard, _square(50.0, 0.0, 6.0, 6.0)]
    np.savez(
        tmp_path / "map.npz",
        half_m=8.0,
        land=np.eye(4, dtype=bool),
        corner_m=np.concatenate(rings),
        corners=[4, 4, 4],
        ring_of=[0, 0, 1],
        height_m=[7.0, 0.0],
        kind=["block", "shed"],
        colour=["Red", ""],
        material=["brick", "brick"],
        roof_colour=["#808080", ""],
        roof_material=["", "slate"],
        roof_shape=["half-hipped", "sawtooth"],
    )
    near, far = np.full((2, 2), 3.0), np.full((2, 2), 90.0)
    np.savez(
        tmp_path / "terrain.npz",
        near_half_m=10.0,
        near_ground_m=near,
        near_cover=near,
        far_half_m=60.0,
        far_ground_m=far,
        far_cover=far,
    )
    monkeypatch.setattr(
        "seascape.assets.coasts.download",
        lambda name, *_: tmp_path / f"{name.removeprefix('sandhamn_')}.npz",
    )
    chart = library.load("sandhamn")
    block, shed = chart.structures
    assert block.outline_m == pytest.approx(rings[0])
    assert shed.outline_m == pytest.approx(rings[2])
    assert (block.kind, block.height_m) == ("block", 7.0)
    assert (shed.kind, shed.height_m) == ("shed", None)
    # By hand: sRGB's mid grey, 128, is 0.2159 in linear light.
    assert block.look.tile == pytest.approx((0.2159,) * 3, abs=1e-4)
    assert (block.look.wall, block.look.roof) == (library.PAINTS["red"], "hipped")
    paints = library.MATERIALS
    assert shed.look == (paints["brick"], paints["slate"], None)
    assert (chart.near.half_m, chart.far.half_m) == (10.0, 60.0)
    assert (chart.far.ground_m == 90.0).all()


@pytest.mark.parametrize(
    ("colour", "material", "looks"),
    [
        pytest.param("", "brick", library.MATERIALS["brick"], id="material"),
        pytest.param("Grey", "", library.PAINTS["gray"], id="spelling"),
        pytest.param("mahogany", "", None, id="unknown"),
        pytest.param("#ffffff", "", (library.BRIGHTEST,) * 3, id="whitest"),
        pytest.param("#000000", "", (0.0,) * 3, id="black"),
    ],
)
def test_paint_is_what_the_tags_say(
    colour: str, material: str, looks: tuple[float, float, float] | None
) -> None:
    assert library.paint(colour, material) == looks


@pytest.mark.usefixtures("charted")
def test_a_boat_on_the_shore_it_faces_is_refused() -> None:
    stranded = _ashore(objects=[target("yacht", 300.0)])
    with pytest.raises(vessels.OverlapError, match="no water off sandhamn"):
        scene.build(stranded, "eo")


def test_islands_do_not_lie_on_a_real_coast() -> None:
    island = {"range_m": 9e3, "bearing_deg": 0.0, "width_m": 500.0, "depth_m": 100.0}
    with pytest.raises(ValueError, match="own coast"):
        _ashore(land=[island | {"height_m": 9.0}])


def test_an_unknown_coast_is_refused() -> None:
    with pytest.raises(ValueError, match="no coast 'atlantis'"):
        Coast(chart="atlantis", range_m=300.0)


@pytest.fixture
def obelisk(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> library.Modelled:
    """A 40 m shaft with a glass door in its front, inland on every coast."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    shapes = {
        "shaft": ("stone", (0.0, 0.0, 20.0), (4.0, 4.0, 40.0)),
        "door": ("glass", (0.0, -2.0, 1.0), (1.0, 0.2, 2.0)),
    }
    for name, (skin, at_m, size_m) in shapes.items():
        bpy.ops.mesh.primitive_cube_add(location=at_m)
        cube = bpy.context.object
        cube.scale = Vector(size_m) / 2
        cube.name = name
        cube.data.materials.append(bpy.data.materials.new(skin))
    path = tmp_path / "obelisk.glb"
    bpy.ops.export_scene.gltf(filepath=str(path))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    monkeypatch.setattr("seascape.assets.CACHE", tmp_path / "cache")
    mark = library.Modelled(
        kind="model",
        url=path.as_uri(),
        sha256=digest(path),
        description="An obelisk.",
        east_m=-200.0,
        north_m=300.0,
        facing_deg=70.0,
        licence="CC0-1.0",
        attribution="nobody",
        zones={"stone": "paint_superstructure", "glass": "glass"},
    )
    _mapped(monkeypatch, _chart(), {"obelisk": mark})
    return mark


def test_a_landmark_faces_as_mapped(obelisk: library.Modelled) -> None:
    scenario, bearing_deg = _ashore(), 90.0
    there = SHORE.model_copy(update={"bearing_deg": bearing_deg})
    coast.add_coast(scenario, there, RADIUS_M, None, hulls=[], views=None)
    draws = substream(scenario.seed, "coast/spot")
    spot = coasts.spot(_chart(), 300.0, math.radians(bearing_deg), [], draws)
    assert spot is not None
    shaft, door = (
        np.mean(box_corners([bpy.data.objects[f"obelisk/{part}"]]), axis=0)
        for part in ("shaft", "door")
    )
    middle = _chart_point(spot, shaft[:2])
    assert middle == pytest.approx([obelisk.east_m, obelisk.north_m], abs=0.01)
    front = _chart_point(spot, door[:2]) - middle
    assert angles.bearing_deg(*front) == pytest.approx(obelisk.facing_deg, abs=0.1)


@pytest.mark.usefixtures("obelisk")
def test_a_coast_tells_how_high_its_landmark_stands() -> None:
    summits_m = coast.add_coast(_ashore(), SHORE, RADIUS_M, None, hulls=[], views=None)
    corners = box_corners([bpy.data.objects["obelisk/shaft"]])
    assert max(corner.z for corner in corners) == pytest.approx(summits_m[-1], abs=0.01)
    assert summits_m[-1] > 40.0


BEAM = library.Lighthouse(
    kind="lighthouse",
    description="A light.",
    east_m=-200.0,
    north_m=300.0,
    facing_deg=0.0,
    tower=Tower(
        sides=24,
        stages=(Stage(to_m=20.0, foot_m=6.0, head_m=5.0, paint="white"),),
        lantern_m=3.0,
        glass_m=22.0,
        height_m=24.0,
        roof="black",
    ),
)


def test_a_church_takes_the_towers_mapped_in_it() -> None:
    church = Structure(_square(0.0, 0.0, 30.0, 15.0), "church", None)
    twice = church._replace(kind="tower")
    belfry = Structure(_square(-12.0, 0.0, 5.0, 5.0), "tower", 27.0)
    beside = Structure(_square(40.0, 0.0, 5.0, 5.0), "tower", None)
    own, alone = coasts.steepled([twice, church, belfry, beside])
    assert own.kind == "church"
    [taken] = own.towers
    assert taken.height_m == 27.0
    np.testing.assert_array_equal(taken.outline_m, belfry.outline_m)
    assert (alone.kind, alone.towers) == ("tower", ())


def test_only_a_small_church_without_a_tower_is_low() -> None:
    belfry = BellTower(_square(-6.0, 0.0, 3.0, 3.0), 20.0)
    chapel = Structure(_square(0.0, 0.0, 16.0, 6.0), "church", None)
    spot = coasts.Spot((0.0, 0.0), np.eye(2))
    ground = coasts.ground(_chart(), substream(0, "ground"))
    low_m, high_m = (
        coasts.founded(it, ground, spot, RADIUS_M, substream(0, "walls")).height_m
        for it in (chapel, chapel._replace(towers=(belfry,)))
    )
    # By hand: 0.55 of 6 m, and the least of any church.
    assert low_m == pytest.approx(3.3)
    assert high_m > 7.0


def test_a_bright_tint_keeps_its_hue() -> None:
    pale, half = library.paint("#ffbcbc", ""), srgb_hex_decode("#ffbcbc")
    assert pale == pytest.approx([library.BRIGHTEST * c for c in half])


def test_a_church_s_tower_and_look_go_where_it_does() -> None:
    corner = _square(-12.0, 0.0, 5.0, 5.0)
    outline = _square(0.0, 0.0, 30.0, 15.0)
    look = Look(wall=(0.3, 0.1, 0.1))
    church = Structure(outline, "church", None, (BellTower(corner, None),), look)
    spot = coasts.Spot((900.0, 40.0), np.array([(0.0, -1.0), (1.0, 0.0)]))
    ground = coasts.ground(_chart(), substream(0, "ground"))
    stood = coasts.founded(church, ground, spot, RADIUS_M, substream(0, "walls"))
    [tower] = stood.towers
    np.testing.assert_allclose(tower.outline_m, spot.world(corner))
    assert stood.look == look


def _standing(chart: Chart, plot: np.ndarray) -> list[Structure]:
    stands = coasts.standing(chart, np.random.default_rng(0), [plot])
    return [structure for structure, _ in stands]


def test_a_landmark_clears_the_buildings_on_its_plot_but_no_pier() -> None:
    """A quay is built apart from the town."""
    quay = Structure(_square(-60.0, -60.0, 20.0, 110.0), "pier", None)
    pier = Structure(_square(0.0, 0.0, 4.0, 4.0), "pier", None)
    house = Structure(_square(0.0, 0.0), "house", None)
    beside = Structure(_square(60.0, 0.0), "house", None)
    chart = _chart([quay, pier, house, beside])
    assert _standing(chart, _square(0.0, 0.0, 20.0, 20.0)) == [pier, beside]


def test_parts_of_one_building_draw_the_same() -> None:
    part = Structure(_square(0.0, 0.0), "block", 20.0, building=7)
    beside = Structure(_square(60.0, 0.0), "block", 20.0, building=8)
    stands = coasts.standing(_chart([part, beside, part]), np.random.default_rng(0), [])
    hall, other, wing = [(own.random(), own.spawn(1)[0].random()) for _, own in stands]
    assert hall == wing != other


def test_a_long_landmark_clears_no_building_beside_it() -> None:
    beside = Structure(_square(0.0, 15.0), "house", None)
    assert _standing(_chart([beside]), _square(0.0, 0.0, 40.0, 6.0)) == [beside]


def test_a_lighthouse_replaces_the_building_mapped_there(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mapped = Structure(_square(-201.0, 301.0, 4.0, 4.0), "tower", 60.0)
    beside = Structure(_square(-180.0, 300.0), "house", None)
    _mapped(monkeypatch, _chart([mapped, beside]), {"light": BEAM})
    bpy.ops.wm.read_factory_settings(use_empty=True)
    coast.add_coast(_ashore(), SHORE, RADIUS_M, None, hulls=[], views=None)
    town = box_corners([bpy.data.objects["coast_town"]])
    assert 0.0 < np.ptp(town, axis=0)[2] < 40.0


def _painted(name: str) -> dict[tuple[str | float, ...], tuple[float, ...]]:
    """Each face's colour, by `name` and its middle in world."""
    mesh = bpy.data.objects[name].data
    colours = mesh.attributes[RGB].data
    return {
        (name, *face.center): tuple(colour.vector)
        for face, colour in zip(mesh.polygons, colours, strict=True)
    }


def test_a_landmark_changes_no_other_building_or_boat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    houses = [
        Structure(_square(x_m, 300.0), "house", None) for x_m in (-200.0, 0.0, 100.0)
    ]
    pontoon = Structure(_square(0.0, -60.0, 2.4, 110.0), "pier", None)
    berth = BEAM.model_copy(update={"east_m": 8.0, "north_m": -60.0})
    built = []
    for landmarks in ({}, {"light": BEAM, "berth": berth}):
        _mapped(monkeypatch, _chart([*houses, pontoon]), landmarks)
        bpy.ops.wm.read_factory_settings(use_empty=True)
        coast.add_coast(_ashore(), SHORE, RADIUS_M, None, hulls=[], views=None)
        built.append(_painted("coast_town") | _painted("coast_boats"))
    before, after = built
    assert {name for name, *_ in after} == {"coast_town", "coast_boats"}
    assert {name for name, *_ in before.keys() - after} == {"coast_town", "coast_boats"}
    assert after.items() <= before.items()


@pytest.mark.parametrize("kind", [coasts.standing, coasts.moored])
def test_each_building_and_boat_has_its_own_draws(kind: Callable) -> None:
    houses = [Structure(_square(x_m, 300.0), "house", None) for x_m in (0.0, 100.0)]
    pontoon = Structure(_square(0.0, -60.0, 2.4, 110.0), "pier", None)
    drawn = kind(_chart([*houses, pontoon]), np.random.default_rng(0), [])
    draws = {own.random() for _, own in drawn}
    assert len(draws) == len(drawn) > 1


def _moored() -> library.MooredShip:
    [ship] = [
        mark
        for mark in library.library()["portsmouth"].landmarks.values()
        if isinstance(mark, library.MooredShip)
    ]
    return ship.model_copy(
        update={"east_m": 0.0, "north_m": -500.0, "facing_deg": 90.0}
    )


def test_a_ship_floats_where_it_is_mapped(monkeypatch: pytest.MonkeyPatch) -> None:
    mapped = Structure(_square(0.0, -500.0, 100.0, 12.0), "block", None)
    beside = Structure(_square(0.0, 100.0), "house", None)
    _mapped(monkeypatch, _chart([mapped, beside]), {"ship": _moored()})
    bpy.ops.wm.read_factory_settings(use_empty=True)
    coast.add_coast(_ashore(), SHORE, RADIUS_M, None, hulls=[], views=None)
    ship = box_corners([bpy.data.objects["ship"]])
    earth_drop_m = 0.1
    foot_m = min(corner.z for corner in ship)
    assert foot_m == pytest.approx(-ships.UNDER_M, abs=earth_drop_m)
    town = box_corners([bpy.data.objects["coast_town"]])
    assert np.ptp(town, axis=0)[:2].max() < 60.0


def _crane(kind: CraneName, north_m: float, facing_deg: float) -> library.Crane:
    return library.Crane(
        kind="crane",
        description="A crane.",
        crane=kind,
        east_m=0.0,
        north_m=north_m,
        facing_deg=facing_deg,
    )


def test_a_crane_stands_on_the_ground(monkeypatch: pytest.MonkeyPatch) -> None:
    _mapped(monkeypatch, _chart(), {"crane": _crane("mobile", 300.0, 180.0)})
    bpy.ops.wm.read_factory_settings(use_empty=True)
    coast.add_coast(_ashore(), SHORE, RADIUS_M, None, hulls=[], views=None)
    crane = bpy.data.objects["crane"]
    assert crane.matrix_world.translation.z == pytest.approx(30.0, abs=0.1)


def test_a_crane_varies_with_the_seed(monkeypatch: pytest.MonkeyPatch) -> None:
    _mapped(monkeypatch, _chart(), {"crane": _crane("mobile", 300.0, 180.0)})
    heights = set()
    for seed in (0, 1):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        scenario = _ashore().model_copy(update={"seed": seed})
        coast.add_coast(scenario, SHORE, RADIUS_M, None, hulls=[], views=None)
        heights.add(round(bpy.data.objects["crane"].dimensions.z, 3))
    assert len(heights) == 2


@pytest.mark.usefixtures("empty_blend")
def test_a_town_s_quays_keep_clear_of_a_crane(monkeypatch: pytest.MonkeyPatch) -> None:
    pier = Structure(_square(400.0, -200.0, 60.0, 60.0), "pier", None)
    house = Structure(_square(600.0, 100.0, 40.0, 40.0), "block", 30.0)
    crane = _crane("mobile", -200.0, 90.0).model_copy(update={"east_m": 380.0})
    _mapped(monkeypatch, _chart([pier, house]), {"crane": crane})
    stood = _placed(monkeypatch)["coast_quays"]
    ground_m = bpy.data.objects["crane"].matrix_world.translation.z
    # Judgement: a car's or a container's foot is not told from paint on the ground.
    goods = stood[stood[:, 2] > ground_m + 0.5]
    under = (np.abs(goods[:, :2] - [380.0, -200.0]) < [7.0, 9.0]).all(axis=1)
    assert not under.any()


@pytest.mark.usefixtures("empty_blend")
def test_goods_keep_clear_of_a_hoist_s_overhang(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Its machinery hangs out past its wheels."""
    pier = Structure(_square(400.0, -200.0, 60.0, 60.0), "pier", None)
    house = Structure(_square(600.0, 100.0, 40.0, 40.0), "block", 30.0)
    hoist = _crane("hoist", -183.0, 0.0).model_copy(update={"east_m": 400.0})
    _mapped(monkeypatch, _chart([pier, house]), {"hoist": hoist})
    stood = _placed(monkeypatch)["coast_quays"]
    stands = bpy.data.objects["hoist"]
    own = np.array([v.co for v in stands.data.vertices])
    low = own[own[:, 2] < own[:, 2].min() + 5.0, :2] + [400.0, -183.0]
    # Judgement: a car's or a container's foot is not told from paint on the ground.
    goods = stood[stood[:, 2] > stands.matrix_world.translation.z + 0.5, :2]
    under = ((goods > low.min(axis=0)) & (goods < low.max(axis=0))).all(axis=1)
    assert not under.any()


def test_a_landmark_s_plot_lies_under_where_it_stands() -> None:
    base_m = np.array([(-3.0, -1.0), (5.0, -1.0), (5.0, 9.0), (-3.0, 9.0)])
    plan = coasts.plot((100.0, 50.0), 0.5, base_m)
    # By hand: a front at 0.5 rad looks along (sin, cos), its right along (cos, -sin).
    ahead, right = np.array([(0.4794, 0.8776), (0.8776, -0.4794)])
    corners = (100.0, 50.0) + base_m[:, :1] * right + base_m[:, 1:] * ahead
    apart_m = np.linalg.norm(plan[:, None] - corners, axis=2)
    assert apart_m.min(axis=0) == pytest.approx(np.zeros(4), abs=0.01)


def _ferry(east_m: float, north_m: float) -> library.MooredBoat:
    return library.MooredBoat(
        kind="boat",
        description="A ferry.",
        boat="ferry",
        east_m=east_m,
        north_m=north_m,
        facing_deg=90.0,
    )


@pytest.mark.usefixtures("empty_blend")
def test_a_boat_beside_a_town_s_quay_floats(monkeypatch: pytest.MonkeyPatch) -> None:
    """A quay's ground reaches out past its wall, under the boat."""
    house = Structure(_square(700.0, 60.0), "house", None)
    # By hand: her side, 3 m off her middle, lies 1 m off the shore at y = 0.
    tug = _ferry(700.0, -4.0).model_copy(update={"boat": "tug"})
    _mapped(monkeypatch, _chart([house]), {"tug": tug})
    coast.add_coast(_ashore(), SHORE, RADIUS_M, None, hulls=[], views=None)
    corners = triangles([bpy.data.objects["tug"]]).reshape(-1, 3)
    up_m = corners[:, 2] - earth.sea_z_m(*corners[:, :2].T, RADIUS_M)
    assert up_m.min() == pytest.approx(-boats.UNDER_M, abs=0.01)


@pytest.mark.usefixtures("empty_blend")
def test_a_moored_boat_s_whole_berth_is_kept_clear(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Of the ownship and of leisure boats, which would fill the pontoon."""
    pontoon = Structure(_square(0.0, -60.0, 2.4, 110.0), "pier", None)
    _mapped(monkeypatch, _chart([pontoon]), {"ferry": _ferry(35.0, -60.0)})
    seen = []
    spot = coasts.spot
    monkeypatch.setattr(
        "seascape.physics.coasts.spot",
        lambda chart, *args: seen.append(chart) or spot(chart, *args),
    )
    coast.add_coast(_ashore(), SHORE, RADIUS_M, None, hulls=[], views=None)
    berths = [s.outline_m for s in seen[0].structures if s.kind == "boat"]
    [ferry] = [plan for plan in berths if np.ptp(plan[:, 0]) > 60.0]
    assert np.ptp(ferry, axis=0) == pytest.approx([66.4, 14.2], abs=0.5)
    others = [cv2.convexHull(p.astype("f4")) for p in berths if p is not ferry]
    assert others
    over = [cv2.intersectConvexConvex(p, ferry.astype("f4"))[0] for p in others]
    assert max(over) == 0.0


@pytest.mark.usefixtures("empty_blend")
def test_a_boat_s_fenders_heat_as_neither_her_paint_nor_a_house(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tug = _ferry(0.0, -100.0).model_copy(update={"boat": "tug"})
    house = Structure(_square(300.0, 60.0), "house", None)
    _mapped(monkeypatch, _chart([house]), {"tug": tug})
    around = surroundings(_ashore())
    coast.add_coast(_ashore(), SHORE, RADIUS_M, around, hulls=[], views=None)
    boat, town = _hottest("tug"), _hottest("coast_town")
    assert boat["building_trim"] != pytest.approx(boat["building_iron"])
    assert boat["building_trim"] != pytest.approx(town["building_trim"])


def test_warrior_s_masts_are_as_tall_as_published() -> None:
    ship = _moored().ship
    foot_m = 0.3048
    tallest_m = max(mast.truck_m for mast in ship.masts) - ship.rail_m
    assert tallest_m == pytest.approx(180.0 * foot_m, abs=1.0)


MAST = Mast(0.0, 1.0, 28.0, 32.0, 45.0, 60.0, ())


@pytest.mark.parametrize(
    ("changed", "said"),
    [
        ({"beam_m": 0.0}, "sizes must be > 0"),
        ({"sprit_m": 0.0}, "sizes must be > 0"),
        ({"rail_m": 2.0}, "top the paint"),
        ({"rake_deg": 90.0}, "lean aft"),
        ({"sprit_up_m": 5.0}, "rise over the rail"),
        ({"funnels": [Funnel(0.0, 2.0, 5.0)]}, "rise over the rail"),
        ({"funnels": [Funnel(0.0, 0.0, 15.0)]}, "must stand on the hull"),
        ({"masts": []}, "needs a mast"),
        ({"masts": [MAST, MAST._replace(top_m=20.0)]}, "no two masts"),
        ({"masts": [MAST._replace(cap_m=20.0)]}, "heights must rise"),
        ({"masts": [MAST._replace(at_m=70.0)]}, "must stand on the hull"),
        ({"masts": [MAST._replace(gaff_m=-9.0)]}, "gaff must clear"),
        ({"masts": [MAST._replace(top_m=11.0, gaff_m=9.0)]}, "gaff must clear"),
        ({"long_m": 14.0}, "outrun its gallery"),
        ({"ports": Ports(-40.0, 30.0, 0, 5.6)}, "in the black paint"),
        ({"ports": Ports(-40.0, 30.0, 9, 2.8)}, "in the black paint"),
        ({"ports": Ports(-40.0, 30.0, 9, 9.0)}, "in the black paint"),
        ({"ports": Ports(-40.0, 63.0, 9, 5.6)}, "must stand on the hull"),
        ({"davits_m": [63.0]}, "must stand on the hull"),
        ({"cowls_m": [70.0]}, "must stand on the hull"),
        ({"steps_m": 60.0}, "must stand on the hull"),
        ({"masts": [MAST._replace(yards=(Yard(25.0, 0.0),))]}, "must cross its mast"),
        ({"masts": [MAST._replace(yards=(Yard(90.0, 9.0),))]}, "must cross its mast"),
    ],
)
def test_a_ship_that_cannot_float_is_refused(
    changed: dict[str, Any], said: str
) -> None:
    ship = _moored().ship._asdict() | changed
    body = _moored().model_dump() | {"ship": ship}
    with pytest.raises(ValueError, match=said):
        library.MooredShip.model_validate(body)


def test_a_ship_needs_no_funnel() -> None:
    ship = _moored().ship._replace(funnels=())
    body = _moored().model_dump() | {"ship": ship._asdict()}
    assert library.MooredShip.model_validate(body).ship.funnels == ()


def _keep() -> library.StoneKeep:
    marks = library.library()["bergen"].landmarks.values()
    return next(mark for mark in marks if isinstance(mark, library.StoneKeep))


ROW = Row(sill_m=10.0, wide_m=1.6, tall_m=3.0, front=5)
BESIDE_THE_GABLE = Row(sill_m=23.0, wide_m=1.0, tall_m=2.0, front=0, side=2)


@pytest.mark.parametrize(
    ("changed", "said"),
    [
        ({"deep_m": 4.0}, "enclose a room"),
        ({"ridge_m": 20.0}, "top its walls"),
        ({"rows": [ROW._replace(sill_m=0.1)]}, "size and a sill"),
        ({"rows": [ROW._replace(wide_m=0.0)]}, "size and a sill"),
        ({"rows": [ROW._replace(front=12)]}, "side by side"),
        ({"wall_m": 1.5, "rows": []}, "enclose a room"),
        ({"rows": [ROW._replace(tall_m=11.0)]}, "under the wall's top"),
        ({"rows": [ROW._replace(tall_m=0.7)]}, "taller than its arch"),
        ({"rows": [ROW, ROW._replace(sill_m=13.3)]}, "must not overlap"),
        ({"rows": [ROW._replace(front=0, side=7)]}, "side by side"),
        ({"stepped": True, "rows": [BESIDE_THE_GABLE]}, "under the wall's top"),
        ({"rows": [ROW._replace(sill_m=17.3)]}, "under the wall's top"),
        ({"ledges_m": [11.0], "rows": [ROW]}, "miss the windows"),
        ({"ledges_m": [9.0, 9.2]}, "must not touch"),
        ({"ledges_m": [20.2]}, "run round the walls"),
        ({"turret": Turret(9.0, 2.6, 25.0, 34.0)}, "rise from the walk"),
        ({"turret": Turret(0.0, 2.6, 21.0, 34.0)}, "rise from the walk"),
        ({"turret": Turret(0.0, 12.0, 25.0, 34.0)}, "rise from the walk"),
    ],
)
def test_a_keep_that_cannot_stand_is_refused(
    changed: dict[str, Any], said: str
) -> None:
    keep = _keep().keep._asdict() | changed
    with pytest.raises(ValueError, match=said):
        library.StoneKeep.model_validate(_keep().model_dump() | {"keep": keep})


def test_a_stepped_gable_may_hold_a_window_over_the_walls() -> None:
    middle = BESIDE_THE_GABLE._replace(side=1)
    keep = _keep().keep._asdict() | {"stepped": True, "rows": [middle]}
    body = _keep().model_dump() | {"keep": keep}
    assert library.StoneKeep.model_validate(body).keep.rows == (middle,)


def test_a_keep_replaces_the_building_mapped_there(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    keep = _keep().model_copy(update={"east_m": -200.0, "north_m": 300.0})
    mapped = Structure(_square(-201.0, 301.0), "tower", 60.0)
    beside = Structure(_square(-150.0, 300.0), "house", None)
    _mapped(monkeypatch, _chart([mapped, beside]), {"keep": keep})
    bpy.ops.wm.read_factory_settings(use_empty=True)
    coast.add_coast(_ashore(), SHORE, RADIUS_M, None, hulls=[], views=None)
    town = box_corners([bpy.data.objects["coast_town"]])
    assert np.ptp(town, axis=0)[2] < 40.0
    turret = keep.keep.turret
    assert turret is not None
    tip_m = turret.tip_m
    stands = box_corners([bpy.data.objects["keep"]])
    assert np.ptp(stands, axis=0)[2] == pytest.approx(tip_m, abs=0.1)


@pytest.mark.parametrize(
    ("body", "lean_deg"), [("light", 7.5), ("ship", 15.0)], ids=["lighthouse", "spars"]
)
def test_what_is_round_has_no_flat_sides(
    monkeypatch: pytest.MonkeyPatch, body: str, lean_deg: float
) -> None:
    """By hand: a corner of n sides leans 180 / n degrees from the side beside it."""
    round_ones = {"light": BEAM, "ship": _moored()}
    _mapped(monkeypatch, _chart(), {body: round_ones[body]})
    bpy.ops.wm.read_factory_settings(use_empty=True)
    coast.add_coast(_ashore(), SHORE, RADIUS_M, None, hulls=[], views=None)
    mesh = bpy.data.objects[body].data
    shaded = np.array([n.vector for n in mesh.corner_normals])
    flat = np.array([p.normal for p in mesh.polygons for _ in p.loop_indices])
    leans = np.degrees(np.arccos(np.clip((shaded * flat).sum(1), -1.0, 1.0)))
    assert np.isclose(leans, lean_deg, atol=0.5).any()


def test_a_lighthouse_with_eight_sides_keeps_them_flat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Flared as Guia's is, where its sides turn by less than 40 degrees."""
    flared = Stage(to_m=20.0, foot_m=5.0, head_m=45.0, paint="white")
    tower = BEAM.tower._replace(sides=8, stages=(flared,))
    light = BEAM.model_copy(update={"tower": tower})
    _mapped(monkeypatch, _chart(), {"light": light})
    bpy.ops.wm.read_factory_settings(use_empty=True)
    coast.add_coast(_ashore(), SHORE, RADIUS_M, None, hulls=[], views=None)
    mesh = bpy.data.objects["light"].data
    shaded = np.array([n.vector for n in mesh.corner_normals])
    flat = np.array([p.normal for p in mesh.polygons for _ in p.loop_indices])
    np.testing.assert_allclose(shaded, flat, atol=1e-3)


def _hottest(name: str) -> dict[str, float]:
    """The most each of an object's materials radiates, by its name."""
    return {
        skin.name.partition(".")[0]: max(
            np.max(node.image.pixels[:])
            for node in skin.node_tree.nodes
            if node.bl_idname == "ShaderNodeTexImage"
        )
        for skin in bpy.data.objects[name].data.materials
    }


def test_a_lighthouse_s_iron_and_stone_heat_apart_in_lwir(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mapped(monkeypatch, _chart(), {"light": BEAM})
    bpy.ops.wm.read_factory_settings(use_empty=True)
    around = surroundings(_ashore())
    coast.add_coast(_ashore(), SHORE, RADIUS_M, around, hulls=[], views=None)
    hottest = _hottest("light")
    assert hottest["building_iron"] != pytest.approx(hottest["building_trim"])


STAGE = {"to_m": 9.0, "foot_m": 4.0, "head_m": 4.0, "paint": "red"}


@pytest.mark.parametrize(
    ("changed", "said"),
    [
        ({"stages": [STAGE, STAGE]}, "top what is under"),
        ({"glass_m": 8.0}, "top what is under"),
        ({"stages": []}, "needs a stage"),
        ({"lantern_m": 4.5}, "must fit on its last stage"),
        ({"stages": [STAGE | {"foot_m": -4.0}]}, "widths must be > 0"),
        ({"stages": [STAGE | {"gallery_m": 3.0}]}, "gallery must stand out"),
    ],
)
def test_a_lighthouse_that_cannot_stand_is_refused(
    changed: dict[str, Any], said: str
) -> None:
    tower = {
        "sides": 4,
        "stages": [STAGE],
        "lantern_m": 2.0,
        "glass_m": 11.0,
        "height_m": 12.0,
        "roof": "red",
    }
    body = BEAM.model_dump() | {"tower": tower | changed}
    with pytest.raises(ValueError, match=said):
        library.Lighthouse.model_validate(body)


def _slope(low_m: float, high_m: float) -> coasts.Ground:
    """Ground rising to the chart's east, `low_m` to `high_m` over 100 m."""
    ground = coasts.ground(_chart(), substream(0, "ground"))
    up_m = np.interp(ground.x_m, (-50.0, 50.0), (low_m, high_m))
    return ground._replace(up_m=np.tile(up_m[:, None], len(up_m)).astype(np.float32))


@pytest.mark.parametrize(
    ("low_m", "foot_m"), [(10.0, 14.0), (-10.0, 0.0)], ids=["land", "sea"]
)
def test_a_landmark_stands_on_the_lowest_ground_under_it(
    low_m: float, foot_m: float
) -> None:
    base_m = np.array([[0.0, -10.0], [0.0, 10.0]])
    spot = coasts.Spot((0.0, 0.0), np.eye(2))
    land = _slope(low_m, low_m + 10.0)
    east = coasts.stood((0.0, 0.0), math.pi / 2, base_m, land, spot, RADIUS_M)
    assert east[2, 3] == pytest.approx(foot_m, abs=0.01)


def _skins(*landmarks: str) -> dict[str, str]:
    """What each part of `landmarks` wears."""
    return {
        name: bpy.data.objects[name].active_material.name
        for which in landmarks
        for name in (f"{which}/shaft", f"{which}/door")
    }


def test_landmarks_radiate_as_their_zones(
    monkeypatch: pytest.MonkeyPatch, obelisk: library.Modelled
) -> None:
    """Two of them, whose materials share names, one with the coast's stones."""
    zones = {"stone": "paint_hull", "glass": "glass"}
    west = obelisk.model_copy(update={"zones": zones})
    _mapped(monkeypatch, _chart(), {"east": obelisk, "west": west})
    around = surroundings(_ashore())
    coast.add_coast(_ashore(), SHORE, RADIUS_M, around, hulls=[], views=None)
    shaft, door = "thermal_paint_superstructure_dry", "thermal_glass_dry"
    assert _skins("east", "west") == {
        "east/shaft": shaft,
        "east/door": door,
        "west/shaft": "thermal_paint_hull_dry",
        "west/door": door,
    }


def test_a_landmark_with_an_unzoned_material_is_named(
    monkeypatch: pytest.MonkeyPatch, obelisk: library.Modelled
) -> None:
    half = obelisk.model_copy(update={"zones": {"stone": "paint_superstructure"}})
    _mapped(monkeypatch, _chart(), {"obelisk": half})
    with pytest.raises(ValueError, match=r"obelisk.*glass"):
        coast.add_coast(_ashore(), SHORE, RADIUS_M, None, hulls=[], views=None)


@pytest.mark.usefixtures("obelisk")
def test_a_landmark_with_a_bare_part_is_named(monkeypatch: pytest.MonkeyPatch) -> None:
    def bared(path: Path) -> set[bpy.types.Object]:
        parts = load_mesh(path)
        lid = bpy.data.objects.new("lid", bpy.data.meshes.new("lid"))
        bpy.context.scene.collection.objects.link(lid)
        return parts | {lid}

    monkeypatch.setattr("seascape.blender.coast.load_mesh", bared)
    with pytest.raises(ValueError, match=r"obelisk.*none"):
        coast.add_coast(_ashore(), SHORE, RADIUS_M, None, hulls=[], views=None)


ROWS = [
    library.PalmRow(kind="fan", line_m=[(-300, 200), (-300, 250)], spacing_m=10.0),
    library.PalmRow(kind="date", line_m=[(200, 300), (230, 300)], spacing_m=10.0),
]


def _palms(kind: str) -> list[bpy.types.Object]:
    return [o for o in bpy.data.objects if o.name.startswith(f"palm_{kind}")]


def test_palms_stand_in_their_rows_on_the_ground(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    _mapped(monkeypatch, _chart(), palms=ROWS)
    scenario = _ashore()
    summits_m = coast.add_coast(scenario, SHORE, RADIUS_M, None, hulls=[], views=None)
    draws = substream(scenario.seed, "coast/spot")
    spot = coasts.spot(_chart(), 300.0, 0.0, [], draws)
    assert spot is not None
    bpy.context.view_layer.update()
    fans, dates = _palms("fan"), _palms("date")
    assert (len(fans), len(dates)) == (6, 4)
    assert len({palm.data.name for palm in fans}) > 1
    assert len({palm.rotation_euler.z for palm in fans}) == 6
    feet = np.array([_chart_point(spot, np.array(o.location[:2])) for o in fans])
    assert feet[:, 0] == pytest.approx(-300.0, abs=3.0)
    assert np.sort(feet[:, 1]) == pytest.approx(np.arange(200, 251, 10), abs=3.0)
    for palm in fans + dates:
        sea_m = earth.sea_z_m(*palm.location[:2], RADIUS_M)
        assert palm.location.z - sea_m == pytest.approx(30.0, abs=0.01)
    tops_m = [max(c.z for c in box_corners(row)) for row in (fans, dates)]
    assert summits_m[-2:] == pytest.approx(tops_m, abs=0.01)


def test_palms_leave_the_rest_of_a_coast_as_it_was(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def trees_at() -> np.ndarray:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        coast.add_coast(_ashore(), SHORE, RADIUS_M, None, hulls=[], views=None)
        return np.array([at.translation for _, at in _planted("trees_coast")])

    _mapped(monkeypatch, _chart())
    bare = trees_at()
    _mapped(monkeypatch, _chart(), palms=ROWS)
    assert np.array_equal(trees_at(), bare)


def test_a_palm_s_fronds_radiate_as_leaves_and_its_trunk_as_wood(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    _mapped(monkeypatch, _chart(), palms=ROWS[:1])
    around = surroundings(_ashore())
    coast.add_coast(_ashore(), SHORE, RADIUS_M, around, hulls=[], views=None)
    palm = _palms("fan")[0].data
    worn = [palm.materials[f.material_index].name for f in palm.polygons]
    top_m = np.array([f.center.z for f in palm.polygons])
    assert worn[top_m.argmin()] == "bark_palm_fan"
    assert worn[top_m.argmax()] == "leaf_palm_fan"


@pytest.mark.parametrize(
    ("apart_m", "gap_m"), [(5.0, 5.0), (7.0, 40.0 / 6.0), (99.0, 40.0)]
)
def test_a_row_is_spaced_evenly_round_its_corners(apart_m: float, gap_m: float) -> None:
    line_m = np.array([[0.0, 0.0], [20.0, 0.0], [20.0, 20.0]])
    at_m = coasts.spaced(line_m, apart_m)
    along_m = at_m.sum(axis=1)
    assert ((at_m[:, 1] == 0.0) | (at_m[:, 0] == 20.0)).all()
    assert np.diff(along_m) == pytest.approx(gap_m)
    assert (at_m[0], at_m[-1]) == (pytest.approx(line_m[0]), pytest.approx(line_m[-1]))
