"""Real coasts, on a made-up chart: no test downloads one."""

import math
from collections.abc import Sequence
from itertools import pairwise
from typing import Any

import bpy
import numpy as np
import pytest

from seascape.blender import coast, scene, vessels
from seascape.config import Coast, substream
from seascape.config.scenario import Scenario
from seascape.physics import coasts, earth
from seascape.physics.buildings import Footprint, raised
from seascape.physics.coasts import Chart, Relief, Structure
from seascape.physics.houses import Part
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


@pytest.mark.parametrize("bearing_deg", [0.0, 30.0, -90.0])
def test_the_shore_lies_at_its_range_and_bearing(bearing_deg: float) -> None:
    turn = math.radians(bearing_deg)
    ahead = np.array([math.sin(turn), math.cos(turn)])
    for seed in range(5):
        spot = _spot(seed, bearing_deg=bearing_deg)
        assert spot is not None
        aim = _chart_point(spot, 300.0 * ahead)
        # By hand: a shore cell's middle is within 8 m of the line y = 0.
        assert 0.0 <= aim[1] < 8.0
        water = [_chart_point(spot, along * ahead)[1] for along in range(0, 280, 5)]
        assert max(water) < 0.0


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
    # By hand: half of 200, and a fifth of the rest, at three standard deviations.
    assert near == pytest.approx(0.6, abs=0.11)


def test_the_ground_is_the_satellite_s_inland_and_the_sea_s_at_the_shore() -> None:
    ground = coasts.ground(_chart(), substream(0, "ground"))
    y_m = ground.x_m
    assert ground.up_m[:, y_m > 100.0] == pytest.approx(30.0)
    assert (ground.up_m[:, y_m < -4.0] < 0.0).all()
    assert (ground.up_m[:, y_m > 4.0] > 0.0).all()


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
    [("block", 33.0, 33.0, 33.0), ("house", None, 3.0, 8.0), ("shed", None, 2.0, 4.0)],
)
def test_walls_stand_as_mapped_or_as_their_kind(
    kind: coasts.Kind, mapped_m: float | None, low_m: float, high_m: float
) -> None:
    structure = Structure(_square(0.0, 0.0, 6.0, 6.0), kind, mapped_m)
    assert low_m <= coasts.walls_m(structure, substream(0, "walls")) <= high_m


def _solid_m3(footprint: Footprint) -> float:
    """The volume its faces enclose over its foot, by the divergence theorem; a face
    turned inside out takes its share off.
    """
    volume = 0.0
    for face in raised(footprint, substream(0, "roof")):
        corners = face.corners_m - [*footprint.outline_m[0], footprint.foot_m]
        for b, c in pairwise(corners[1:]):
            volume += float(np.dot(corners[0], np.cross(b, c))) / 6
    return volume


L_SHAPE = np.array([[0, 0], [40, 0], [40, 15], [15, 15], [15, 40], [0, 40]], float)


@pytest.mark.parametrize("turn_deg", [0.0, 35.0, 90.0])
@pytest.mark.parametrize(
    ("outline", "gabled"),
    [
        pytest.param(_square(4000.0, 900.0), True, id="house"),
        pytest.param(L_SHAPE, False, id="L"),
        pytest.param(_square(0.0, 0.0, 60.0, 40.0), False, id="wide"),
    ],
)
def test_a_building_fills_its_outline(
    outline: np.ndarray, gabled: bool, turn_deg: float
) -> None:
    turn = math.radians(turn_deg)
    R = np.array([[math.cos(turn), -math.sin(turn)], [math.sin(turn), math.cos(turn)]])
    footprint = Footprint(outline @ R.T, 5.0, 3.0, 8.0, "house")
    faces = raised(footprint, substream(0, "roof"))
    top_m = max(face.corners_m[:, 2].max() for face in faces)
    box_m3 = Structure(outline, "house", None).area_m2 * 10.0
    if gabled:
        # By hand: a roof is half its box.
        assert _solid_m3(footprint) == pytest.approx(
            box_m3 * (1 + (top_m - 13.0) / 20.0), rel=1e-3
        )
        assert top_m > 13.0
    else:
        assert _solid_m3(footprint) == pytest.approx(box_m3, rel=1e-6)
        assert top_m == 13.0
    assert min(face.corners_m[:, 2].min() for face in faces) == 3.0


def test_a_high_rise_has_a_flat_roof() -> None:
    tower = Footprint(_square(0.0, 0.0), 5.0, 3.0, 40.0, "block")
    faces = raised(tower, substream(0, "roof"))
    assert max(face.corners_m[:, 2].max() for face in faces) == 45.0


def test_windows_are_counted_from_the_floor() -> None:
    faces = raised(Footprint(L_SHAPE, 5.0, 3.0, 8.0, "block"), substream(0, "roof"))
    walls = [face for face in faces if face.part is Part.WALL]
    for wall in walls:
        assert wall.wall_m[:, 1] == pytest.approx(wall.corners_m[:, 2] - 5.0)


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
    monkeypatch.setattr("seascape.assets.coasts.load", lambda _: chart)


SHORE = Coast(chart="sandhamn", range_m=300.0)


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


@pytest.mark.usefixtures("empty_blend", "charted")
def test_a_building_stands_on_its_ground_and_a_pier_over_the_sea() -> None:
    summits_m = coast.add_coast(_ashore(), SHORE, RADIUS_M, None, hulls=[], views=None)
    town = np.array([v.co for v in bpy.data.objects["coast_town"].data.vertices])
    up_m = town[:, 2] - earth.sea_z_m(*town[:, :2].T, RADIUS_M)
    assert up_m.max() == pytest.approx(30.0 + 90.0, abs=0.1)
    assert max(summits_m) >= town[:, 2].max()
    deck = up_m[np.isclose(up_m, coasts.DECK_M + 0.6, atol=0.05)]
    assert len(deck) == 4 * 3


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
