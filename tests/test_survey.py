"""What `survey` makes of the map and the satellites, from both drawn by hand."""

import contextlib
import io
import json
import math
import tomllib
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterable
from email.message import Message
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import rasterio
from rasterio.errors import RasterioIOError
from rasterio.transform import from_origin
from rasterio.warp import Resampling, transform
from shapely.geometry import Polygon
from shapely.ops import unary_union

from seascape.assets import coasts, survey
from seascape.physics.coasts import BUILT, GRASS, TREES

LAT_DEG, LON_DEG = 58.35, 11.22
FRAME = f"+proj=aeqd +lat_0={LAT_DEG} +lon_0={LON_DEG} +ellps=WGS84"


def _points(*corners_m: tuple[float, float]) -> list[dict[str, float]]:
    """Corners east and north of the middle, as Overpass gives them."""
    lon, lat = transform(FRAME, "EPSG:4326", *zip(*corners_m, strict=True))
    return [{"lat": y, "lon": x} for x, y in zip(lon, lat, strict=True)]


def _way(*corners_m: tuple[float, float], **tags: str) -> survey.Item:
    return {"type": "way", "geometry": _points(*corners_m), "tags": tags}


def _box(x_m: float, y_m: float, wide_m: float) -> list[tuple[float, float]]:
    """A closed square's corners, clockwise from its south-west."""
    far_x, far_y = x_m + wide_m, y_m + wide_m
    return [(x_m, y_m), (x_m, far_y), (far_x, far_y), (far_x, y_m), (x_m, y_m)]


DISC = [
    (-50.0 + 8.0 * math.cos(a), 8.0 * math.sin(a))
    for a in (*np.linspace(0.0, math.tau, 24, endpoint=False), 0.0)
]
STONE = {"building": "yes", "building:material": "stone"}
SHORE = _way((0.0, -4000.0), (0.0, 0.0), (0.0, 4000.0), natural="coastline")


def _drawn(*items: survey.Item) -> dict:
    return survey.drawn([SHORE, *items], LAT_DEG, LON_DEG)


def _at(land: np.ndarray, x_m: float, y_m: float) -> bool:
    cell = np.floor((np.array([x_m, y_m]) + survey.HALF_M) / survey.CELL_M)
    return bool(land[tuple(cell.astype(int))])


def test_land_lies_left_of_the_coastline() -> None:
    land = _drawn()["land"]
    assert _at(land, -10.0, 1500.0)
    assert not _at(land, 10.0, 1500.0)
    # By hand: half the square, within the cells along the shore.
    assert land.mean() == pytest.approx(0.5, abs=1e-3)


def test_a_shore_with_its_ends_far_outside_still_divides_the_square() -> None:
    far = _way((-3500.0, 0.0), (20000.0, 0.0), natural="coastline")
    land = survey.drawn([far], LAT_DEG, LON_DEG)["land"]
    assert _at(land, 0.0, 100.0)
    assert not _at(land, 0.0, -100.0)


@pytest.mark.parametrize(("wide_m", "dry"), [(100.0, True), (400.0, False)])
def test_only_water_wide_enough_for_a_boat_is_drawn(wide_m: float, dry: bool) -> None:
    water = _way(*_box(-1000.0, 500.0, wide_m), natural="water")
    assert _at(_drawn(water)["land"], -950.0, 550.0) == dry


def test_water_cut_off_by_the_square_s_edge_stays() -> None:
    corner = _way((-2700.0, 3200.0), (-3200.0, 2700.0), natural="coastline")
    land = survey.drawn([corner], LAT_DEG, LON_DEG)["land"]
    assert not _at(land, -2990.0, 2990.0)
    assert _at(land, 0.0, 0.0)


def test_a_square_without_a_shore_is_refused() -> None:
    with pytest.raises(ValueError, match="no coastline"):
        survey.drawn([_way(*_box(0.0, 0.0, 20.0), building="yes")], LAT_DEG, LON_DEG)


def _outline(plan: dict) -> np.ndarray:
    return plan["corner_m"][: plan["corners"][0]]


def test_a_building_keeps_its_place_its_courtyard_and_its_tags() -> None:
    ring = [
        {"type": "way", "role": role, "geometry": _points(*corners_m)}
        for role, corners_m in (
            ("outer", _box(-200.0, 100.0, 60.0)),
            ("inner", _box(-180.0, 120.0, 20.0)),
        )
    ]
    tags = {"building": "yes", "building:levels": "4", "roof:shape": "flat"}
    plan = _drawn({"type": "relation", "members": ring, "tags": tags})

    assert plan["corners"].tolist() == [4, 4]
    assert plan["ring_of"].tolist() == [0, 0]
    # Judgement: a millimetre, for the frame's round trip in single precision.
    np.testing.assert_allclose(_outline(plan).min(0), [-200.0, 100.0], atol=1e-3)
    np.testing.assert_allclose(_outline(plan).max(0), [-140.0, 160.0], atol=1e-3)
    x, y = _outline(plan).T
    assert x @ np.roll(y, -1) > y @ np.roll(x, -1), "anticlockwise"
    assert plan["height_m"][0] == pytest.approx(4 * survey.STOREY_M)
    assert plan["roof_shape"].tolist() == ["flat"]


@pytest.mark.parametrize(
    ("height", "says_m"),
    [("12", 12.0), ("12 m", 12.0), ("12,5", 12.5), ("40 ft", 6.2), ("tall", 6.2)],
)
def test_a_height_in_metres_wins_over_the_storeys(height: str, says_m: float) -> None:
    tags = {"building": "yes", "height": height, "building:levels": "2"}
    plan = _drawn(_way(*_box(-50.0, 0.0, 30.0), **tags))
    assert plan["height_m"][0] == pytest.approx(says_m)


@pytest.mark.parametrize(("roof", "walls_m"), [("4", 8.0), ("12", 12.0)])
def test_the_walls_end_where_the_roof_begins(roof: str, walls_m: float) -> None:
    tags = {"building": "yes", "height": "12", "roof:height": roof}
    plan = _drawn(_way(*_box(-50.0, 0.0, 30.0), **tags))
    assert plan["height_m"].tolist() == [walls_m]


def test_a_fort_that_holds_up_its_ground_has_a_low_wall() -> None:
    tags = {"historic": "fort", "barrier": "retaining_wall"}
    low = _drawn(_way(*_box(-200.0, 0.0, 96.0), **tags))["height_m"]
    mapped = _drawn(_way(*_box(-200.0, 0.0, 96.0), **tags, height="5"))["height_m"]
    assert set(low.tolist()) == {survey.RETAINED_M}
    assert set(mapped.tolist()) == {5.0}


def test_a_building_mapped_in_parts_is_built_of_them() -> None:
    """A white hall, a brown tower on a plinth in it, an unmapped wing and a spire."""
    whole = _way(
        *[(-90.0, 0.0), (-30.0, 0.0), (-30.0, 20.0), (-90.0, 20.0), (-90.0, 0.0)],
        **{"building": "office", "building:colour": "white", "height": "20"},
    )
    hall = _way(
        *[(-90.0, 0.0), (-50.0, 0.0), (-50.0, 20.0), (-90.0, 20.0), (-90.0, 0.0)],
        **{"building:part": "yes", "building:levels": "2"},
    )
    tower = _way(
        *_box(-80.0, 5.0, 10.0),
        **{"building:part": "yes", "building:colour": "brown", "height": "15"},
        min_height="2",
    )
    spire = _way(*_box(-50.0, 0.0, 6.0), **{"building:part": "yes", "min_height": "9"})
    plan = _drawn(whole, hall, tower, spire)
    assert len(set(plan["building"].tolist())) == 1
    pieces = zip(
        plan["colour"].tolist(),
        [round(float(high_m), 1) for high_m in plan["height_m"]],
        plan["kind"].tolist(),
        strict=True,
    )
    assert sorted(pieces) == [
        ("brown", 15.0, "block"),
        ("white", 2 * survey.STOREY_M, "block"),
        ("white", 20.0, "block"),
    ]
    # Judgement: a square metre for the frame's round trip in single precision.
    assert sorted(p.area for p in _standing(plan)) == pytest.approx(
        [100.0, 400.0, 800.0], abs=1.0
    )


@pytest.mark.parametrize(
    ("corners_m", "tags", "built"),
    [
        pytest.param(
            _box(-45.0, 5.0, 10.0), {"height": "5"}, [(5, 100), (20, 300)], id="lower"
        ),
        pytest.param(
            _box(-50.0, 0.0, 19.7), {"height": "9"}, [(9, 388)], id="nearly all"
        ),
        pytest.param(
            _box(-50.0, 0.0, 20.0), {"roof:height": "4"}, [(16, 400)], id="a roof's"
        ),
        pytest.param(_box(-50.0, 0.0, 2.0), {"height": "5"}, [(20, 400)], id="tiny"),
        pytest.param(
            [(-50, 0), (-50, 20), (-49.2, 20), (-49.2, 0), (-50, 0)],
            {"height": "30"},
            [(20, 400)],
            id="thin",
        ),
        pytest.param(
            [
                *[(-50, 0), (-50, 20), (-49.2, 20), (-49.2, 10)],
                *[(-40, 10), (-40, 0), (-50, 0)],
            ],
            {"height": "30"},
            [(20, 300), (30, 100)],
            id="with a thin arm",
        ),
        pytest.param(
            _box(-34.0, 0.0, 20.0), {"height": "5"}, [(20, 400)], id="a neighbour's"
        ),
        pytest.param(
            _box(-45.0, 5.0, 10.0),
            {"height": "30", "building:min_level": "5"},
            [(20, 400), (30, 100)],
            id="on the roof",
        ),
        pytest.param(
            _box(-45.0, 5.0, 10.0),
            {"height": "28", "building:min_level": "8"},
            [(20, 400)],
            id="a deck in the air",
        ),
        pytest.param(
            _box(-45.0, 5.0, 10.0),
            {"height": "60", "min_height": "25"},
            [(20, 400), (60, 100)],
            id="on pillars",
        ),
        pytest.param(
            _box(-45.0, 5.0, 10.0),
            {"height": "9", "min_height": "9"},
            [(20, 400)],
            id="no taller than its start",
        ),
        pytest.param(
            _box(-45.0, 5.0, 10.0),
            {"min_height": "9"},
            [(20, 400)],
            id="raised, its top unmapped",
        ),
        pytest.param(
            _box(-45.0, 5.0, 10.0),
            {"height": "30", "building:part": "roof"},
            [(20, 400)],
            id="a roof",
        ),
    ],
)
def test_a_part_changes_only_its_own_ground(
    corners_m: list, tags: dict[str, str], built: list[tuple[int, int]]
) -> None:
    """Of a building 20 m wide and high: each piece's height and ground."""
    whole = _way(*_box(-50.0, 0.0, 20.0), building="yes", height="20")
    plan = _drawn(whole, _way(*corners_m, **{"building:part": "yes"} | tags))
    ground_m2 = np.zeros(len(plan["kind"]))
    for ring, of in zip(_standing(plan), plan["ring_of"], strict=True):
        ground_m2[of] += ring.area if ring.exterior.is_ccw else -ring.area
    pieces = zip(plan["height_m"].tolist(), ground_m2.round().tolist(), strict=True)
    assert sorted(pieces) == built


@pytest.mark.parametrize(
    ("podium_m", "top_m"), [("12", 14.0), ("9", 14.0), ("6", 14.0), ("5", 5.0)]
)
def test_a_low_block_stands_only_on_a_part_near_under_it(
    podium_m: str, top_m: float
) -> None:
    part = {"building:part": "yes"}
    whole = _way(*_box(-50.0, 0.0, 20.0), building="yes", height="40")
    podium = _way(*_box(-45.0, 5.0, 10.0), height=podium_m, **part)
    block = _way(*_box(-45.0, 5.0, 10.0), height="14", min_height="10", **part)
    assert sorted(_drawn(whole, block, podium)["height_m"].tolist()) == [top_m, 40.0]


@pytest.mark.parametrize("tops_m", [("34", "45"), ("45", "34")])
def test_parts_that_start_level_hold_none_of_each_other(
    tops_m: tuple[str, str],
) -> None:
    whole = _way(*_box(-50.0, 0.0, 20.0), building="yes", height="20")
    raised = {"building:part": "yes", "min_height": "30"}
    parts = [
        _way(*_box(west_m, 0.0, 16.0), height=top_m, **raised)
        for west_m, top_m in zip((-50.0, -46.0), tops_m, strict=True)
    ]
    assert 34.0 not in _drawn(whole, *parts)["height_m"]


def test_a_building_s_own_start_raises_none_of_its_parts() -> None:
    whole = _way(*_box(-50.0, 0.0, 20.0), building="yes", height="20", min_height="6")
    parts = [
        _way(*_box(x, 0.0, 8.0), height=high, **{"building:part": "yes"})
        for x, high in ((-50.0, "5"), (-40.0, "11"))
    ]
    assert sorted(_drawn(whole, *parts)["height_m"].tolist()) == [5.0, 11.0, 20.0]


@pytest.mark.parametrize("use", [{"building": "church"}, STONE | {"barrier": "wall"}])
def test_a_church_or_fort_drawn_in_parts_stays_whole(use: dict[str, str]) -> None:
    """Each church gets a tower and each keep a parapet, and so would each part."""
    church = _way(*_box(-50.0, 0.0, 30.0), **use)
    nave = _way(*_box(-50.0, 0.0, 15.0), **{"building:part": "yes"})
    assert _standing(_drawn(church, nave))[0].area == pytest.approx(900.0, abs=1.0)


@pytest.mark.parametrize("swap", [False, True])
def test_a_building_mapped_twice_is_built_once(swap: bool) -> None:
    plain = _way(
        *_box(-50.0, 0.0, 20.0), **{"building": "yes", "building:colour": "red"}
    )
    measured = _way(*_box(-49.5, 0.0, 20.0), building="yes", height="18")
    pair = (measured, plain) if swap else (plain, measured)
    plan = _drawn(*pair)
    assert plan["height_m"].tolist() == [18.0]
    assert plan["colour"].tolist() == ["red"]
    assert _standing(plan)[0].bounds[0] == pytest.approx(-49.5, abs=0.2)


@pytest.mark.parametrize("swap", [False, True])
def test_duplicate_outlines_keep_specific_kind_and_order_independent_tie(
    swap: bool,
) -> None:
    church = _way(*_box(-50.0, 0.0, 20.0), building="church")
    generic = _way(*_box(-50.0, 0.0, 20.0), building="yes", height="18")
    pair = (generic, church) if swap else (church, generic)
    assert _drawn(*pair)["kind"].tolist() == ["church"]

    red = _way(
        *_box(-50.0, 0.0, 20.0),
        **{"building": "yes", "height": "18", "building:colour": "red"},
    )
    blue = _way(
        *_box(-50.0, 0.0, 20.0),
        **{"building": "yes", "height": "18", "building:colour": "blue"},
    )
    tied = (blue, red) if swap else (red, blue)
    assert _drawn(*tied)["colour"].tolist() == ["red"]


def test_overlapping_buildings_that_differ_beyond_a_wall_stay_separate() -> None:
    west = _way(*_box(-50.0, 0.0, 20.0), building="yes", height="10")
    east = _way(*_box(-45.0, 0.0, 20.0), building="yes", height="12")
    assert _drawn(west, east)["height_m"].tolist() == [10.0, 12.0]


def test_a_part_goes_to_one_building_only() -> None:
    outer = _way(*_box(-60.0, 0.0, 40.0), building="yes", height="10")
    inner = _way(*_box(-50.0, 10.0, 16.0), building="yes", height="12")
    part = _way(*_box(-48.0, 12.0, 10.0), **{"building:part": "yes", "height": "30"})
    plan = _drawn(outer, inner, part)
    by_building: dict[int, set[float]] = {}
    for number, high_m in zip(
        plan["building"].tolist(), plan["height_m"].tolist(), strict=True
    ):
        by_building.setdefault(number, set()).add(high_m)
    assert sorted(plan["height_m"].tolist()) == [10.0, 12.0, 30.0]
    assert set(map(frozenset, by_building.values())) == {
        frozenset({10.0}),
        frozenset({12.0, 30.0}),
    }


def test_a_pier_s_height_is_not_its_deck_s() -> None:
    pier = _way((-5.0, 0.0), (60.0, 0.0), man_made="pier", height="9")
    np.testing.assert_array_equal(_drawn(pier)["height_m"], [np.nan])


@pytest.mark.parametrize(
    ("item", "kind"),
    [
        (_way(*_box(-50.0, 0.0, 30.0), building="house"), "house"),
        (_way(*_box(-50.0, 0.0, 5.0), building="cabin"), "house"),
        (_way(*_box(-50.0, 0.0, 8.0), building="yes"), "house"),
        (_way(*_box(-50.0, 0.0, 30.0), building="warehouse"), "shed"),
        (_way(*_box(-50.0, 0.0, 30.0), building="yes"), "block"),
        (_way(*_box(-50.0, 0.0, 5.0), building="yes"), "shed"),
        (_way(*_box(-50.0, 0.0, 30.0), building="chapel"), "church"),
        (_way(*_box(-50.0, 0.0, 30.0), man_made="storage_tank"), "tower"),
        (
            {"type": "node", **_points((-50.0, 0.0))[0]}
            | {"tags": {"man_made": "lighthouse"}},
            "tower",
        ),
        (_way((-5.0, 0.0), (60.0, 0.0), man_made="pier"), "pier"),
        (_way(*_box(-50.0, 0.0, 9.0), building="yes", historic="city_gate"), "fort"),
        (_way(*_box(-50.0, 0.0, 30.0), building="yes", barrier="wall"), "fort"),
        (
            _way(
                *_box(-50.0, 0.0, 30.0),
                building="yes",
                historic="castle",
                castle_type="defensive",
            ),
            "fort",
        ),
        (
            _way(
                *_box(-50.0, 0.0, 30.0),
                building="yes",
                historic="castle",
                castle_type="palace",
            ),
            "block",
        ),
        (_way(*DISC, **STONE), "fort"),
        (_way(*DISC, **STONE, historic="castle", castle_type="palace"), "block"),
        (_way(*_box(-50.0, 0.0, 15.0), **STONE), "block"),
        (_way(*DISC, building="yes"), "block"),
        (_way(*DISC, **STONE | {"building": "chapel"}), "church"),
    ],
)
def test_each_structure_has_its_kind(item: survey.Item, kind: str) -> None:
    assert _drawn(item)["kind"].tolist() == [kind]


def _standing(plan: dict) -> list[Polygon]:
    rings = np.split(plan["corner_m"], np.cumsum(plan["corners"])[:-1])
    return [Polygon(ring) for ring in rings]


@pytest.mark.parametrize("wide_m", [48.0, 96.0, 100.0])
def test_a_fort_drawn_as_its_grounds_is_the_wall_round_them(wide_m: float) -> None:
    plan = _drawn(_way(*_box(-200.0, 0.0, wide_m), historic="fort"))
    lengths = _standing(plan)
    whole = unary_union([length.buffer(0.001) for length in lengths])
    assert set(plan["kind"].tolist()) == {"fort"}
    assert isinstance(whole, Polygon), "the lengths meet"
    # By hand: a wall 3.5 m wide about the mapped line; a corner missing is 3 m^2.
    assert Polygon(whole.exterior).area == pytest.approx((wide_m + 3.5) ** 2, abs=1.0)
    assert [Polygon(i).area for i in whole.interiors] == pytest.approx(
        [(wide_m - 3.5) ** 2], abs=5.0
    )
    # Judgement: a square metre for the frame's round trip in single precision.
    assert sum(p.area for p in lengths) == pytest.approx(whole.area, abs=1.0)


def test_a_town_wall_follows_its_line_in_lengths_that_can_step() -> None:
    lengths = _standing(
        _drawn(_way((-200.0, 0.0), (-80.0, 0.0), barrier="city_wall")),
    )
    # Judgement: longer than this, a level top stands out on a slope.
    assert max(np.ptp(np.array(p.exterior.coords)[:, 0]) for p in lengths) < 30.0
    assert unary_union(lengths).bounds == pytest.approx(
        (-200.0, -1.75, -80.0, 1.75), abs=0.01
    )


@pytest.mark.parametrize(
    "item",
    [
        _way(*_box(-50.0, 0.0, 30.0), building="roof"),
        _way(*_box(-3010.0, 0.0, 30.0), building="yes"),
        _way((-50.0, 0.0), (-20.0, 0.0), (-20.0, 30.0), (-50.0, 30.0), building="yes"),
        _way(*_box(-50.0, 0.0, 30.0), building="no"),
        _way((-50.0, 0.0), man_made="pier"),
        {"type": "node", **_points((-50.0, 0.0))[0], "tags": {"man_made": "pier"}},
    ],
    ids=["a roof", "across the edge", "an open line", "no", "a point", "a node"],
)
def test_what_is_no_whole_building_is_left_out(item: survey.Item) -> None:
    assert not len(_drawn(item)["kind"])


def _answers(monkeypatch: pytest.MonkeyPatch, *answers: dict | int) -> None:
    left = iter(answers)

    def urlopen(request: urllib.request.Request, timeout: float) -> io.BytesIO:
        assert timeout
        assert isinstance(request.data, bytes)
        query = urllib.parse.parse_qs(request.data.decode())["data"][0]
        around = query.partition("bbox:")[2].partition("]")[0]
        south, west, north, east = map(float, around.split(","))
        assert south < LAT_DEG < north
        assert west < LON_DEG < east
        answer = next(left)
        if isinstance(answer, int):
            raise urllib.error.HTTPError(request.full_url, answer, "", Message(), None)
        return io.BytesIO(json.dumps(answer).encode())

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(survey.time, "sleep", lambda _: None)


def test_a_busy_server_is_asked_again(monkeypatch: pytest.MonkeyPatch) -> None:
    _answers(monkeypatch, 504, 429, {"elements": [SHORE]})
    assert survey.ask(LAT_DEG, LON_DEG) == [SHORE]


@pytest.mark.parametrize("answers", [[400], [504] * 9], ids=["refused", "busy"])
def test_a_map_it_cannot_have_is_an_error(
    monkeypatch: pytest.MonkeyPatch, answers: list[int]
) -> None:
    _answers(monkeypatch, *answers)
    with pytest.raises(urllib.error.HTTPError):
        survey.ask(LAT_DEG, LON_DEG)


def test_a_map_cut_short_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    _answers(monkeypatch, {"elements": [SHORE], "remark": "runtime error: timed out"})
    with pytest.raises(OSError, match="timed out"):
        survey.ask(LAT_DEG, LON_DEG)


@pytest.mark.parametrize(
    ("tile_deg", "names"),
    [(1, ["S34W001", "S34E000"]), (3, ["S36W003", "S36E000"])],
)
def test_tiles_are_named_for_their_south_west_corner(
    tile_deg: int, names: list[str]
) -> None:
    bounds_deg = (-0.1, -33.9, 0.1, -33.7)
    assert list(survey.tiles("{lat}{lon}", tile_deg, bounds_deg)) == names


def test_tiles_go_on_across_the_180th_meridian() -> None:
    bounds_deg = (179.9, -16.9, -179.9, -16.7)
    names = list(survey.tiles("{lat}{lon}", 1, bounds_deg))
    assert names == ["S17E179", "S17W180"]


@pytest.mark.parametrize(("code", "sea"), [(404, True), (500, False)])
def test_only_a_tile_that_is_not_there_is_sea(
    monkeypatch: pytest.MonkeyPatch, code: int, sea: bool
) -> None:
    def refuse(_url: str) -> None:
        raise RasterioIOError(f"HTTP response code: {code}")

    monkeypatch.setattr(rasterio, "open", refuse)
    square = (FRAME, 200.0, 100.0, Resampling.nearest, np.uint8(0))
    with contextlib.nullcontext() if sea else pytest.raises(RasterioIOError):
        assert not survey.sampled(["tile"], *square).any()


def test_tiles_join_with_x_east_and_y_north(tmp_path: Path) -> None:
    """Two tiles of 100 m, west and east of the middle, brighter to the north."""
    for name, west_m, base in (("a", -100.0, 0), ("b", 0.0, 10)):
        with rasterio.open(
            tmp_path / name,
            "w",
            driver="GTiff",
            width=1,
            height=2,
            count=1,
            dtype="uint8",
            crs=FRAME,
            transform=from_origin(west_m, 100.0, 100.0, 100.0),
        ) as tile:
            tile.write(np.array([[base + 2], [base + 1]], np.uint8), 1)
    urls = [str(tmp_path / name) for name in "ab"]
    square = survey.sampled(urls, FRAME, 200.0, 100.0, Resampling.nearest, np.uint8(0))
    np.testing.assert_array_equal(
        square, [[0, 0, 0, 0], [0, 1, 2, 0], [0, 11, 12, 0], [0, 0, 0, 0]]
    )


def test_a_town_s_roofs_come_off_the_ground() -> None:
    """A 60 m roof 15 m over a street at 5 m, beside the open sea."""
    surface_m = np.full((60, 60), 5.0, np.float32)
    surface_m[27:33, 27:33] += 15.0
    surface_m[:5] = np.nan
    cover = np.full((60, 60), GRASS, np.uint8)
    cover[15:45, 15:45] = BUILT
    ground_m = survey.bared(surface_m, cover)

    np.testing.assert_allclose(ground_m[20:40, 20:40], 5.0, atol=1e-3)
    assert np.isnan(ground_m[:5]).all()


def test_a_hill_outside_a_town_keeps_its_height() -> None:
    """60 m across, as wide as the roof above."""
    surface_m = np.zeros((60, 60), np.float32)
    surface_m[27:33, 27:33] = 15.0
    ground_m = survey.bared(surface_m, np.full((60, 60), GRASS, np.uint8))
    assert ground_m[30, 30] == pytest.approx(15.0, abs=0.5)


def _satellites(monkeypatch: pytest.MonkeyPatch, cover: int) -> None:
    """Flat ground at 5 m under one cover, whichever tiles are asked for."""

    def sampled(
        urls: Iterable[str], _frame: str, half_m: float, cell_m: float, *how: Any
    ) -> np.ndarray:
        assert list(urls)
        cells = round(2 * half_m / cell_m)
        dtype = how[-1].dtype
        return np.full((cells, cells), 5 if dtype == np.float32 else cover, dtype)

    monkeypatch.setattr(survey, "sampled", sampled)


def test_trees_come_off_the_near_ground(monkeypatch: pytest.MonkeyPatch) -> None:
    _satellites(monkeypatch, TREES)
    found = survey.terrain(LAT_DEG, LON_DEG)
    assert found["near_ground_m"].max() < 5.0
    assert (found["far_ground_m"] == 5.0).all()
    assert found["near_half_m"] < found["far_half_m"]


def test_ground_no_satellite_saw_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    _satellites(monkeypatch, 0)
    with pytest.raises(ValueError, match="no satellite"):
        survey.terrain(-85.0, 0.0)


@pytest.mark.parametrize(
    ("items", "kinds"),
    [
        ([], []),
        (
            [_way(*_box(x, 0.0, 30.0), building="yes") for x in (-50.0, -90.0)],
            ["block"] * 2,
        ),
        (
            [
                _way(*_box(-50.0, 0.0, 30.0), building="church"),
                _way(*_box(-50.0, 0.0, 5.0), man_made="tower"),
            ],
            ["church"],
        ),
    ],
    ids=["wild", "built", "church with its tower"],
)
def test_a_surveyed_coast_loads(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    items: list[survey.Item],
    kinds: list[str],
) -> None:
    relief = {
        f"{name}_{part}": value
        for name in ("near", "far")
        for part, value in (
            ("half_m", 3000.0),
            ("ground_m", np.zeros((4, 4), np.float32)),
            ("cover", np.full((4, 4), GRASS, np.uint8)),
        )
    }
    monkeypatch.setattr(survey, "ask", lambda *_: [SHORE, *items])
    monkeypatch.setattr(survey, "terrain", lambda *_: relief)
    entry = tomllib.loads(
        survey.survey(
            tmp_path / "smogen", LAT_DEG, LON_DEG, "nordic", "broadleaf", "shingle"
        )
    )
    library = {name: coasts.Coast(**body) for name, body in entry.items()}
    monkeypatch.setattr(coasts, "library", lambda: library)
    monkeypatch.setattr("seascape.assets.CACHE", tmp_path / "cache")

    coast = library["smogen"]
    assert (coast.woods, coast.shore) == ("broadleaf", "shingle")
    chart = coasts.load("smogen")
    assert _at(chart.land, -10.0, 0.0)
    assert [s.kind for s in chart.structures] == kinds
    assert len({s.building for s in chart.structures}) == len(kinds)
    assert None not in {s.building for s in chart.structures}
