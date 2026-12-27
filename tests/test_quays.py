"""A town's quay walls, and what stands along them."""

import math

import cv2
import numpy as np
import pytest

from seascape.config import substream
from seascape.physics import coasts, quays
from seascape.physics.buildings import Faces, Part
from seascape.physics.coasts import Structure
from tests.test_coasts import HALF_M, _chart, _square

HIGH_WATER_M = 1.9
PIER = Structure(_square(400.0, -200.0, 60.0, 40.0), "pier", None)
MOLE = Structure(_square(400.0, -40.0, 20.0, 120.0), "pier", None)


def _laid(
    chart: coasts.Chart,
) -> tuple[list[quays.Run], np.ndarray, coasts.Ground]:
    land = coasts.ground(chart, substream(0, "ground"))
    walls = quays.runs(chart, land)
    return walls, *quays.laid(land, walls)


def _dressed(chart: coasts.Chart, seed: int = 0, seen: bool = True) -> Faces:
    walls, _, _ = _laid(chart)
    rng = substream(seed, "quays")
    return quays.dressed(chart, walls, HIGH_WATER_M, [seen] * len(walls), rng)


def _dry_m(chart: coasts.Chart, p_chart: np.ndarray) -> np.ndarray:
    """How far inland, or in from a quay's edge, each of `p_chart` (N, 2) lies."""
    inland = coasts.inland_m(coasts.quayed(chart), chart.cell_m)
    return coasts.sampled(inland, chart.half_m, p_chart[:, None])[:, 0]


def _corners(faces: Faces) -> list[np.ndarray]:
    at = np.array(faces.corners, dtype=float)
    return np.split(at, np.cumsum(faces.sizes)[:-1])


def test_only_a_town_s_shore_is_walled() -> None:
    """The chart's east is town, its west wood, with the shore along y = 0."""
    (shore,) = _laid(_chart())[0]
    x_m, y_m = shore.edge_m.T
    assert np.abs(y_m).max() < 4.0
    # By hand: a town counts from some of its blocks on, and the chart's edge is cut.
    assert -40.0 < x_m.min() < 40.0
    assert x_m.max() > HALF_M - 40.0


def test_land_lies_left_of_every_quay() -> None:
    """A shore, an island, and a dock dug in the town."""
    chart = _chart()
    x_m, y_m = np.meshgrid(*[np.arange(-998.0, HALF_M, 4.0)] * 2, indexing="ij")
    chart.land[(np.abs(x_m - 500.0) < 60.0) & (np.abs(y_m - 200.0) < 60.0)] = False
    walls, _, _ = _laid(chart)
    assert len(walls) == 2
    for run in walls:
        ahead = np.diff(run.edge_m, axis=0)
        left = np.c_[-ahead[:, 1], ahead[:, 0]] / np.hypot(*ahead.T)[:, None]
        beside = (run.edge_m[1:] + run.edge_m[:-1]) / 2 + 6.0 * left
        cells = np.floor((beside + HALF_M) / 4.0).astype(int)
        assert chart.land[tuple(cells.T)].mean() > 0.95


def test_no_hole_shows_beside_a_quay_s_paving() -> None:
    """All along the shore, past where the town and its wall end, and round a mole."""
    chart = _chart([MOLE], up_m=2.0)
    walls, dug_m, land = _laid(chart)
    start_m = np.array([-80.0, -100.0])
    paved = np.zeros((980, 180), np.uint8)
    for piece in np.concatenate([run.paving_m for run in walls]) - start_m:
        cv2.fillPoly(paved, [np.round(piece[:, ::-1]).astype(np.int32)], 1)
    at = np.argwhere(paved >= 0)[::7]
    paved = paved[tuple(at.T)] > 0
    at = at + start_m
    dug = land._replace(up_m=dug_m).at(at)
    dry_m = _dry_m(chart, at)
    assert dug[(dry_m > 4.0) & ~paved].min() > 0.0
    assert dug[paved].max() < quays.FLOOR_M
    walled = (at[:, 0] > 60.0) & (dry_m < -4.0)
    assert dug[walled].max() < 0.0


@pytest.mark.parametrize("up_m", [2.0, 60.0])
def test_a_building_by_the_wall_stands_on_the_quay(up_m: float) -> None:
    """Also where the ground behind it is steep."""
    house = Structure(_square(500.0, 5.0, 12.0, 4.0), "house", 6.0)
    _, _, land = _laid(_chart([house], up_m))
    spot = coasts.Spot((0.0, 0.0), np.eye(2))
    stood = coasts.founded(house, land, spot, 1e9, substream(0, "town"))
    assert stood.ground_m == pytest.approx(coasts.QUAY_M, abs=0.05)
    assert stood.foot_m < -quays.UNDER_M


def _covered(chart: coasts.Chart, x_m: float, half_m: float, cover: int) -> None:
    """Covers a strip of the chart's town, about `x_m`, up to 60 m inland."""
    at_m = chart.near.middles_m
    strip = np.ix_(np.abs(at_m - x_m) < half_m, (at_m > 0.0) & (at_m < 60.0))
    chart.near.cover[strip] = cover


def test_a_wall_runs_on_past_a_small_gap_in_its_town() -> None:
    chart = _chart()
    _covered(chart, 500.0, 20.0, coasts.GRASS)
    land = coasts.ground(chart, substream(0, "ground"))
    assert not land.town[np.ix_(np.abs(land.x_m - 500.0) < 5.0, land.x_m == 0.0)].any()
    assert len(quays.runs(chart, land)) == 1


def test_no_tree_grows_on_a_quay() -> None:
    chart = _chart()
    _covered(chart, 500.0, 15.0, coasts.TREES)
    _, _, land = _laid(chart)
    wooded = land.wooded[np.abs(land.x_m - 500.0) < 10.0]
    assert wooded.any()
    assert not wooded[:, land.x_m < quays.PAVED_M - 2 * coasts.CELL_M].any()


def test_nothing_on_the_quay_stands_in_a_building() -> None:
    houses = [
        Structure(_square(float(x_m), 12.0, 20.0, 12.0), "house", 6.0)
        for x_m in range(60, 960, 40)
    ]
    for seed in range(5):
        for face in _corners(_dressed(_chart(houses), seed)):
            if face[:, 2].max() < coasts.QUAY_M + 1.2:
                continue
            for house in houses:
                ring = house.outline_m.astype(np.float32)
                at = face[:, :2].mean(axis=0).tolist()
                assert cv2.pointPolygonTest(ring, at, False) <= 0


def test_what_lines_a_quay_follows_its_bend() -> None:
    """A round dock: a railing cut across a bend would hang over its water."""
    chart = _chart()
    x_m, y_m = np.meshgrid(*[np.arange(-998.0, HALF_M, 4.0)] * 2, indexing="ij")
    chart.land[np.hypot(x_m - 500.0, y_m - 200.0) < 80.0] = False
    dock = min(_laid(chart)[0], key=lambda run: run.long_m)
    ring = dock.edge_m.astype(np.float32)
    for seed in range(5):
        at = np.array(_dressed(chart, seed).corners)
        standing = at[(at[:, 2] > coasts.QUAY_M + 0.3) & (at[:, 1] > 100.0)]
        off_m = [cv2.pointPolygonTest(ring, p, True) for p in standing[:, :2].tolist()]
        assert max(off_m) < 0.01


def test_a_wide_pier_is_a_quay_all_round_and_a_small_one_is_not() -> None:
    small = Structure(_square(600.0, -200.0, 30.0, 40.0), "pier", None)
    walls = _laid(_chart([PIER, small]))[0]
    (pier,) = (run for run in walls if run.edge_m[:, 1].max() < -100.0)
    assert pier.closed
    # By hand: its outline, to the chart's cells.
    assert pier.long_m == pytest.approx(200.0, abs=20.0)
    assert np.abs(pier.edge_m[:, 0] - 400.0).max() < 35.0


def test_a_mole_and_its_shore_share_one_wall() -> None:
    (shore,) = _laid(_chart([MOLE]))[0]
    dry_m = _dry_m(_chart([MOLE]), shore.edge_m)
    assert np.abs(dry_m).max() < 6.0
    assert shore.edge_m[:, 1].min() < -90.0


def test_a_pier_on_mapped_land_walls_its_shore() -> None:
    """In the woods, where no town does."""
    pier = Structure(_square(-500.0, 25.0, 60.0, 45.0), "pier", None)
    walls = _laid(_chart([pier]))[0]
    assert any(np.abs(run.edge_m[:, 0] + 500.0).min() < 5.0 for run in walls)


def _bodies(faces: Faces) -> list[np.ndarray]:
    """The plans of cars and of what is stacked, (4, 2) each."""
    caps = [
        face[:, :2].astype(np.float32)
        for face, part in zip(_corners(faces), faces.parts, strict=True)
        if part is Part.DECK and quays.FLOOR_M + 0.6 < face[0, 2] < 5.0
    ]
    # By hand: a car's roof is smaller, its body and a container larger.
    return [cap for cap in caps if cv2.contourArea(cap) > 5.0]


def test_every_face_of_a_car_is_flat_and_looks_outward() -> None:
    row = quays._row(np.array([[0.0, 0.0], [10.0, 0.0]]))
    for seed in range(20):
        faces = Faces(worn=0.7)
        quays._car(faces, row, 5.0, np.random.default_rng(seed))
        corners = _corners(faces)
        middle = np.concatenate(corners).mean(axis=0)
        for face in corners:
            normal = np.cross(face[1] - face[0], face[2] - face[0])
            normal /= np.linalg.norm(normal)
            assert normal @ (face.mean(axis=0) - middle) > 0.0
            # Judgement: 1 cm, far under what a camera on the water resolves.
            assert np.abs((face - face[0]) @ normal).max() < 0.01


def test_a_quay_has_four_kinds_of_cars_and_only_the_van_is_blind() -> None:
    row = quays._row(np.array([[0.0, 0.0], [10.0, 0.0]]))
    kinds = set()
    for seed in range(60):
        faces = Faces()
        quays._car(faces, row, 5.0, np.random.default_rng(seed))
        tall_m = np.concatenate(_corners(faces))[:, 2].max()
        kinds.add((round(float(tall_m), 2), faces.colours.count(quays.GLASS)))
    assert sorted(panes for _, panes in kinds) == [1, 4, 4, 4]
    assert max(kinds)[1] == 1


def test_each_car_is_worn_on_its_own_and_its_quay_stays_as_shabby() -> None:
    row = quays._row(np.array([[0.0, 0.0], [10.0, 0.0]]))
    worn = set()
    for seed in range(5):
        faces = Faces(worn=0.7)
        quays._car(faces, row, 5.0, np.random.default_rng(seed))
        assert faces.worn == 0.7
        (car,) = set(faces.wear)
        assert 0.0 < car < 0.7
        worn.add(car)
    assert len(worn) == 5


def test_nothing_stands_through_a_neighbour() -> None:
    """On a pier, where four rows meet."""
    pier = Structure(_square(400.0, -200.0, 60.0, 60.0), "pier", None)
    for seed in range(12):
        bodies = _bodies(_dressed(_chart([pier]), seed))
        for i, body in enumerate(bodies):
            for other in bodies[:i]:
                stacked = np.abs(body - other).max() < 0.1
                assert stacked or cv2.intersectConvexConvex(body, other)[0] == 0.0


def test_what_stands_on_a_quay_keeps_clear_of_a_crane() -> None:
    """All over a quay, so nothing but lines and what hangs on the wall is left."""
    chart = _chart([Structure(_square(400.0, -200.0, 60.0, 60.0), "pier", None)])
    walls, _, _ = _laid(chart)
    kept = _square(400.0, -200.0, 50.0, 50.0)
    for seed in range(5):
        seen, rng = [True] * len(walls), substream(seed, "quays")
        faces = quays.dressed(chart, walls, HIGH_WATER_M, seen, rng, [kept])
        for body in _bodies(faces):
            shared_m2, _ = cv2.intersectConvexConvex(body, kept.astype(np.float32))
            assert shared_m2 == 0.0


def test_containers_end_to_end_from_two_sides_do_not_overlap() -> None:
    """Drawn from corners at far ends, as from facing sides of a pier."""
    lot = quays._Lot(np.zeros((16, 16), np.uint8), 32.0, [])
    long, deep = np.array([6.1, 0.0]), np.array([0.0, 2.44])
    corner = np.array([0.0, 8.8])
    first = np.array([corner, corner + long, corner + long + deep, corner + deep])
    assert lot.claim(first)
    assert not lot.claim(np.roll(first + np.array([6.0, 0.0]), 2, axis=0))


def test_nothing_stands_through_a_shed_thinner_than_itself() -> None:
    pier = Structure(_square(400.0, -200.0, 60.0, 60.0), "pier", None)
    shed = Structure(_square(400.0, -177.0, 58.0, 0.5), "shed", 3.0)
    wall = shed.outline_m.astype(np.float32)
    for seed in range(12):
        for body in _bodies(_dressed(_chart([pier, shed]), seed)):
            assert cv2.intersectConvexConvex(body, wall)[0] == 0.0


def test_nothing_stands_over_the_water() -> None:
    chart = _chart([Structure(_square(400.0, -130.0, 6.0, 270.0), "pier", None)])
    for seed in range(5):
        at = np.array(_dressed(chart, seed).corners)
        standing = at[at[:, 2] > quays.FLOOR_M + 1.2, :2]
        assert _dry_m(chart, standing).min() > 0.0


def test_a_wall_faces_the_sea_with_no_gaps() -> None:
    """However it is built, seen from the south it covers its foot to its coping."""
    (shore,) = _laid(_chart())[0]
    tall_m = coasts.QUAY_M - quays.COPING_M + quays.UNDER_M
    for seed in range(5):
        faces = _dressed(_chart(), seed)
        south_m2 = -sum(
            np.cross(face[1] - face[0], face[2] - face[0])[1]
            for face, part in zip(_corners(faces), faces.parts, strict=True)
            if part is Part.QUAY
        )
        assert south_m2 >= np.ptp(shore.edge_m[:, 0]) * tall_m * 0.999


def test_a_wall_s_marks_are_measured_from_high_water() -> None:
    faces = _dressed(_chart())
    parts = np.repeat(faces.parts, faces.sizes) == Part.QUAY
    up_m = np.array(faces.corners)[parts, 2]
    over_m = np.array(faces.bays)[parts, 1]
    assert over_m == pytest.approx(up_m - HIGH_WATER_M)


def test_a_quay_out_of_view_is_a_plain_wall() -> None:
    plain, whole = (_dressed(_chart(), seen=seen) for seen in (False, True))
    assert set(plain.parts) == {Part.QUAY}
    assert len(plain.sizes) < len(whole.sizes) / 5
    tops = [np.array(f.corners)[:, 2].max() for f in (plain, whole)]
    assert tops[0] == pytest.approx(coasts.QUAY_M, abs=0.1)
    assert tops[1] > coasts.QUAY_M + 4.0


def test_nothing_standing_reaches_past_what_a_view_is_checked_for() -> None:
    chart = _chart()
    (shore,) = _laid(chart)[0]
    low_m, high_m = shore.edge_m.min(axis=0), shore.edge_m.max(axis=0)
    for seed in range(12):
        at = np.array(_dressed(chart, seed).corners)
        standing = at[at[:, 2] > quays.FLOOR_M + 0.5]
        off_m = np.maximum(low_m - standing[:, :2], standing[:, :2] - high_m)
        assert 5.0 < off_m.max() < quays.REACH_M
        assert standing[:, 2].max() < quays.REACH_M


def test_every_quay_face_is_flat_and_has_a_size() -> None:
    for face in _corners(_dressed(_chart([PIER]))):
        a, b, c, *_ = face
        normal = np.cross(b - a, c - a)
        assert math.hypot(*normal) > 1e-6
        assert np.abs((face - a) @ normal).max() < 0.05 * math.hypot(*normal)
