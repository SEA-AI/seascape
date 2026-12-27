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


def test_no_ground_shows_before_a_wall_or_through_its_paving() -> None:
    walls, dug_m, land = _laid(_chart(up_m=2.0))
    (shore,) = walls
    x_m = np.linspace(shore.edge_m[:, 0].min() + 20.0, 900.0, 200)
    y_m = np.linspace(-30.0, 60.0, 181)
    dug = land._replace(up_m=dug_m)
    up_m = np.array([dug.at(np.c_[np.full(181, x), y_m]) for x in x_m])
    wall_m = shore.edge_m[:, 1].min()
    assert up_m[:, y_m < wall_m].max() < 0.0
    paved = y_m < shore.back_m[:, 1].min()
    assert up_m[:, ~paved].min() > coasts.QUAY_M - 0.1


def test_a_building_by_the_wall_stands_on_the_quay() -> None:
    house = Structure(_square(500.0, 8.0), "house", 6.0)
    _, _, land = _laid(_chart([house], up_m=2.0))
    spot = coasts.Spot((0.0, 0.0), np.eye(2))
    stood = coasts.founded(house, land, spot, 1e9, substream(0, "town"))
    assert stood.ground_m == pytest.approx(coasts.QUAY_M, abs=0.05)
    assert stood.foot_m < 0.0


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


def test_a_wide_pier_is_a_quay_all_round() -> None:
    walls = _laid(_chart([PIER]))[0]
    pier = next(run for run in walls if run.edge_m[:, 1].max() < -100.0)
    assert pier.long_m == pytest.approx(200.0)
    assert quays.is_quay(PIER)


def test_a_wall_s_marks_are_measured_from_high_water() -> None:
    faces = _dressed(_chart())
    parts = np.repeat(faces.parts, faces.sizes) == Part.QUAY
    up_m = np.array(faces.corners)[parts, 2]
    over_m = np.array(faces.bays)[parts, 1]
    assert over_m == pytest.approx(up_m - HIGH_WATER_M)


def test_a_quay_out_of_view_is_a_plain_wall() -> None:
    plain, whole = (_dressed(_chart(), seen=seen) for seen in (False, True))
    assert set(plain.parts) == {Part.QUAY, Part.DECK}
    assert len(plain.sizes) < len(whole.sizes) / 5
    tops = [np.array(f.corners)[:, 2].max() for f in (plain, whole)]
    assert tops[0] == pytest.approx(coasts.QUAY_M, abs=0.1)
    assert tops[1] > coasts.QUAY_M + 4.0


def test_every_quay_face_is_flat_and_has_a_size() -> None:
    for face in _corners(_dressed(_chart([PIER]))):
        a, b, c, *_ = face
        normal = np.cross(b - a, c - a)
        assert math.hypot(*normal) > 1e-6
        assert np.abs((face - a) @ normal).max() < 0.05 * math.hypot(*normal)
