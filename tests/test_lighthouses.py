"""The shape of a lighthouse."""

import math

import numpy as np
import pytest

from seascape.physics.buildings import Faces, Part, Rgb, ring
from seascape.physics.lighthouses import PAINTS, SLAB_M, Stage, Tower, grown

TOWER = Tower(
    sides=8,
    stages=(
        Stage(to_m=6.0, foot_m=9.0, head_m=8.0, paint="white"),
        Stage(
            to_m=12.0, foot_m=8.5, head_m=7.0, paint="blue", gallery_m=9.5, iron=True
        ),
    ),
    lantern_m=2.4,
    glass_m=14.0,
    height_m=16.0,
    roof="red",
    cornerstones=True,
)


def _faces(faces: Faces, part: Part) -> list[tuple[np.ndarray, Rgb]]:
    """Each face of `part`, its corners (N, 3) and its colour."""
    polygons = np.split(np.array(faces.corners), np.cumsum(faces.sizes)[:-1])
    drawn = zip(polygons, faces.parts, faces.colours, strict=True)
    return [(face, rgb) for face, of, rgb in drawn if of is part]


@pytest.mark.parametrize(
    ("up_m", "wide_m"),
    [(0.0, 9.0), (6.0, 8.5), (12.0, 9.5)],
    ids=["foot", "ledge", "gallery"],
)
def test_a_lighthouse_is_as_wide_as_asked(up_m: float, wide_m: float) -> None:
    corners = np.array(grown(TOWER).corners)
    level = corners[np.isclose(corners[:, 2], up_m)]
    assert np.ptp(level, axis=0)[:2] == pytest.approx([wide_m, wide_m])


@pytest.mark.parametrize(
    ("up_m", "wide_m"), [(6.0, 8.5), (12.0 - SLAB_M, 9.5)], ids=["ledge", "gallery"]
)
def test_what_overhangs_is_closed_from_below(up_m: float, wide_m: float) -> None:
    flat = [
        face for face, _ in _faces(grown(TOWER), Part.IRON) if np.ptp(face[:, 2]) == 0.0
    ]
    below = [f for f in flat if np.cross(f[1] - f[0], f[2] - f[1])[2] < 0.0]
    [under] = [face for face in below if face[0, 2] == pytest.approx(up_m)]
    assert np.ptp(under, axis=0)[:2] == pytest.approx([wide_m, wide_m])


def test_a_gallery_has_a_rail() -> None:
    rails = [face for face, _ in _faces(grown(TOWER), Part.RAIL)]
    assert {face[:, 2].min() for face in rails} == {12.0}
    assert len(rails) == TOWER.sides


def test_a_lighthouse_tapers() -> None:
    walls = [face for face, _ in _faces(grown(TOWER), Part.TRIM)]
    head = np.concatenate([f[f[:, 2] == 6.0] for f in walls if np.ptp(f[:, 2]) > 0.0])
    assert np.ptp(head, axis=0)[:2] == pytest.approx([8.0, 8.0])


@pytest.mark.parametrize("sides", [4, 24])
def test_a_lighthouse_s_front_is_flat(sides: int) -> None:
    left, right = ring(sides, 5.0)[:2]
    assert (left[1], right[1]) == pytest.approx((2.5, 2.5))


def test_cornerstones_stand_at_the_corners() -> None:
    walls = [w for w in _faces(grown(TOWER), Part.TRIM) if w[0][:, 2].min() == 0.0]
    corner_m = 9.0 / 2 / math.cos(math.pi / 8)
    reach = {rgb: np.hypot(*face[:2, :2].T).max() for face, rgb in walls}
    assert reach[PAINTS["stone"]] == pytest.approx(corner_m)
    assert reach[PAINTS["white"]] < corner_m - 0.1


@pytest.mark.parametrize(
    "plain",
    [
        TOWER._replace(cornerstones=False),
        TOWER._replace(stages=(TOWER.stages[0]._replace(foot_m=5.0, head_m=5.0),)),
    ],
    ids=["none asked", "narrow sides"],
)
def test_some_lighthouses_have_no_cornerstones(plain: Tower) -> None:
    assert {rgb for _, rgb in _faces(grown(plain), Part.TRIM)} == {PAINTS["white"]}


def test_an_iron_stage_is_of_plate_in_its_paint() -> None:
    walls = _faces(grown(TOWER), Part.IRON)
    colours = {rgb for face, rgb in walls if face[:, 2].max() <= 12.0}
    assert colours == {PAINTS["blue"]}
    assert {rgb for face, rgb in walls if face[:, 2].min() >= 14.0} == {PAINTS["red"]}


def test_windows_stand_off_a_tall_stage() -> None:
    panes = [face for face, _ in _faces(grown(TOWER), Part.WALL)]
    windows = [face for face in panes if face[:, 2].max() < 6.0]
    corners = np.concatenate(windows)
    wall_m = np.interp(corners[:, 2], [0.0, 6.0], [9.0, 8.0]) / 2
    assert len(windows) == 4
    assert np.all(np.abs(corners[:, :2]).max(axis=1) > wall_m)


def test_the_lantern_is_glazed_all_round_under_its_roof() -> None:
    panes = [face for face, _ in _faces(grown(TOWER), Part.WALL)]
    glass = [face for face in panes if face[:, 2].min() >= 12.0]
    roof = [face for face, _ in _faces(grown(TOWER), Part.IRON)]
    assert len(glass) == 8
    assert {(f[:, 2].min(), f[:, 2].max()) for f in glass} == {(12.0, 14.0)}
    assert max(face[:, 2].max() for face in roof) == pytest.approx(16.0)


def _outward(corners: np.ndarray) -> float:
    """How far a face looks away from the tower's axis."""
    a, b, c = corners[:3]
    normal, middle = np.cross(b - a, c - a), np.mean(corners, axis=0)
    return float(normal[:2] @ middle[:2])


def test_walls_look_outward() -> None:
    faces = grown(TOWER)
    walls = [face for part in Part for face, _ in _faces(faces, part)]
    assert min(_outward(face) for face in walls if np.ptp(face[:, 2]) > 0.5) > 0.0
