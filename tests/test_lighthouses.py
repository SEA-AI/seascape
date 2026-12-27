"""The shape of a lighthouse."""

import numpy as np
import pytest

from seascape.physics.buildings import Faces, Part, Rgb
from seascape.physics.lighthouses import PAINTS, Stage, Tower, grown, ring

TOWER = Tower(
    sides=8,
    stages=(
        Stage(to_m=6.0, foot_m=9.0, head_m=8.0, paint="white"),
        Stage(to_m=12.0, foot_m=8.0, head_m=7.0, paint="blue", gallery_m=9.5),
    ),
    lantern_m=2.4,
    glass_m=14.0,
    height_m=16.0,
    roof="red",
    cornerstones=True,
)


def _polygons(faces: Faces) -> list[np.ndarray]:
    return np.split(np.array(faces.corners), np.cumsum(faces.sizes)[:-1])


def _colours(faces: Faces, low_m: float, high_m: float) -> set[Rgb]:
    """Of the walls that span just this height."""
    return {
        rgb
        for face, part, rgb in zip(
            _polygons(faces), faces.parts, faces.colours, strict=True
        )
        if part is Part.TRIM and (face[:, 2].min(), face[:, 2].max()) == (low_m, high_m)
    }


def test_a_lighthouse_is_as_tall_and_wide_as_asked() -> None:
    corners = np.array(grown(TOWER).corners)
    foot = corners[corners[:, 2] == 0.0]
    assert corners[:, 2].max() == pytest.approx(16.0)
    assert np.ptp(foot, axis=0)[:2] == pytest.approx([9.0, 9.0])


@pytest.mark.parametrize("sides", [4, 8, 24])
def test_a_lighthouse_s_front_is_flat(sides: int) -> None:
    left, right = ring(sides, 5.0)[:2]
    assert (left[1], right[1]) == pytest.approx((2.5, 2.5))


def test_each_stage_wears_its_paint_between_cornerstones() -> None:
    faces, stone = grown(TOWER), PAINTS["stone"]
    assert _colours(faces, 0.0, 6.0) == {PAINTS["white"], stone}
    assert _colours(faces, 6.0, 12.0) == {PAINTS["blue"], stone}


def _outward(corners: np.ndarray) -> float:
    """How far a face looks away from the tower's axis."""
    a, b, c = corners[:3]
    normal, middle = np.cross(b - a, c - a), np.mean(corners, axis=0)
    return float(normal[:2] @ middle[:2])


def test_walls_look_outward() -> None:
    walls = [face for face in _polygons(grown(TOWER)) if np.ptp(face[:, 2]) > 0.5]
    assert min(map(_outward, walls)) > 0.0
