"""The shape of a medieval stone hall or tower."""

from collections import Counter

import numpy as np
import pytest
from mathutils.bvhtree import BVHTree

from seascape.physics.buildings import Faces, Part
from seascape.physics.keeps import (
    LEDGE_M,
    OVER_ROOF_M,
    PARAPET_M,
    Keep,
    Row,
    Turret,
    grown,
)

TOWER = Keep(
    long_m=20.0,
    deep_m=14.0,
    wall_m=22.0,
    ridge_m=28.0,
    rock="granite",
    roof="slate",
    rows=(Row(sill_m=10.0, wide_m=1.6, tall_m=3.0, front=5, side=2),),
    ledges_m=(18.0,),
    turret=Turret(right_m=4.0, wide_m=2.6, wall_m=25.0, tip_m=34.0),
)
HALL = TOWER._replace(stepped=True, roof="copper", turret=None)
WALK_M = TOWER.wall_m - PARAPET_M


def _solid(faces: Faces) -> BVHTree:
    ends = np.cumsum(faces.sizes).tolist()
    whole = [range(b - n, b) for b, n in zip(ends, faces.sizes, strict=True)]
    return BVHTree.FromPolygons(faces.corners, whole)


@pytest.mark.parametrize(
    ("keep", "start", "way", "at_m", "part"),
    [
        (TOWER, (0, 50, 5), (0, -1, 0), 43.0, Part.TRIM),
        (TOWER, (7.0, 50, 21.7), (0, -1, 0), 43.0, Part.TRIM),
        (TOWER, (8.14, 50, 21.7), (0, -1, 0), 45.52, Part.ROOF),
        (TOWER, (0, 50, 11), (0, -1, 0), 42.88, Part.TRIM),
        (TOWER, (0.3, 50, 11), (0, -1, 0), 42.92, Part.WALL),
        (TOWER, (0.7, 50, 12.9), (0, -1, 0), 43.0, Part.TRIM),
        (HALL, (0.74, 50, 12.3), (0, -1, 0), 43.0, Part.TRIM),
        (HALL, (0.74, 50, 12.0), (0, -1, 0), 42.92, Part.WALL),
        (TOWER, (50, 0, 5), (-1, 0, 0), 40.0, Part.TRIM),
        (TOWER, (5, 5.7, 50), (0, 0, -1), 50 - WALK_M, Part.DECK),
        (TOWER, (0, 5.7, 21), (0, 1, 0), 0.3, Part.TRIM),
        (TOWER, (8.7, 0, 21), (1, 0, 0), 0.3, Part.TRIM),
        (TOWER, (0, 7.05, 5), (0, 0, 1), 13.0, Part.TRIM),
        (TOWER, (0, 7.05, 30), (0, 0, -1), 12.0 - LEDGE_M[0], Part.TRIM),
        (TOWER, (0, 0.01, 50), (0, 0, -1), 22.0, Part.ROOF),
        (TOWER, (50, 0, 24), (-1, 0, 0), 41.6, Part.TRIM),
        (TOWER, (-50, 0, 24), (1, 0, 0), 41.6, Part.TRIM),
        (TOWER, (-4, 50, 24), (0, -1, 0), 44.0, Part.TRIM),
        (HALL, (0, 0.01, 50), (0, 0, -1), 22.0, Part.IRON),
        (HALL, (50, 0, 28.5), (-1, 0, 0), 40.0, Part.TRIM),
        (HALL, (0, 0, 28.5), (1, 0, 0), 9.0, Part.TRIM),
    ],
    ids=[
        "front",
        "parapet",
        "gap in the parapet",
        "post",
        "pane",
        "beside a round arch",
        "beside a pointed arch",
        "under a pointed arch",
        "end",
        "walk",
        "inner front",
        "inner end",
        "ledge from below",
        "ledge from above",
        "slates",
        "gable",
        "far gable",
        "turret",
        "copper",
        "stepped gable",
        "stepped gable's back",
    ],
)
def test_each_part_stands_in_its_place_and_faces_out(
    keep: Keep,
    start: tuple[float, float, float],
    way: tuple[float, float, float],
    at_m: float,
    part: Part,
) -> None:
    faces = grown(keep)
    _, normal, i, off_m = _solid(faces).ray_cast(start, way)
    assert off_m == pytest.approx(at_m, abs=0.05)
    assert normal.dot(way) < 0.0
    assert faces.parts[i] == part


def test_a_keep_is_as_long_deep_and_tall_as_asked() -> None:
    corners = np.array(grown(TOWER._replace(ledges_m=(), rows=())).corners)
    assert np.ptp(corners, axis=0) == pytest.approx([20.0, 14.0, 34.0])


# By hand: a parapet stands 1.6 m over the walk, so a ridge 0.1 m over the walls is low.
@pytest.mark.parametrize("ridge_m", [22.1, 28.0, 45.0])
def test_a_stepped_gable_hides_the_roof_s_edge(ridge_m: float) -> None:
    solid = _solid(grown(HALL._replace(ridge_m=ridge_m, rows=(), ledges_m=())))
    for y_m in np.linspace(-5.3, 5.3, 40):
        _, _, _, roof_m = solid.ray_cast((8.5, y_m, 60.0), (0, 0, -1))
        _, _, _, gable_m = solid.ray_cast((9.5, y_m, 60.0), (0, 0, -1))
        assert gable_m < roof_m
    corners = np.array(grown(HALL._replace(ridge_m=ridge_m)).corners)
    assert corners[:, 2].max() == pytest.approx(ridge_m + OVER_ROOF_M)


@pytest.mark.parametrize(("keep", "panes"), [(TOWER, 1), (HALL, 2)])
def test_every_window_shows_from_outside(keep: Keep, panes: int) -> None:
    faces = grown(keep)
    solid = _solid(faces)
    seen: Counter[tuple[int, int]] = Counter()
    ends = np.cumsum(faces.sizes)
    for i in np.flatnonzero(np.array(faces.parts) == Part.WALL).tolist():
        pane = np.array(faces.corners[ends[i] - faces.sizes[i] : ends[i]])
        out = np.cross(pane[1] - pane[0], pane[2] - pane[0])
        out /= np.linalg.norm(out)
        # Judgement: clear of the post up its middle.
        aside = 0.2 * np.cross([0.0, 0.0, 1.0], out)
        start = pane.mean(0) + aside + 50.0 * out
        assert solid.ray_cast(start.tolist(), (-out).tolist())[2] == i
        x, y, _ = out.round().astype(int).tolist()
        seen[x, y] += 1
    front, side = 5 * panes, 2 * panes
    assert seen == {(0, 1): front, (0, -1): front, (1, 0): side, (-1, 0): side}


def test_each_rock_has_its_colours() -> None:
    granite, schist = (
        set(grown(TOWER._replace(rock=rock, turret=None)).colours)
        for rock in ("granite", "schist")
    )
    # By hand: both have the ledge, the panes and the slates.
    assert len(granite & schist) == 3


def test_copper_wears_less_than_the_stone_under_it() -> None:
    faces = grown(TOWER._replace(roof="copper"))
    worn = {part: set() for part in Part}
    for part, wear in zip(faces.parts, faces.wear, strict=True):
        worn[part].add(wear)
    assert max(worn[Part.IRON]) < min(worn[Part.TRIM])
