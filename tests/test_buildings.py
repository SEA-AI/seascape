"""A town grown from outlines: the shapes, and what the bands see of them."""

import math
from pathlib import Path
from typing import Any

import bpy
import numpy as np
import pytest
from mathutils import Matrix

from seascape.blender import blend, buildings, heat, rigs, sky
from seascape.physics import lwir, thermal
from seascape.physics.buildings import (
    BLANK,
    CORDON_OUT_M,
    LOUVRE,
    MANNERS,
    PARAPET_M,
    PROUD_M,
    RAMPART_M,
    SPIRE_M,
    STONE,
    STUCCO,
    BellTower,
    Facade,
    Faces,
    Footprint,
    Kind,
    Look,
    Part,
    Roof,
    Style,
    beside,
    block,
    grow,
    inset,
    ring,
    within,
)
from seascape.physics.lighthouses import Stage, Tower, grown
from tests.probes import probe
from tests.scenarios import variant

HOUSE = np.array([[0, 0], [12, 0], [12, 9], [0, 9]], float)
TERRACE = np.array([[0, 0], [60, 0], [60, 30], [0, 30]], float)
SHED = np.array([[0, 0], [40, 0], [40, 18], [0, 18]], float)
NARROW = np.array([[0, 0], [9, 0], [9, 5.5], [0, 5.5]], float)
NOTCHED = np.array([[0, 0], [14, 0], [14, 7], [9, 7], [9, 12], [0, 12]], float)
COURT = np.array(
    [[0, 0], [24, 0], [24, 14], [15, 14], [15, 9], [9, 9], [9, 14], [0, 14]], float
)
L_SHAPE = np.array([[0, 0], [40, 0], [40, 15], [15, 15], [15, 40], [0, 40]], float)
ROUND = 8.0 * np.array(
    [(math.cos(a), math.sin(a)) for a in np.linspace(0.0, math.tau, 24, endpoint=False)]
)
# By hand: a tower whose sides are as long as a town wall is thick.
OCTAGON = ROUND[::3] * RAMPART_M / np.linalg.norm(ROUND[3] - ROUND[0])
FLOOR_M, FOOT_M = 5.0, 3.0
TURN = np.array([[0.8, -0.6], [0.6, 0.8]])
AWAY_M = np.array([900.0, -700.0])


def _grown(
    outline: np.ndarray, kind: Kind, height_m: float, seed: int, style: Style = "nordic"
) -> Faces:
    faces = Faces()
    footprint = Footprint(outline, FLOOR_M, FOOT_M, height_m, kind)
    grow(faces, footprint, style, np.random.default_rng(seed))
    return faces


def _sorted(rows: np.ndarray) -> np.ndarray:
    return rows[np.lexsort(np.round(rows, 2).T)]


def _of(faces: Faces, part: Part) -> list[np.ndarray]:
    """The corners of each of `part`'s faces, (N, 3) each."""
    return [f for f, p in zip(_split(faces), faces.parts, strict=True) if p is part]


def _split(faces: Faces) -> list[np.ndarray]:
    """The corners of each face, (N, 3) each."""
    return np.split(np.array(faces.corners, float), np.cumsum(faces.sizes)[:-1])


def _to_corner_m(face: np.ndarray) -> float:
    """How near a corner of `HOUSE` the face comes, seen from above."""
    return float(np.linalg.norm(face[:, None, :2] - HOUSE, axis=-1).min())


SHAPES = [
    pytest.param(HOUSE, "house", 6.0, id="house"),
    pytest.param(L_SHAPE, "block", 9.0, id="L"),
    pytest.param(L_SHAPE * 0.3, "house", 6.0, id="small-L"),
    pytest.param(NOTCHED, "house", 6.0, id="notched"),
    pytest.param(COURT, "house", 6.0, id="court"),
    pytest.param(TERRACE, "block", 30.0, id="tall"),
    pytest.param(SHED, "shed", 8.0, id="shed"),
    pytest.param(SHED, "church", 9.0, id="church"),
    pytest.param(L_SHAPE, "church", 9.0, id="L-church"),
]
SEEDS = range(20)


@pytest.mark.parametrize(("outline", "kind", "height_m"), SHAPES)
def test_a_building_stands_on_its_outline(
    outline: np.ndarray, kind: Kind, height_m: float
) -> None:
    turned = outline @ TURN.T + AWAY_M
    grown = [_grown(turned, kind, height_m, seed) for seed in SEEDS]
    corners = np.concatenate([np.array(faces.corners, float) for faces in grown])
    plan = (corners[:, :2] - AWAY_M) @ TURN
    assert corners[:, 2].min() == FOOT_M
    assert min(max(c[2] for c in faces.corners) for faces in grown) > FLOOR_M + 5.0
    # Judgement: eaves, rails and cornices stand out less than 2 m.
    assert (plan.min(0) > outline.min(0) - 2.0).all()
    assert (plan.max(0) < outline.max(0) + 2.0).all()


@pytest.mark.parametrize(("outline", "kind", "height_m"), SHAPES)
def test_a_wall_stands_along_every_edge(
    outline: np.ndarray, kind: Kind, height_m: float
) -> None:
    """Anticlockwise from outside, from the foot up."""
    turned = outline @ TURN.T + AWAY_M
    edges = _sorted(np.c_[turned, np.roll(turned, -1, 0)])
    wrong = []
    for seed in SEEDS:
        walls = _of(_grown(turned, kind, height_m, seed), Part.WALL)
        based = np.array([w[:2, :2].ravel() for w in walls if w[0, 2] == FOOT_M])
        if len(based) != len(edges) or np.abs(_sorted(based) - edges).max() > 0.01:
            wrong.append(seed)
    assert wrong == []


@pytest.mark.parametrize(("outline", "kind", "height_m"), SHAPES)
def test_a_roof_covers_the_whole_building(
    outline: np.ndarray, kind: Kind, height_m: float
) -> None:
    grid = np.random.default_rng(0).uniform(0.0, 60.0, (3000, 2))
    points = grid[within(outline, grid)]
    leaking = []
    for seed in SEEDS:
        faces = _grown(outline, kind, height_m, seed)
        tops = _of(faces, Part.ROOF) + _of(faces, Part.DECK)
        under = np.any([within(top[:, :2], points) for top in tops], axis=0)
        if not under.all():
            leaking.append(seed)
    assert leaking == []


def test_no_loft_window_stands_through_the_roof() -> None:
    """On a narrow house, whose gable has little room for one."""
    through = []
    for seed in range(200):
        faces = _grown(NARROW, "house", 6.0, seed)
        roof = [top for top in _of(faces, Part.ROOF) if np.ptp(top[:, 2]) > 0.5]
        for wall in _of(faces, Part.WALL):
            ends = np.abs(wall[:, 0] - NARROW[:, 0].mean()) > np.ptp(NARROW[:, 0]) / 2
            if ends.all() and wall[0, 2] > FLOOR_M:
                through += [seed for c in wall if c[2] > _height_m(roof, c[1]) + 0.01]
    assert through == []


def _height_m(roof: list[np.ndarray], y: float) -> float:
    """Of a ridged roof along x, over `y`."""
    slopes = (np.interp(y, *top[np.argsort(top[:, 1])][:, 1:].T) for top in roof)
    return max(slopes)


def test_a_high_rise_has_a_flat_roof() -> None:
    assert not any(_of(_grown(HOUSE, "block", 40.0, s), Part.ROOF) for s in SEEDS)


@pytest.mark.parametrize(
    ("roof", "steep", "crowned"),
    [
        ("flat", False, True),
        ("gabled", True, False),
        ("hipped", True, False),
        ("mansard", True, True),
    ],
)
def test_a_house_looks_as_the_map_says(roof: Roof, steep: bool, crowned: bool) -> None:
    wall, tile = (0.1, 0.2, 0.3), (0.3, 0.2, 0.1)
    look = Look(wall, tile, roof)
    footprint = Footprint(HOUSE, FLOOR_M, FOOT_M, 6.0, "house", look=look)

    def like(rgb: tuple[float, ...], said: tuple[float, float, float]) -> bool:
        return np.divide(rgb, said) == pytest.approx(rgb[0] / said[0])

    for seed in SEEDS:
        faces = Faces()
        grow(faces, footprint, "nordic", np.random.default_rng(seed))
        painted = list(zip(faces.parts, faces.colours, strict=True))
        assert any(like(rgb, wall) for p, rgb in painted if p is Part.WALL)
        tiled = [like(rgb, tile) for p, rgb in painted if p is Part.ROOF]
        assert bool(tiled) == steep
        assert all(tiled)
        ends = [f for f in _of(faces, Part.ROOF) if len(f) == 3]
        assert bool(ends) == (roof == "hipped")
        decks = [like(rgb, tile) for p, rgb in painted if p is Part.DECK]
        assert bool(decks) == crowned
        assert all(decks) == (roof != "mansard")


@pytest.mark.parametrize(
    ("other", "part"),
    [
        pytest.param({"height_m": 40.0}, Part.WALL, id="a taller part"),
        pytest.param(
            {"look": Look((0.1, 0.2, 0.3), None, "gabled")}, Part.ROOF, id="painted"
        ),
    ],
)
def test_parts_of_one_building_share_its_colours(
    other: dict[str, Any], part: Part
) -> None:
    low = Footprint(HOUSE, FLOOR_M, FOOT_M, 6.0, "block", look=Look(roof="gabled"))
    for seed in SEEDS:
        colours = []
        for footprint in (low, low._replace(**other)):
            faces = Faces()
            grow(faces, footprint, "nordic", np.random.default_rng(seed))
            pairs = zip(faces.parts, faces.colours, strict=True)
            colours.append({rgb for p, rgb in pairs if p is part})
        assert colours[0]
        assert colours[0] == colours[1]


@pytest.mark.parametrize(
    ("outline", "kind", "height_m"),
    [
        pytest.param(HOUSE, "block", 40.0, id="high-rise"),
        pytest.param(L_SHAPE, "shed", 5.0, id="L-shed"),
    ],
)
def test_a_roof_mapped_as_pitched_is_never_flat(
    outline: np.ndarray, kind: Kind, height_m: float
) -> None:
    look = Look(roof="gabled")
    footprint = Footprint(outline, FLOOR_M, FOOT_M, height_m, kind, look=look)
    for seed in SEEDS:
        faces = Faces()
        grow(faces, footprint, "nordic", np.random.default_rng(seed))
        roofs = _of(faces, Part.ROOF)
        assert roofs
        chimney_m = np.array(faces.corners)[:, 2].max() - max(
            face[:, 2].max() for face in roofs
        )
        assert (chimney_m > 0.0) == (kind != "shed")


RAMPART = np.array([[0, 0], [24, 0], [24, RAMPART_M], [0, RAMPART_M]], float)
PARAPET_TOP_M = FLOOR_M + 6.0 + PARAPET_M[1]


def _openings(outline: np.ndarray, edge: int) -> np.ndarray:
    """(N,), whether the parapet leaves points along `outline`'s `edge` open."""
    faces = _grown(outline, "fort", 6.0, 0)
    merlons = [f for f in _of(faces, Part.MASONRY) if (f[:, 2] == PARAPET_TOP_M).all()]
    a, b = outline[edge], outline[(edge + 1) % len(outline)]
    inward = np.array([a[1] - b[1], b[0] - a[0]]) / np.linalg.norm(b - a)
    points = a + np.linspace(0.02, 0.98, 400)[:, None] * (b - a) + 0.3 * inward
    return ~np.any([within(m[:, :2], points) for m in merlons], axis=0)


@pytest.mark.parametrize(
    ("outline", "edge"),
    [
        *((HOUSE, edge) for edge in range(4)),
        (ROUND, 3),
        (ROUND * 0.4, 3),
        (OCTAGON, 3),
    ],
)
def test_a_keep_has_a_parapet_with_openings_on_every_side(
    outline: np.ndarray, edge: int
) -> None:
    # Judgement: under half of it is open.
    assert 0.1 < _openings(outline, edge).mean() < 0.5


def test_the_ends_of_a_length_of_town_wall_stay_open_to_the_next() -> None:
    # By hand: the middle of an end, clear of the parapets along the sides.
    assert _openings(RAMPART, 1)[150:250].all()
    assert _openings(RAMPART, 0).mean() < 0.4


def test_a_fort_s_stones_are_boxes_open_only_where_they_stand_on_something() -> None:
    faces = _of(_grown(HOUSE, "fort", 6.0, 0), Part.MASONRY)
    edges = {
        (*np.round(a, 6), *np.round(b, 6))
        for face in faces
        for a, b in zip(face, np.roll(face, -1, 0), strict=True)
    }
    open_m = {edge[2] for edge in edges if (*edge[3:], *edge[:3]) not in edges}
    assert open_m == {FOOT_M, FLOOR_M + 6.0}


@pytest.mark.parametrize(
    "outline",
    [
        pytest.param(HOUSE, id="square"),
        pytest.param([[0, 0], [24, 0], [0, 24]], id="acute"),
        pytest.param([[0, 0], [24, 0], [0, 10]], id="sharp"),
    ],
)
def test_no_two_merlons_of_a_fort_share_room(outline: np.ndarray) -> None:
    faces = _of(_grown(np.array(outline, float), "fort", 6.0, 0), Part.MASONRY)
    tops = [f[:, :2] for f in faces if (f[:, 2] == PARAPET_TOP_M).all()]
    points = np.random.default_rng(0).uniform(0.0, 24.0, (20000, 2))
    assert np.sum([within(top, points) for top in tops], axis=0).max() == 1


def test_a_keep_as_wide_as_a_town_wall_has_a_parapet_all_round() -> None:
    keep = RAMPART_M * np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    assert not any(_openings(keep, edge).all() for edge in range(4))


def test_a_fort_stands_where_two_of_its_sides_are_in_line() -> None:
    outline = np.array([[0, 0], [5, 0], [10, 0], [10, 10]], float)
    corners = np.array(_grown(outline, "fort", 6.0, 0).corners, float)
    assert corners[:, 1].min() == pytest.approx(-CORDON_OUT_M)


def test_a_cordon_runs_on_from_one_length_of_wall_to_the_next() -> None:
    corners = np.array(_grown(RAMPART, "fort", 6.0, 0).corners, float)
    assert corners[:, 1].min() == pytest.approx(-CORDON_OUT_M)
    assert (corners[:, 0].min(), corners[:, 0].max()) == pytest.approx((0.0, 24.0))


def test_a_fort_stands_whole_and_blank_on_its_outline() -> None:
    faces = _grown(L_SHAPE, "fort", 6.0, 0)
    assert set(faces.parts) == {Part.MASONRY}
    corners = np.array(faces.corners, float)
    assert corners[:, 2].min() == FOOT_M
    tops = [f for f in _of(faces, Part.MASONRY) if (f[:, 2] == FLOOR_M + 6.0).all()]
    points = np.random.default_rng(0).uniform(0.0, 40.0, (1000, 2))
    points = points[within(L_SHAPE, points)]
    assert np.any([within(top[:, :2], points) for top in tops], axis=0).all()


@pytest.mark.parametrize(("style", "count"), [("british", 0), ("portuguese", 5)])
def test_a_portuguese_fort_has_a_turret_on_each_outer_corner(
    style: Style, count: int
) -> None:
    corners = np.array(_grown(L_SHAPE, "fort", 6.0, 0, style).corners, float)
    high = corners[corners[:, 2] > PARAPET_TOP_M + 1.0, :2]
    near = np.linalg.norm(high[:, None] - L_SHAPE, axis=-1) < 2.0
    assert near.any(axis=0).sum() == count


# 10 m long, its beam 3.2 m, by hand.
HULL = np.array([[1.2, 0.0], [1.6, 5.5], [0.0, 10.0], [-1.6, 5.5], [-1.2, 0.0]])
BOATS = [np.array(_grown(HULL, "boat", 1.0, seed).corners) for seed in range(200)]
BOAT_TOPS_M = np.array([boat[:, 2].max() for boat in BOATS]) - FLOOR_M - 1.0


def test_a_boat_stays_over_its_hull() -> None:
    assert max(np.abs(boat[:, 0]).max() for boat in BOATS) <= 1.6 + 1e-6


def test_three_boats_in_four_carry_a_mast() -> None:
    # Judgement: the draw's spread over 200 boats is 3 %, so 10 % clears it.
    assert (BOAT_TOPS_M > 10.0).mean() == pytest.approx(0.75, abs=0.1)


def test_a_motor_boat_is_lower_than_its_hull_is_long() -> None:
    assert BOAT_TOPS_M[BOAT_TOPS_M < 10.0].max() < 3.0


def _steeple_m(outline: np.ndarray, height_m: float, style: Style, seed: int) -> float:
    """How high a church stands over its walls."""
    grown = _grown(outline, "church", height_m, seed, style)
    return max(c[2] for c in grown.corners) - FLOOR_M - height_m


@pytest.mark.parametrize("height_m", [9.0, 20.0])
@pytest.mark.parametrize(
    ("style", "over_walls"),
    [
        ("british", {2.5, 4.0}),
        ("nordic", {3.8}),
        ("norwegian", {4.0, 4.4}),
        ("breton", {4.5}),
    ],
)
def test_a_steeple_rises_as_its_region_builds(
    style: Style, over_walls: set[float], height_m: float
) -> None:
    # By hand: an 18 m wide nave has a tower 8 m wide, whose walls stand 16 m over its.
    tops_m = {round(_steeple_m(SHED, height_m, style, seed), 6) for seed in SEEDS}
    assert tops_m == {round(8.0 * over, 6) for over in over_walls}


def _bell_openings(faces: Faces) -> np.ndarray:
    """(N, 3), the tip of each."""
    colours = zip(_split(faces), faces.colours, strict=True)
    dark = [face for face, rgb in colours if rgb == LOUVRE]
    return np.array([face[face[:, 2].argmax()] for face in dark])


def test_bells_sound_from_every_side_of_a_tower() -> None:
    tips = _bell_openings(_grown(SHED, "church", 9.0, 0, "nordic"))
    assert len(tips) == 4
    # By hand: the tower is 8 m wide, and the openings show outside its walls.
    assert (np.ptp(tips, axis=0)[:2] > 8.0).all()


def test_a_portuguese_church_has_a_tower_at_both_corners_of_its_front() -> None:
    tips = _bell_openings(_grown(SHED, "church", 9.0, 0, "portuguese"))
    middle = SHED.mean(0)
    sides = np.sign(tips[:, :2] - middle).astype(int).tolist()
    front = sides[0][0]
    assert sorted(sides) == [[front, -1]] * 4 + [[front, 1]] * 4


@pytest.mark.parametrize(
    ("style", "part", "corners"),
    [("breton", Part.TRIM, 8), ("nordic", Part.DECK, 4), ("portuguese", Part.TRIM, 4)],
)
def test_a_steeple_ends_in_its_region_s_cap(
    style: Style, part: Part, corners: int
) -> None:
    """Stone on eight sides, sheet metal on four, or a stone dome."""
    faces = _grown(SHED, "church", 9.0, 0, style)
    tops = [face[:, 2].min() for face in _split(faces)]
    tip = int(np.argmax(tops))
    assert (faces.parts[tip], faces.sizes[tip]) == (part, corners)


def _high_m(faces: Faces) -> np.ndarray:
    """The distinct heights of its corners."""
    return np.unique(np.round([c[2] for c in faces.corners], 6))


def test_a_dome_bulges_where_a_spire_does_not() -> None:
    dome, spire = (
        _high_m(_grown(SHED, "church", 9.0, 0, style))
        for style in ("portuguese", "nordic")
    )
    # By hand: 0.35 of the way up a cap 0.35 as high as its 4.5 m wide tower.
    bulge_m = FLOOR_M + 9.0 + 4.5 * (1.4 + 0.35 * 0.35)
    assert np.isclose(dome, bulge_m).any()
    faces = _grown(SHED, "church", 9.0, 0, "portuguese")
    at = np.array([c for c in faces.corners if math.isclose(c[2], bulge_m)])
    # By hand: a straight taper would be under 0.7 of the tower's width there.
    assert np.linalg.norm(np.ptp(at[:, :2], axis=0)) > 0.8 * 4.5 * math.sqrt(2)
    assert len(spire[spire > FLOOR_M + 9.0 + 16.0]) == 1


def test_pinnacles_stand_at_a_tower_s_corners() -> None:
    faces = _grown(SHED, "church", 9.0, 0, "breton")
    # By hand: 0.7 of an 8 m wide tower over its walls.
    tip_m = FLOOR_M + 9.0 + 8.0 * (2.0 + 0.7)
    tips = np.array([c for c in faces.corners if math.isclose(c[2], tip_m)])
    assert (np.ptp(tips, axis=0)[:2] > 6.0).all()


def test_only_a_portuguese_tower_has_bare_cornerstones() -> None:
    def footed(style: Style) -> int:
        faces = _grown(SHED, "church", 9.0, 0, style)
        drawn = zip(_split(faces), faces.parts, faces.colours, strict=True)
        return len(
            {c for f, p, c in drawn if p is Part.TRIM and f[:, 2].min() == FOOT_M}
        )

    assert (footed("portuguese"), footed("nordic")) == (2, 1)


def test_a_region_paints_its_churches() -> None:
    """Granite in Brittany; whitewash, brick or stone in Sweden."""

    def tints(style: Style) -> float:
        walls = [
            rgb
            for seed in SEEDS
            for faces in [_grown(SHED, "church", 9.0, seed, style)]
            for rgb, part in zip(faces.colours, faces.parts, strict=True)
            if part is Part.WALL and rgb != LOUVRE
        ]
        return max(rgb[0] / rgb[2] for rgb in walls)

    assert tints("nordic") > 2.0 * tints("breton")


@pytest.mark.parametrize(
    ("wide_m", "drawn_m"), [(7.0, 7.0), (12.0, 8.0), (3.9, 4.5)], ids=str
)
def test_a_mapped_tower_keeps_its_place_and_width(
    wide_m: float, drawn_m: float
) -> None:
    """Up to the widest, or its region's width where the map has only a point."""
    outline = np.array([(0, 0), (1, 0), (1, 1), (0, 1)]) * wide_m + (25.0, 3.0)
    tips = _bell_openings(_churched(BellTower(outline, None)))
    assert len(tips) == 4
    np.testing.assert_allclose(tips[:, :2].mean(0), outline.mean(0), atol=1e-4)
    assert np.ptp(tips[:, 0]) == pytest.approx(drawn_m + 2 * PROUD_M, abs=1e-4)


@pytest.mark.parametrize("height_m", [27.0, 11.0])
@pytest.mark.parametrize("plain", [False, True])
def test_a_mapped_tower_is_as_high_as_mapped(plain: bool, height_m: float) -> None:
    outline = np.array([(25, 3), (30, 3), (30, 8), (25, 8)], float)
    around = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)])
    tower = [
        face
        for face in _split(_churched(BellTower(outline, height_m), plain=plain))
        if within(outline + around, face[:, :2]).all()
    ]
    assert np.concatenate(tower)[:, 2].max() == pytest.approx(FLOOR_M + height_m)


def _churched(tower: BellTower, *, plain: bool = False) -> Faces:
    footprint = Footprint(SHED, FLOOR_M, FOOT_M, 9.0, "church", (tower,))
    faces = Faces()
    if plain:
        block(faces, footprint)
    else:
        grow(faces, footprint, "portuguese", np.random.default_rng(0))
    return faces


def test_a_chapel_has_a_turret_on_its_gable() -> None:
    chapel = np.array([(0, 0), (13, 0), (13, 8), (0, 8)], float)
    faces = _grown(chapel, "church", 4.0, 0)
    [ridge_m] = {face[:, 2].max() for face in _of(faces, Part.ROOF)}
    tips = _bell_openings(faces)
    assert len(tips) == 4
    assert tips[:, 2].min() > ridge_m
    assert np.minimum(tips[:, 0], 13.0 - tips[:, 0]).max() < 2.0
    assert _high_m(faces).max() < ridge_m + 6.0


def test_a_round_tower_shades_as_a_curve_and_an_octagon_does_not() -> None:
    def bends(sides: int) -> bool:
        faces = Faces()
        faces.band((ring(sides, 6.0), 0.0), (ring(sides, 6.0), 9.0), Part.TRIM, STONE)
        mesh = buildings.raised("tower", faces, "british", None, rounded=True).data
        flat = np.array([p.normal for p in mesh.polygons for _ in p.loop_indices])
        shaded = np.array([n.vector for n in mesh.corner_normals])
        return not np.allclose(flat, shaded, atol=1e-3)

    assert bends(24)
    assert not bends(8)


def test_rounding_a_lighthouse_keeps_the_place_of_every_window() -> None:
    stage = Stage(to_m=9.0, foot_m=5.0, head_m=4.0, paint="white", gallery_m=6.0)
    light = grown(Tower(24, (stage,), 2.0, 11.0, 12.0, "red"))

    def windows(*, rounded: bool) -> np.ndarray:
        made = buildings.raised("light", light, "british", None, rounded=rounded)
        mesh = made.data
        marks = np.array([m.vector for m in mesh.attributes[buildings.BAYS].data])
        at = np.array([mesh.vertices[c.vertex_index].co for c in mesh.loops])
        return np.c_[at, marks]

    np.testing.assert_allclose(windows(rounded=True), windows(rounded=False), atol=2e-3)


@pytest.mark.parametrize("style", MANNERS)
@pytest.mark.parametrize("kind", ["house", "block", "shed", "church"])
def test_nothing_stands_higher_over_its_walls_than_spires_may(
    style: Style, kind: Kind
) -> None:
    tops = [
        max(c[2] for c in _grown(SHED, kind, 9.0, seed, style).corners)
        for seed in range(5)
    ]
    assert max(tops) <= FLOOR_M + 9.0 + SPIRE_M + 1e-6


def test_a_spire_stands_only_where_the_plan_has_room_for_it() -> None:
    """A deep notch leaves the box's middle inside but not a tower about it."""

    def top_m(notch_y: float) -> float:
        notch = [(15, 20), (15, notch_y), (5, notch_y), (5, 20)]
        outline = np.array([(0, 0), (20, 0), (20, 20), *notch, (0, 20)], float)
        return max(c[2] for c in _grown(outline, "church", 9.0, 0).corners)

    assert top_m(11.0) < FLOOR_M + 20.0
    assert top_m(15.0) > FLOOR_M + 30.0


def test_balconies_hang_outside_from_the_first_floor_up() -> None:
    hung = []
    for seed in SEEDS:
        faces = _grown(TERRACE, "block", 30.0, seed)
        trim = np.concatenate(_of(faces, Part.TRIM))
        # Judgement: a rail is a metre or more out, a cornice half that.
        out = np.maximum(-trim[:, :2], trim[:, :2] - TERRACE.max(0)).max(1)
        hung += trim[out > 0.9, 2].tolist()
    # By hand: 30 m in ten storeys, a slab hanging 0.2 m under the first floor's.
    assert min(hung) == pytest.approx(FLOOR_M + 3.0 - 0.2)


def test_an_iron_balcony_hangs_before_every_window_upstairs() -> None:
    railed = 0
    for seed in SEEDS:
        faces = _grown(TERRACE, "block", 12.0, seed, "portuguese")
        rails = _of(faces, Part.RAIL)
        if not rails:
            continue
        railed += 1
        # By hand: four storeys of 3 m, so three floors with balconies.
        feet = np.unique([rail[:, 2].min() for rail in rails])
        assert feet == pytest.approx(FLOOR_M + 3.0 * np.arange(1, 4))
        middle = np.array([rail.mean(0) for rail in rails])
        for foot in feet:
            here = middle[np.isclose(middle[:, 2], foot + 0.5), :2]
            past = np.concatenate([here - TERRACE.max(0), -here], axis=1) > 0.0
            assert past.any(0).all(), "a wall without balconies"
        top = [r[:2, 0].mean() for r in rails if r[:2, 1].max() < 0.0 and r[0, 2] > 13]
        every_m = 60.0 / len(top)
        assert 2.4 * 0.9 < every_m < 3.6 * 1.1
        assert sorted(top) == pytest.approx(every_m * (np.arange(len(top)) + 0.5))
    # By hand: seven in ten, give or take two sigma of 20 draws.
    assert 10 <= railed <= 18


def test_a_region_without_iron_draws_nothing_for_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    before = _grown(HOUSE, "house", 6.0, 0).corners
    monkeypatch.setattr("seascape.physics.buildings.IRON_LEVELS", 0)
    assert _grown(HOUSE, "house", 6.0, 0).corners == before


def test_a_breton_house_has_a_chimney_on_each_gable() -> None:
    twins = 0
    for seed in SEEDS:
        faces = _grown(HOUSE, "house", 6.0, seed, "breton")
        ridge_m = max((roof[:, 2].max() for roof in _of(faces, Part.ROOF)), default=0.0)
        tops = [t for t in _of(faces, Part.TRIM) if t[:, 2].min() > ridge_m]
        middles = sorted(t[:, 0].mean() for t in tops)
        # By hand: 0.6 m in from each end of a house 12 m long.
        twins += middles == pytest.approx([0.6, 11.4])
    assert twins > 10


def _bays(
    rings: tuple[np.ndarray, ...] = (), kind: Kind = "house", height_m: float = 9.0
) -> list[list[np.ndarray]]:
    """The stucco panes of the bay windows on `NARROW`, 9 m by 5.5 m, for each seed."""
    found = []
    for seed in SEEDS:
        faces = Faces()
        footprint = Footprint(NARROW, FLOOR_M, FOOT_M, height_m, kind)
        grow(faces, footprint, "british", np.random.default_rng(seed), rings)
        looks = zip(_of(faces, Part.WALL), _coloured(faces, Part.WALL), strict=True)
        found.append([w for w, rgb in looks if rgb == STUCCO])
    return found


def _coloured(faces: Faces, part: Part) -> list[tuple[float, ...]]:
    pairs = zip(faces.colours, faces.parts, strict=True)
    return [tuple(rgb) for rgb, of in pairs if of is part]


def test_an_english_house_has_canted_bays_along_its_long_sides() -> None:
    bayed = [panes for panes in _bays() if panes]
    # By hand: five in ten, give or take two sigma of 20 draws.
    assert 5 <= len(bayed) <= 15
    for panes in bayed:
        for left, front, right in zip(*[iter(panes)] * 3, strict=True):
            out = [np.ptp(pane[:, 1]) for pane in (left, front, right)]
            assert out == pytest.approx([0.8, 0.0, 0.8])
            assert np.ptp(left[:, 0]) > 0.1
            for pane in (left, front, right):
                assert pane[:, 2].min() == FOOT_M
                assert FLOOR_M + 5.0 < pane[:, 2].max() < FLOOR_M + 9.0


@pytest.mark.parametrize(("height_m", "most"), [(6.0, 2), (9.0, 3), (12.0, 3)])
def test_a_bay_window_ends_over_whole_storeys(height_m: float, most: int) -> None:
    tops = set()
    for seed in SEEDS:
        faces = Faces()
        footprint = Footprint(NARROW, FLOOR_M, FOOT_M, height_m, "house")
        grow(faces, footprint, "british", np.random.default_rng(seed))
        rows = np.split(np.array(faces.bays), np.cumsum(faces.sizes)[:-1])
        looks = zip(faces.parts, faces.colours, rows, strict=True)
        tops |= {
            row[:, 1].max()
            for of, rgb, row in looks
            if (of, rgb) == (Part.WALL, STUCCO)
        }
    assert tops
    assert tops <= set(range(2, most + 1))


def test_a_terraced_house_has_its_bays_on_the_street() -> None:
    """Not on the long sides, that its neighbours share."""
    rings = tuple(np.add(NARROW, [0.0, y_m]) for y_m in (-5.5, 5.5))
    panes = [pane for house in _bays(rings) for pane in house]
    assert panes
    for pane in panes:
        assert pane[:, 0].min() < 0.0 or pane[:, 0].max() > 9.0
        assert pane[:, 1].min() > 0.0
        assert pane[:, 1].max() < 5.5


def test_a_bay_window_keeps_clear_of_a_thin_shed() -> None:
    """One thinner than the bay is deep, so no corner of a bay stands in it."""
    shed = np.array([[-1.0, -0.7], [10.0, -0.7], [10.0, -0.1], [-1.0, -0.1]])
    panes = [pane for house in _bays((shed,)) for pane in house]
    assert panes
    assert all(pane[:, 1].min() >= 0.0 for pane in panes)


def test_a_tower_block_has_no_bay_windows() -> None:
    assert not any(_bays(kind="block", height_m=20.0))


def test_houses_that_touch_are_beside_each_other_but_on_no_pier() -> None:
    rows = [NARROW, np.add(NARROW, [0.0, 5.5]), np.add(NARROW, [0.0, 40.0]), NARROW]
    kinds: tuple[Kind, ...] = ("house", "house", "house", "pier")
    town = [
        Footprint(ring, FLOOR_M, FOOT_M, 6.0, kind)
        for ring, kind in zip(rows, kinds, strict=True)
    ]
    asked = np.array([True, True, True, False])
    assert [near.tolist() for near in beside(town, asked)] == [[1], [0], [], []]


@pytest.mark.parametrize("style", ["nordic", "norwegian"])
def test_a_wooden_house_has_white_boards_at_its_corners(style: Style) -> None:
    for seed in SEEDS:
        faces = _grown(HOUSE, "house", 6.0, seed, style)
        trims = zip(_of(faces, Part.TRIM), _coloured(faces, Part.TRIM), strict=True)
        tall = [(t, rgb) for t, rgb in trims if t[:, 2].min() == FOOT_M]
        # By hand: two on each of four corners, with none over 20 cm wide.
        assert len(tall) == 8
        for board, rgb in tall:
            assert min(rgb) > 0.6
            assert np.ptp(board[:, :2], axis=0).max() < 0.2
            assert _to_corner_m(board) < 0.1
            outside = np.maximum(-board[:, :2], board[:, :2] - HOUSE.max(0))
            assert (outside.max(axis=1) > 0.03).all()


@pytest.mark.parametrize(
    ("outline", "kind", "height_m"),
    [
        pytest.param(HOUSE, "block", 30.0, id="tall"),
        pytest.param(ROUND, "house", 6.0, id="round"),
    ],
)
def test_no_boards_cover_a_tall_or_a_round_house(
    outline: np.ndarray, kind: Kind, height_m: float
) -> None:
    trims = _of(_grown(outline, kind, height_m, 0), Part.TRIM)
    assert not [t for t in trims if t[:, 2].min() == FOOT_M]


@pytest.mark.parametrize(
    ("style", "outline", "steep"),
    [
        pytest.param("nordic", HOUSE / 2, True, id="boathouse"),
        pytest.param("nordic", SHED, False, id="hall"),
        pytest.param("british", HOUSE / 2, False, id="english"),
    ],
)
def test_a_small_shed_in_the_north_is_a_steep_painted_boathouse(
    style: Style, outline: np.ndarray, steep: bool
) -> None:
    grown = [_grown(outline, "shed", 4.0, seed, style) for seed in SEEDS]
    roofs = [roof for faces in grown for roof in _of(faces, Part.ROOF)]
    rises = [np.ptp(roof[:, 2]) / np.ptp(roof[:, 1]) for roof in roofs]
    # By hand: tan of the pitch, from 31 degrees up on a house and to 20 on a hall.
    assert (min(rises) > 0.55) if steep else (max(rises) < 0.4)
    # By hand: Falun red is over four times as red as green, cladding under three.
    red = [r / g > 4.0 for f in grown for r, g, _ in _coloured(f, Part.WALL)]
    assert any(red) is steep


def test_only_a_shed_has_no_windows() -> None:
    def glazed(kind: Kind) -> bool:
        faces = _grown(SHED, kind, 8.0, 0)
        return any(facade.width > 0.0 for facade in faces.facades)

    assert glazed("house")
    assert not glazed("shed")


@pytest.mark.parametrize(
    "mapped",
    [
        pytest.param(HOUSE[::-1], id="clockwise"),
        pytest.param(np.insert(HOUSE, 1, [6.0, 0.0], axis=0), id="needless-corner"),
    ],
)
def test_a_map_s_careless_outline_grows_the_same_walls(mapped: np.ndarray) -> None:
    walls, clean = (
        np.array(_of(_grown(outline, "block", 30.0, 0), Part.WALL))
        for outline in (mapped, HOUSE)
    )
    edges, wanted = (w[:, :2, :2].reshape(-1, 4) for w in (walls, clean))
    assert _sorted(edges) == pytest.approx(_sorted(wanted))


def test_an_outline_without_area_grows_nothing() -> None:
    assert _grown(HOUSE * (1.0, 0.0), "house", 6.0, 0).corners == []


def test_no_window_is_cut_at_a_corner_or_a_floor() -> None:
    faces = _grown(L_SHAPE, "block", 14.0, 0)
    corners, bays = np.array(faces.corners, float), np.array(faces.bays)
    walls = np.repeat([p is Part.WALL for p in faces.parts], faces.sizes)
    assert bays[walls, 0] == pytest.approx(np.round(bays[walls, 0]))
    floor = walls & (corners[:, 2] >= FLOOR_M)
    assert bays[floor, 1] == pytest.approx(np.round(bays[floor, 1]))
    top = walls & (corners[:, 2] == FLOOR_M + 14.0)
    foot = walls & (corners[:, 2] == FOOT_M)
    storey_m = 14.0 / bays[top, 1].max()
    assert bays[foot, 1] == pytest.approx((FOOT_M - FLOOR_M) / storey_m)


def test_an_outline_moves_in_until_it_would_fold() -> None:
    inner = inset(L_SHAPE, 3.0)
    assert inner is not None
    assert inner[0] == pytest.approx([3.0, 3.0])
    assert inner[3] == pytest.approx([12.0, 12.0])
    # By hand: its arms are 15 m wide, so 7.5 m closes them.
    assert inset(L_SHAPE, 7.6) is None
    notched = [[0, 0], [40, 0], [40, 20], [22, 20], [20, 5], [18, 20], [0, 20]]
    # By hand: the notch's tip is 5 m off the far wall.
    assert inset(np.array(notched, float), 4.0) is None


def test_a_corner_mapped_twice_is_one() -> None:
    triangle = np.array([[0, 0], [20, 0], [20, 0], [0, 20]], float)
    faces = _grown(triangle, "block", 9.0, 0)
    assert np.isfinite(faces.corners).all()
    assert len([w for w in _of(faces, Part.WALL) if w[0, 2] == FOOT_M]) == 3


def _ahead(folder: Path, wide_m: float) -> np.ndarray:
    """What stands in the first `wide_m` along X, from 3 km off -Y under an even sky of
    1, 1 m tall and 32 pixels.
    """
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.world = sc.world or bpy.data.worlds.new("sky")
    sc.world.node_tree.nodes["Background"].inputs["Color"].default_value = (1.0,) * 4
    sc.render.resolution_x, sc.render.resolution_y = round(32 * wide_m), 32
    sc.render.image_settings.file_format = "OPEN_EXR"
    lens = bpy.data.cameras.new("lens")
    lens.type, lens.ortho_scale, lens.clip_end = "ORTHO", wide_m, 5000.0
    probe(lens, at=(wide_m / 2, -3000.0, 0.5), pitch_deg=90.0, samples=16)
    sc.render.filepath = str(folder / "a.exr")
    bpy.ops.render.render(write_still=True)
    return blend.read(folder / "a.exr")[..., 0]


def _upright(wide_m: float, tall_m: float, y_m: float) -> list[tuple[float, ...]]:
    return [(0, y_m, 0), (wide_m, y_m, 0), (wide_m, y_m, tall_m), (0, y_m, tall_m)]


@pytest.mark.render
@pytest.mark.usefixtures("empty_blend")
def test_an_iron_rail_is_mostly_open(tmp_path: Path) -> None:
    faces, corners = Faces(), _upright(4.0, 1.0, 0.0)
    faces.add(corners, Part.RAIL, DARK, [(c[0], c[2]) for c in corners])
    buildings.raised("rail", faces, "portuguese", None)
    seen = _ahead(tmp_path, 4.0)
    # By hand: a sky of 1 between bars 3 cm wide every 12 cm, that reflect a tenth.
    assert seen[8:24].mean() == pytest.approx(0.75 + 0.25 * DARK[0], abs=0.03)
    assert seen[[0, -1]].mean() < 0.3


@pytest.mark.render
@pytest.mark.usefixtures("empty_blend")
def test_haze_counts_once_between_a_rail_s_bars(tmp_path: Path) -> None:
    """The left half of a wall stands behind a rail."""
    faces, corners = Faces(), _upright(4.0, 1.0, -1.0)
    faces.add(corners, Part.RAIL, DARK, [(c[0], c[2]) for c in corners])
    faces.add(_upright(8.0, 1.0, 0.0), Part.TRIM, DARK)
    hazy = variant(sky={"visibility_km": 5.0}).sky
    bpy.context.scene.world = sky.add_world(hazy, "eo")
    buildings.raised("rail", faces, "portuguese", None)
    sky.add_haze(hazy, "eo", 5000.0)
    seen = _ahead(tmp_path, 8.0)[8:24]
    behind, clear = np.median(seen[:, :128]), np.median(seen[:, 128:])
    assert clear > 0.0
    # Judgement: 2 %, past the grain. A second count adds half the airlight again.
    assert behind == pytest.approx(clear, rel=0.02)


@pytest.mark.render
@pytest.mark.usefixtures("empty_blend")
@pytest.mark.parametrize(
    ("style", "framed"), [("british", 0.1), ("breton", 0.3), ("nordic", 0.66)]
)
def test_a_region_frames_its_windows(
    tmp_path: Path, style: Style, framed: float
) -> None:
    faces = Faces()
    bays = [(0.0, 1.0), (1.0, 1.0), (1.0, 2.0), (0.0, 2.0)]
    look = Facade(width=0.5, height=0.5, seed=0.1)
    faces.add(_upright(1.0, 1.0, 0.0), Part.WALL, DARK, bays, look)
    buildings.raised("wall", faces, style, None)
    seen = _ahead(tmp_path, 1.0)
    # By hand: past the window, whose sides are a quarter of the wall off its middle,
    # and a twentieth more is stone.
    assert seen[10:22, 7].mean() == pytest.approx(framed, abs=0.05)


@pytest.mark.usefixtures("empty_blend")
def test_a_mesh_keeps_each_face_s_corners_and_part() -> None:
    gabled = next(f for s in SEEDS if 3 in (f := _grown(HOUSE, "house", 6.0, s)).sizes)
    mesh = buildings.raised("house", gabled, "nordic", None).data
    assert [len(p.vertices) for p in mesh.polygons] == gabled.sizes
    parts = [mesh.materials[p.material_index].name for p in mesh.polygons]
    assert parts == [f"building_{part.name.lower()}" for part in gabled.parts]


def _drawn(town: list[Footprint]) -> list[tuple[Footprint, np.random.Generator]]:
    streams = np.random.default_rng(3).spawn(len(town))
    return list(zip(town, streams, strict=True))


@pytest.mark.usefixtures("empty_blend")
def test_a_town_keeps_its_houses_when_only_some_are_in_view() -> None:
    """The one ahead is drawn the same, the one abeam plain."""
    town = [
        Footprint(HOUSE + at, 0.0, -2.0, 6.0, "house")
        for at in ([200.0, 0.0], [0.0, 200.0])
    ]
    scenario = variant()
    built = rigs.add_rigs(scenario)
    seen = rigs.views(scenario, "eo", built.cameras)
    whole, culled = (
        buildings.add_buildings("town", _drawn(town), "nordic", None, views).data
        for views in (None, seen)
    )

    def ahead(mesh: bpy.types.Mesh) -> np.ndarray:
        co = np.array([v.co for v in mesh.vertices])
        return co[co[:, 1] > 100.0]

    assert ahead(whole) == pytest.approx(ahead(culled))
    abeam = len(culled.vertices) - len(ahead(culled))
    # By hand: four walls and a top.
    assert abeam == 5 * 4


@pytest.mark.usefixtures("empty_blend")
def test_a_church_is_drawn_whole_where_only_its_tall_tower_shows() -> None:
    """Beside the frame of a camera that looks up, which widens with height."""
    at = np.array([-105.0, 100.0])
    belfry = BellTower(np.array([[2, 5], [10, 5], [10, 13], [2, 13]]) + at, 120.0)
    church = Footprint(SHED + at, 0.0, -2.0, 9.0, "church", (belfry,))
    scenario = variant(rig={"pitch_deg": 45.0})
    views = rigs.views(scenario, "eo", rigs.add_rigs(scenario).cameras)
    whole, culled = (
        buildings.add_buildings("town", _drawn([church]), "nordic", None, seen).data
        for seen in (None, views)
    )
    assert len(culled.vertices) == len(whole.vertices)


PALE, DARK = (0.7, 0.7, 0.7), (0.1, 0.1, 0.1)
PATCHES = ("pale", "dark", "shaded", "glazed")
PATCH_PX = 32


def _patches(worn: float) -> Faces:
    """A closed block, its front of four walls 4 m square facing -Y: one pale, one dark,
    a pale one under a slab, and a pale one that is nearly all window.
    """
    faces = Faces(worn=worn)
    looks = ((PALE, BLANK), (DARK, BLANK), (PALE, BLANK), (PALE, Facade(0.9, 0.9)))
    for i, (rgb, facade) in enumerate(looks):
        x = 4.0 * i
        corners = [(x, 0, 0), (x + 4, 0, 0), (x + 4, 0, 4), (x, 0, 4)]
        bays = [(0.0, 1.0), (1.0, 1.0), (1.0, 2.0), (0.0, 2.0)]
        faces.add(corners, Part.WALL, rgb, bays, facade)
    slab = [(8.0, 0, 4), (12.0, 0, 4), (12.0, -3, 4), (8.0, -3, 4)]
    faces.add(slab, Part.TRIM, PALE)
    behind = [(16, 3, 0), (0, 3, 0), (0, 3, 4), (16, 3, 4)]
    over = [(0, 0, 4), (16, 0, 4), (16, 3, 4), (0, 3, 4)]
    for face in (behind, over):
        faces.add(face, Part.TRIM, PALE)
    return faces


def _front(
    faces: Faces,
    warm: heat.Heat | None,
    size_m: tuple[float, float],
    out: Path,
    samples: int = 16,
) -> np.ndarray:
    """`faces` from the south under an even sky of 1, (H, W, 3), an eighth of a metre a
    pixel, from the origin up and east, its lowest row first.
    """
    buildings.raised("front", faces, "british", warm)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.world = bpy.data.worlds.new("sky")
    sc.world.node_tree.nodes["Background"].inputs["Color"].default_value = (1.0,) * 4
    wide_m, tall_m = size_m
    sc.render.resolution_x, sc.render.resolution_y = (
        round(8 * wide_m),
        round(8 * tall_m),
    )
    sc.render.image_settings.file_format = "OPEN_EXR"
    lens = bpy.data.cameras.new("lens")
    lens.type, lens.ortho_scale = "ORTHO", max(size_m)
    probe(lens, at=(wide_m / 2, -40.0, tall_m / 2), pitch_deg=90.0, samples=samples)
    sc.render.filepath = str(out / "a.exr")
    bpy.ops.render.render(write_still=True)
    return blend.read(out / "a.exr")[..., :3]


@pytest.fixture
def patch(tmp_path: Path, request: pytest.FixtureRequest) -> dict[str, float]:
    """How bright each of `PATCHES` is off its middle, under a dim even sky, with the
    sun behind the camera in LWIR.
    """
    bpy.ops.wm.read_factory_settings(use_empty=True)
    behind = {"sun_elevation_deg": 40.0, "sun_bearing_deg": 180.0}
    band, worn = request.param
    warm = heat.surroundings(variant(sky=behind)) if band == "ir" else None
    across = _front(_patches(worn), warm, (16.0, 4.0), tmp_path)[..., 0]
    patches = across.reshape(PATCH_PX, 4, PATCH_PX)[..., 18:26]
    seen = np.median(patches[10:22], axis=(0, 2)).tolist()
    ends = {"low": patches[26:30, 0], "high": patches[2:6, 0]}
    return dict(zip(PATCHES, seen, strict=True)) | {
        k: float(np.median(v)) for k, v in ends.items()
    }


@pytest.mark.render
@pytest.mark.parametrize("patch", [("ir", 0.0)], indirect=True)
def test_the_sun_warms_a_wall_by_its_colour_and_what_is_over_it(
    patch: dict[str, float],
) -> None:
    kelvin = {k: float(lwir.brightness_temperature(v)) for k, v in patch.items()}
    # Judgement: 0.3 K, well past what the render's grain moves a median.
    assert kelvin["dark"] > kelvin["pale"] + 0.3
    assert kelvin["shaded"] < kelvin["pale"] - 0.3
    assert kelvin["low"] == pytest.approx(kelvin["pale"], abs=0.1)
    assert kelvin["high"] == pytest.approx(kelvin["pale"], abs=0.1)
    assert kelvin["glazed"] < kelvin["pale"] - 0.3


@pytest.mark.render
@pytest.mark.parametrize("patch", [("eo", 0.0)], indirect=True)
def test_a_window_looks_darker_than_its_wall(patch: dict[str, float]) -> None:
    # By hand: fresh paint keeps its reflectance under a sky of 1.
    assert patch["pale"] == pytest.approx(PALE[0], abs=0.03)
    assert patch["dark"] < patch["pale"] / 3
    assert patch["glazed"] < patch["pale"] / 2


@pytest.mark.render
def test_the_tide_leaves_a_wall_dark_and_as_cold_as_the_water(tmp_path: Path) -> None:
    """A sunlit wall 8 m high, its high water halfway up."""
    seen = {}
    for band in ("eo", "ir"):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        sky = {"sun_elevation_deg": 40.0, "sun_bearing_deg": 180.0}
        around = heat.surroundings(variant(sky=sky))
        faces = Faces()
        corners = [(0, 0, 0), (8, 0, 0), (8, 0, 8), (0, 0, 8)]
        bays = [(0.0, -4.0), (8.0, -4.0), (8.0, 4.0), (0.0, 4.0)]
        faces.add(corners, Part.QUAY, (0.35, 0.35, 0.35), bays)
        warm = around if band == "ir" else None
        rows = np.median(_front(faces, warm, (8.0, 8.0), tmp_path)[..., 0], axis=1)
        seen[band] = rows[2:8].mean(), rows[-8:-2].mean()
    low, high = seen["eo"]
    assert low < high / 3
    low, high = (float(lwir.brightness_temperature(v)) for v in seen["ir"])
    eps = thermal.SEA_EMISSIVITY
    wet = eps * lwir.band_radiance(around.t_water_k) + (1.0 - eps)
    # Judgement: 0.1 K, as the render's grain moves a median by less.
    assert low == pytest.approx(float(lwir.brightness_temperature(wet)), abs=0.1)
    assert high > low + 3.0


@pytest.mark.render
def test_masonry_shows_its_blocks_and_warms_as_rock(tmp_path: Path) -> None:
    """Beside a wall of its town's bricks in the same paint, both in the sun."""
    spread, kelvin = {}, {}
    for part in (Part.MASONRY, Part.TRIM):
        for band in ("eo", "ir"):
            bpy.ops.wm.read_factory_settings(use_empty=True)
            sky = {"sun_elevation_deg": 40.0, "sun_bearing_deg": 180.0}
            around = heat.surroundings(variant(sky=sky))
            faces = Faces()
            corners = [(0, 0, 0), (8, 0, 0), (8, 0, 8), (0, 0, 8)]
            faces.add(corners, part, (0.35, 0.35, 0.35))
            warm = around if band == "ir" else None
            seen = _front(faces, warm, (8.0, 8.0), tmp_path, samples=128)[..., 0]
            if band == "eo":
                spread[part] = seen.std() / seen.mean()
            else:
                kelvin[part] = float(lwir.brightness_temperature(np.median(seen)))
    # Judgement: 1.3 times and 0.1 K, as the render's grain gives less.
    assert spread[Part.MASONRY] > 1.3 * spread[Part.TRIM]
    assert kelvin[Part.MASONRY] < kelvin[Part.TRIM] - 0.1


@pytest.mark.usefixtures("empty_blend")
def test_a_rolled_view_keeps_what_its_leaning_side_takes_in() -> None:
    """A tower that only its top brings into the frame."""
    scenario = variant()
    level = rigs.views(scenario, "eo", rigs.add_rigs(scenario).cameras)[0]
    rolled = level._replace(
        matrix=level.matrix @ Matrix.Rotation(math.radians(10.0), 4, "Z")
    )
    aside = 200.0 * math.tan(level.angle_x_rad / 2)
    feet = np.array([[-aside - 5.0, 200.0, 0.0], [aside + 5.0, 200.0, 0.0]])
    tops = feet + np.array([0.0, 0.0, 90.0])
    assert rigs.boxes_framed(level, feet, tops).sum() == 0
    beside = np.array([20.0, 0.0, 0.0])
    assert rigs.boxes_framed(level, feet - beside, tops + beside).all()
    assert rigs.boxes_framed(rolled, feet, tops).sum() == 1


@pytest.mark.render
@pytest.mark.parametrize("patch", [("eo", 1.0)], indirect=True)
def test_a_shabby_wall_is_stained(patch: dict[str, float]) -> None:
    assert patch["pale"] < PALE[0] - 0.1


@pytest.mark.render
@pytest.mark.parametrize("patch", [("ir", 1.0)], indirect=True)
def test_stains_warm_a_pale_wall(patch: dict[str, float]) -> None:
    """More than a clean one, which is cooler than a dark one by a lot."""
    kelvin = {k: float(lwir.brightness_temperature(v)) for k, v in patch.items()}
    # Judgement: a clean pale wall stays 7 K cooler than a dark one.
    assert kelvin["dark"] - kelvin["pale"] < 4.0


def test_only_the_ground_floor_stands_in_the_damp() -> None:
    """The storeys of a loft or a dormer count on from those below."""
    low = []
    for seed in SEEDS:
        faces = _grown(HOUSE, "house", 6.0, seed)
        bays = np.split(np.array(faces.bays), np.cumsum(faces.sizes)[:-1])
        for wall, part, bay in zip(
            np.split(np.array(faces.corners, float), np.cumsum(faces.sizes)[:-1]),
            faces.parts,
            bays,
            strict=True,
        ):
            if part is Part.WALL and wall[:, 2].min() > FLOOR_M:
                low.append(bay[:, 1].min())
    assert low
    assert min(low) >= 1.0


def test_each_building_is_as_shabby_as_its_own_draw() -> None:
    wear = [set(_grown(HOUSE, "house", 6.0, seed).wear) for seed in SEEDS]
    assert all(len(w) == 1 for w in wear)
    assert np.ptp([w.pop() for w in wear]) > 0.5


@pytest.mark.usefixtures("empty_blend")
def test_a_house_any_camera_sees_is_whole() -> None:
    scenario = variant()
    ahead = rigs.views(scenario, "eo", rigs.add_rigs(scenario).cameras)[0]
    astern = ahead._replace(matrix=Matrix.Rotation(math.pi, 4, "Z") @ ahead.matrix)
    town = [Footprint(HOUSE + np.array([0.0, 200.0]), 0.0, -2.0, 6.0, "house")]
    alone, both = (
        buildings.add_buildings("town", _drawn(town), "nordic", None, views).data
        for views in ([ahead], [astern, ahead])
    )
    assert len(both.vertices) == len(alone.vertices) > 5 * 4


@pytest.mark.usefixtures("empty_blend")
def test_a_fisheye_frames_what_stands_beside_it() -> None:
    scenario = variant()
    view = rigs.views(scenario, "eo", rigs.add_rigs(scenario).cameras)[0]
    camera = view.mount.camera
    lens = camera.lens.model_copy(update={"fisheye": (0.0, 0.0, 0.0, 0.0)})
    wide = camera.model_copy(update={"lens": lens})
    fisheye = view._replace(mount=view.mount._replace(camera=wide))
    abeam = np.array([[200.0, 0.0, 0.0]]), np.array([[210.0, 10.0, 9.0]])
    assert not rigs.boxes_framed(view, *abeam).any()
    assert rigs.boxes_framed(fisheye, *abeam).all()


@pytest.mark.render
@pytest.mark.usefixtures("empty_blend")
def test_moss_grows_on_tiles_and_thickest_by_the_gutter(tmp_path: Path) -> None:
    """A worn tiled roof, and one of sheets beside it."""
    faces = Faces(worn=1.0)
    for x, part in ((0, Part.ROOF), (40, Part.DECK)):
        slope = [(x, 0, 0), (x + 40, 0, 0), (x + 40, 6, 6), (x, 6, 6)]
        faces.add(slope, part, PALE)
    _, green, blue = np.moveaxis(_front(faces, None, (80.0, 6.0), tmp_path, 4), -1, 0)
    # Judgement: moss is this much greener than soot on a grey roof.
    tiled, sheet = np.split(green / blue > 1.25, 2, axis=1)
    assert tiled[:24].mean() > max(0.02, 2 * tiled[24:].mean())
    assert not sheet.any()


def _sunlit() -> heat.Heat:
    """With the sun behind `_front`'s camera."""
    return heat.surroundings(
        variant(sky={"sun_elevation_deg": 40.0, "sun_bearing_deg": 180.0})
    )


@pytest.mark.render
@pytest.mark.usefixtures("empty_blend")
def test_a_red_roof_runs_cooler_than_a_grey_one_as_dark(tmp_path: Path) -> None:
    warm = _sunlit()
    faces = Faces()
    # By hand: the grey has the red's luminance.
    for x, rgb in ((0, (0.34, 0.16, 0.1)), (8, (0.194, 0.194, 0.194))):
        slope = [(x, 0, 0), (x + 8, 0, 0), (x + 8, 6, 6), (x, 6, 6)]
        faces.add(slope, Part.ROOF, rgb)
    seen = _front(faces, warm, (16.0, 6.0), tmp_path)[8:-8, :, 0]
    red, grey = (
        float(lwir.brightness_temperature(np.median(half[:, 16:-16])))
        for half in np.split(seen, 2, axis=1)
    )
    # Judgement: a third less sun absorbed, in a scenario's wind.
    assert grey - red > 3.0


@pytest.mark.render
@pytest.mark.usefixtures("empty_blend")
def test_moss_is_cooler_than_the_slates_it_grows_on(tmp_path: Path) -> None:
    seen = []
    for warm in (None, _sunlit()):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        faces = Faces(worn=1.0)
        slope = [(0, 0, 0), (40, 0, 0), (40, 6, 6), (0, 6, 6)]
        faces.add(slope, Part.ROOF, (0.08, 0.08, 0.08))
        seen.append(_front(faces, warm, (40.0, 6.0), tmp_path)[2:20])
    colour, glow = seen
    green = colour[..., 1] / colour[..., 2]
    kelvin = lwir.brightness_temperature(glow[..., 0])
    # Judgement: moss this much greener than slate covers most of a pixel.
    assert np.median(kelvin[green < 1.1]) - np.median(kelvin[green > 1.4]) > 3.0


@pytest.mark.render
@pytest.mark.usefixtures("empty_blend")
def test_paint_peels_most_at_a_wall_s_foot_and_bricks_never(tmp_path: Path) -> None:
    """Two worn walls two storeys high, one of bricks and one painted pale."""
    faces = Faces(worn=1.0)
    for x, red in ((0, 0.3), (40, 0.1)):
        corners = [(x, 0, 0), (x + 40, 0, 0), (x + 40, 0, 6), (x, 0, 6)]
        bays = [(0.0, 0.0), (14.0, 0.0), (14.0, 2.0), (0.0, 2.0)]
        faces.add(corners, Part.WALL, (red, 0.08, 0.07), bays)
    blue = _front(faces, None, (80.0, 6.0), tmp_path, 4)[..., 2]
    # Judgement: between what algae leaves and what shows under paint. The sky shows
    # past the walls' edges.
    brick, paint = np.split(blue[2:-2, 2:-2] > 0.11, 2, axis=1)
    assert brick.mean() < 0.005
    assert paint[:12].mean() > max(0.02, 2 * paint[20:36].mean())


def _plain_front(part: Part, tmp_path: Path, worn: float = 1.0) -> np.ndarray:
    """(H, W, 3) a grey wall of `part`, 40 m wide, up from the sea."""
    faces = Faces(worn=worn)
    corners = [(0, 0, 0), (40, 0, 0), (40, 0, 8), (0, 0, 8)]
    faces.add(corners, part, (0.4, 0.4, 0.4))
    return _front(faces, None, (40.0, 8.0), tmp_path, 16)[1:-1, 2:-2]


@pytest.mark.render
@pytest.mark.usefixtures("empty_blend")
def test_worn_iron_rusts_and_grows_weed_where_the_sea_wets_it(tmp_path: Path) -> None:
    red, green, blue = np.moveaxis(_plain_front(Part.IRON, tmp_path), -1, 0)
    rusty, weedy = red > 1.1 * green, (green > 1.1 * blue) & (red < 1.1 * green)
    over_the_splash = slice(16, None)
    # Judgement: rust shows but leaves most of the paint.
    assert 0.1 < rusty[over_the_splash].mean() < 0.6
    assert weedy[:2].mean() > 0.6
    assert weedy[over_the_splash].mean() < 0.01


@pytest.mark.render
@pytest.mark.usefixtures("empty_blend")
@pytest.mark.parametrize("part", [Part.IRON, Part.TRIM])
def test_nothing_runs_down_a_wall_that_is_not_worn(part: Part, tmp_path: Path) -> None:
    grey = _plain_front(part, tmp_path, worn=0.0)
    # Judgement: 5 %, past the grain of 16 samples.
    assert (grey > 0.95 * np.median(grey)).mean() > 0.99


@pytest.mark.render
@pytest.mark.usefixtures("empty_blend")
def test_rain_streaks_masonry_down_not_across(tmp_path: Path) -> None:
    grey = _plain_front(Part.TRIM, tmp_path).mean(-1)
    down, across = (np.abs(np.diff(grey, axis=axis)).mean() for axis in (0, 1))
    # Judgement: a streak is a pixel or two wide, and steps by 4 % of the wall.
    assert across > 0.04 * grey.mean()
    assert across > 3 * down


@pytest.mark.render
@pytest.mark.usefixtures("empty_blend")
def test_each_tile_draws_its_own_moss(tmp_path: Path) -> None:
    """A worn roof whose tiles are 2.4 px wide."""
    faces = Faces(worn=1.0)
    faces.add([(0, 0, 0), (40, 0, 0), (40, 6, 6), (0, 6, 6)], Part.ROOF, PALE)
    _, green, blue = np.moveaxis(_front(faces, None, (40.0, 6.0), tmp_path, 4), -1, 0)
    mossy = (green / blue)[2:20]
    mossy = mossy - mossy.mean(axis=1, keepdims=True)
    alike = (mossy[:, 2:] * mossy[:, :-2]).mean() / (mossy * mossy).mean()
    # Judgement: a tile draws its own moss, where a smooth patch is alike a tile on.
    assert alike < 0.75
