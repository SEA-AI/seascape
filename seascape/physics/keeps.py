"""The shape of a medieval stone hall or tower: rubble walls, arched windows, a gabled
roof behind its parapet or between stepped gables.
"""

import math
from itertools import pairwise
from typing import Literal, NamedTuple

import numpy as np

from seascape.physics.buildings import (
    LOUVRE,
    OPENING,
    PROUD_M,
    STONE,
    Faces,
    Part,
    Rgb,
    capped,
    ring,
    shade,
)

type Rock = Literal["granite", "schist"]
type Sheet = Literal["slate", "copper"]

# Judgement: linear RGB of a wall's stones, by the look of photographs, and that every
# third is of the second kind.
ROCKS: dict[Rock, tuple[Rgb, Rgb]] = {
    "granite": ((0.16, 0.155, 0.145), (0.215, 0.2, 0.175)),
    "schist": ((0.235, 0.23, 0.215), (0.29, 0.265, 0.225)),
}
# Judgement: linear RGB of a roof, by the look of photographs: copper browns before it
# turns green.
VERDIGRIS: Rgb = (0.12, 0.27, 0.21)
SHEETS: dict[Sheet, Rgb] = {
    "slate": (0.1, 0.095, 0.085),
    "copper": (0.095, 0.05, 0.035),
}
# Judgement: the width of a copper roof's sheets, and their tints.
SHEET_M, SHEET_TINTS = 0.7, (0.88, 1.1)
# Judgement: how shabby, 0 to 1: bare stone, streaked by centuries of rain.
WORN = 0.7
# Judgement: copper chalks, but is worn too little for `IRON`'s rust to show.
COPPER_WORN = 0.3
# Judgement: a stone's height, its shortest and longest length, and how much darker and
# lighter than the wall's colour one may be.
COURSE_M, STONES_M, TINTS = 0.32, (0.3, 1.0), (0.78, 1.18)
# Its multiples' fractions spread evenly
# (https://en.wikipedia.org/wiki/Low-discrepancy_sequence#Additive_recurrence).
GOLDEN = (math.sqrt(5.0) - 1.0) / 2.0
# Judgement: how thick the walls are, how high a parapet stands over the walk behind
# it, how deep its gaps are, and the length of a block and of a gap.
WALL_M, PARAPET_M, GAP_DEEP_M, BLOCK_M, GAP_M = 1.0, 1.6, 0.6, 1.7, 0.35
# Judgement: a man walks between the parapet and the roof.
WALK_M = 0.6
# Judgement: how wide a step of a gable is, and how far over the roof it stands.
STEP_M, OVER_ROOF_M = 1.1, 0.9
# Judgement: the pale stones round a window, and the post up a wide one's middle, and
# what share of the window's height it leaves under the arch.
FRAME_M, POST_M, POSTED_M, OVER_POST = 0.22, 0.16, 1.1, 0.07
# Judgement: a course of stones that stands out, its height and depth.
LEDGE_M = 0.25, 0.12
# Judgement: an arch's rise, round and pointed, in half widths of its window, and its
# shape: shares of the half width and of the rise.
RISES = (1.0, 1.5)
ROUND_ARCH = ((1.0, 0.0), (0.87, 0.5), (0.5, 0.87), (0.0, 1.0))
POINTED_ARCH = ((1.0, 0.0), (0.88, 0.4), (0.55, 0.75), (0.0, 1.0))
# Judgement: enough to shade round.
TURRET_SIDES = 16
# Judgement: an onion dome, up into its spire: shares of its foot's width and height.
ONION = (
    (0.75, 0.0),
    (1.1, 0.07),
    (1.3, 0.15),
    (1.2, 0.23),
    (0.8, 0.32),
    (0.35, 0.42),
    (0.12, 0.52),
    (0.04, 1.0),
)


class Row(NamedTuple):
    """Windows in a row, their sills `sill_m` over the foot: `front` of them on the
    front and on the back, `side` on each end.
    """

    sill_m: float
    wide_m: float
    tall_m: float
    front: int
    side: int = 0


class Turret(NamedTuple):
    """A round turret on the walk, `wide_m` wide. Its centre is `right_m` right
    of the middle, seen from the front, its walls end `wall_m` over the foot and its
    onion dome at `tip_m`.
    """

    right_m: float
    wide_m: float
    wall_m: float
    tip_m: float


class Keep(NamedTuple):
    """A stone building `long_m` along its front and `deep_m` across, heights over its
    foot.

    A parapet ends its walls at `wall_m`. Its roof runs along the front up to
    `ridge_m`, between gables: `stepped` ones that rise from its end walls, over
    windows with pointed arches, or ones that stand in behind the parapet, over round
    arches. A course of stones stands out at each of `ledges_m`.
    """

    long_m: float
    deep_m: float
    wall_m: float
    ridge_m: float
    rock: Rock
    roof: Sheet
    rows: tuple[Row, ...] = ()
    ledges_m: tuple[float, ...] = ()
    stepped: bool = False
    turret: Turret | None = None


def grown(keep: Keep) -> Faces:
    """`keep` about the middle of its foot, its front to +Y."""
    faces = Faces(worn=WORN)
    x_m, y_m = keep.long_m / 2, keep.deep_m / 2
    in_m = x_m - WALL_M
    corners = np.array([(x_m, y_m), (-x_m, y_m), (-x_m, -y_m), (x_m, -y_m)])
    walk_m = keep.wall_m - PARAPET_M
    for i in range(4):
        a, b = corners[i], corners[(i + 1) % 4]
        _stones(faces, keep.rock, a, b, 0.0, walk_m)
        for row in keep.rows:
            _windows(faces, keep, a, b, row, row.side if i % 2 else row.front)
    for up_m in keep.ledges_m:
        tall_m, out_m = LEDGE_M
        plan = corners + out_m * np.sign(corners)
        faces.box(plan, up_m, up_m + tall_m, STONE)
        faces.add([(*p, up_m) for p in plan[::-1]], Part.TRIM, STONE)
    faces.add([(*p, walk_m) for p in corners], Part.DECK, STONE)
    for side in (1, -1):
        front = np.array([(x_m, y_m), (-x_m, y_m)]) * side
        _wall(faces, keep.rock, *front, walk_m, _notched(keep.long_m, keep.wall_m))
        end = np.array([(-x_m, y_m - WALL_M), (-x_m, WALL_M - y_m)]) * side
        inner_m = keep.deep_m - 2 * WALL_M
        tops = _steps(keep, inner_m) if keep.stepped else _notched(inner_m, keep.wall_m)
        _wall(faces, keep.rock, *end, walk_m, tops)
    _roof(faces, keep, in_m, walk_m)
    if keep.turret:
        _turret(faces, keep, keep.turret, walk_m)
    return faces


def _notched(long_m: float, top_m: float) -> list[tuple[float, float]]:
    """A parapet's (length, height over the foot) pieces, a block at either end."""
    gaps = max(round((long_m - BLOCK_M) / (BLOCK_M + GAP_M)), 1)
    block_m = (long_m - gaps * GAP_M) / (gaps + 1)
    pieces = [(block_m, top_m), (GAP_M, top_m - GAP_DEEP_M)] * gaps
    return [*pieces, (block_m, top_m)]


def _steps(keep: Keep, long_m: float) -> list[tuple[float, float]]:
    """A gable's (length, height) pieces, which step up and down again, each over the
    roof behind it.
    """
    each_side = max(round((long_m / STEP_M - 1) / 2), 1)
    step_m = long_m / (2 * each_side + 1)
    walk_m = keep.wall_m - PARAPET_M
    slope = (keep.ridge_m - walk_m) / _eaves_m(keep)
    inner_edges_m = np.maximum(long_m / 2 - step_m * np.arange(1, each_side + 2), 0.0)
    ups_m = np.maximum(keep.ridge_m - slope * inner_edges_m + OVER_ROOF_M, keep.wall_m)
    rising = [(step_m, float(up_m)) for up_m in ups_m]
    return [*rising, *rising[-2::-1]]


def side_top_m(keep: Keep, aside_m: float) -> float:
    """How high an end wall is sure to stand `aside_m` from its middle."""
    if not keep.stepped:
        return keep.wall_m - PARAPET_M
    inner_m = keep.deep_m - 2 * WALL_M
    from_m = inner_m / 2 - aside_m
    for long_m, up_m in _steps(keep, inner_m):
        if 0.0 <= from_m <= long_m:
            return up_m
        from_m -= long_m
    return keep.wall_m - PARAPET_M


def _eaves_m(keep: Keep) -> float:
    """How far the roof's feet are from its ridge."""
    return keep.deep_m / 2 - WALL_M - WALK_M


def _wall(
    faces: Faces,
    rock: Rock,
    a: np.ndarray,
    b: np.ndarray,
    low_m: float,
    tops: list[tuple[float, float]],
) -> None:
    """A wall `WALL_M` thick with its outside from `a` to `b`, (2,), its top in pieces
    of (length, height).
    """
    along = (b - a) / math.dist(a, b)
    inward = WALL_M * np.array([-along[1], along[0]])
    at, before_m = a, low_m
    for i, (long_m, high_m) in enumerate(tops):
        on = at + long_m * along
        after_m = tops[i + 1][1] if i + 1 < len(tops) else low_m
        _stones(faces, rock, at, on, low_m, high_m)
        _stones(faces, rock, on + inward, at + inward, low_m, high_m)
        plan = (at, on, on + inward, at + inward)
        faces.add([(*p, high_m) for p in plan], Part.TRIM, STONE)
        if high_m > before_m:
            _stones(faces, rock, at + inward, at, before_m, high_m)
        if high_m > after_m:
            _stones(faces, rock, on, on + inward, after_m, high_m)
        at, before_m = on, high_m


def _stones(
    faces: Faces,
    rock: Rock,
    a: np.ndarray,
    b: np.ndarray,
    low_m: float,
    high_m: float,
) -> None:
    """A rubble face from `a` to `b`, (2,), each stone a size and a tint of its
    own, where `Part.MASONRY` would draw a fort's even blocks.
    """
    long_m = math.dist(a, b)
    along = (b - a) / long_m
    count = max(round((high_m - low_m) / COURSE_M), 1)
    # Judgement: no two courses are laid as high.
    uneven = 0.6 + 0.8 * (np.arange(count) * GOLDEN % 1.0)
    share = np.r_[0.0, np.cumsum(uneven)] / uneven.sum()
    courses = low_m + share * (high_m - low_m)
    (short_m, most_m), (dark, light) = STONES_M, TINTS
    laid = len(faces.sizes)
    for low, high in pairwise(courses.tolist()):
        start_m = 0.0
        while start_m < long_m:
            laid += 1
            even, other = laid * GOLDEN % 1.0, laid * laid * GOLDEN % 1.0
            stop_m = start_m + short_m + other * (most_m - short_m)
            if long_m - stop_m < short_m:
                stop_m = long_m
            p, q = a + start_m * along, a + stop_m * along
            rgb = shade(ROCKS[rock][laid % 3 == 0], dark + even * (light - dark))
            face = [(*p, low), (*q, low), (*q, high), (*p, high)]
            faces.add(face, Part.TRIM, rgb)
            start_m = stop_m


def _windows(
    faces: Faces, keep: Keep, a: np.ndarray, b: np.ndarray, row: Row, count: int
) -> None:
    """`count` windows spread evenly along the wall from `a` to `b`, (2,)."""
    along = (b - a) / math.dist(a, b)
    out = np.array([along[1], -along[0]])
    pale = shade(ROCKS[keep.rock][1], TINTS[1])
    half_m = row.wide_m / 2
    wide = row.wide_m > POSTED_M
    for i in range(count):
        middle = a + (i + 0.5) / count * (b - a)
        low_m, high_m = row.sill_m, row.sill_m + row.tall_m
        span_m = (low_m - FRAME_M, high_m + FRAME_M)
        frame, _ = _arch(keep, middle + PROUD_M * out, along, half_m + FRAME_M, span_m)
        faces.add(frame, Part.TRIM, pale)
        panes = [(0.0, half_m, high_m)]
        if wide and keep.stepped:
            # Judgement: two lancets end under the head of the arch over both.
            lancet_m, top_m = (half_m - POST_M / 2) / 2, high_m - 0.6 * half_m
            aside_m = lancet_m + POST_M / 2
            panes = [(s * aside_m, lancet_m, top_m) for s in (-1, 1)]
        for aside_m, pane_m, top_m in panes:
            foot = middle + aside_m * along + 2 * PROUD_M * out
            pane, bays = _arch(keep, foot, along, pane_m, (low_m, top_m))
            faces.add(pane, Part.WALL, LOUVRE, bays, OPENING)
        if wide and not keep.stepped:
            foot = middle + 3 * PROUD_M * out
            p, q = foot - POST_M / 2 * along, foot + POST_M / 2 * along
            top_m = high_m - OVER_POST * row.tall_m
            post = [(*p, low_m), (*q, low_m), (*q, top_m), (*p, top_m)]
            faces.add(post, Part.TRIM, pale)


def _arch(
    keep: Keep,
    foot: np.ndarray,
    along: np.ndarray,
    half_m: float,
    span_m: tuple[float, float],
) -> tuple[list[tuple[float, ...]], list[tuple[float, float]]]:
    """The corners of an arch between two heights, twice `half_m` wide over the middle
    of its `foot`, (2,), and each one's share of its width and height.
    """
    tall_m = span_m[1] - span_m[0]
    rise = RISES[keep.stepped] * half_m / tall_m
    curve = POINTED_ARCH if keep.stepped else ROUND_ARCH
    right = [(1.0, 0.0), *((x, 1 - rise * (1 - z)) for x, z in curve)]
    shape = right + [(-x, z) for x, z in right[-2::-1]]
    corners: list[tuple[float, ...]] = [
        (*(foot + x * half_m * along).tolist(), span_m[0] + z * tall_m)
        for x, z in shape
    ]
    return corners, [((x + 1) / 2, z) for x, z in shape]


def _roof(faces: Faces, keep: Keep, x_m: float, walk_m: float) -> None:
    """Two slopes from just inside the parapet, and their gables where not stepped."""
    y_m = _eaves_m(keep)
    if not keep.stepped:
        x_m -= WALK_M
    rgb, (dark, light) = SHEETS[keep.roof], SHEET_TINTS
    slates = keep.roof == "slate"
    faces.worn = WORN if slates else COPPER_WORN
    edges = np.linspace(x_m, -x_m, 2 if slates else round(2 * x_m / SHEET_M) + 1)
    for s in (1, -1):
        for i, (a, b) in enumerate(pairwise((s * edges).tolist())):
            sheet = [(a, s * y_m, walk_m), (b, s * y_m, walk_m)]
            sheet += [(b, 0.0, keep.ridge_m), (a, 0.0, keep.ridge_m)]
            tint = 1.0 if slates else dark + i * GOLDEN % 1.0 * (light - dark)
            faces.add(sheet, Part.ROOF if slates else Part.IRON, shade(rgb, tint))
    faces.worn = WORN
    for s in () if keep.stepped else (1, -1):
        gable = [(s * x_m, -s * y_m, walk_m), (s * x_m, s * y_m, walk_m)]
        faces.add(
            [*gable, (s * x_m, 0.0, keep.ridge_m)], Part.TRIM, ROCKS[keep.rock][0]
        )


def _turret(faces: Faces, keep: Keep, turret: Turret, walk_m: float) -> None:
    y_m = keep.deep_m / 2 - WALL_M - turret.wide_m / 2
    plan = ring(TURRET_SIDES, turret.wide_m) + np.array([-turret.right_m, y_m])
    faces.box(plan, walk_m, turret.wall_m, ROCKS[keep.rock][1])
    faces.worn = COPPER_WORN
    span_m = (turret.wall_m, turret.tip_m)
    capped(faces, plan, span_m, ONION, Part.IRON, VERDIGRIS)
