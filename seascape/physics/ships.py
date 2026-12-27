"""The shape of a square-rigged ship moored for good: hull, masts, yards, funnels."""

import math
from itertools import pairwise
from typing import NamedTuple

import numpy as np

from seascape.physics.buildings import WHITE, Facade, Faces, Part, Rgb, ring

# Judgement: linear RGB of fresh paint and tarred rope, by the look of photographs.
BLACK: Rgb = (0.022, 0.022, 0.025)
RED: Rgb = (0.24, 0.035, 0.03)
BUFF: Rgb = (0.5, 0.23, 0.07)
FADED: Rgb = (0.5, 0.3, 0.18)
TARRED: Rgb = (0.03, 0.027, 0.025)
GREY: Rgb = (0.16, 0.16, 0.17)
GILT: Rgb = (0.45, 0.28, 0.06)
RUST: Rgb = (0.09, 0.05, 0.035)
ENSIGN: Rgb = (0.3, 0.015, 0.025)
NAVY: Rgb = (0.01, 0.015, 0.08)
# Judgement: how shabby, 0 to 1: a museum paints it, but not every year.
WORN = 0.5
# Judgement: what wears less by its paint: gilt and spars are touched up first, and
# rope and cloth don't rust.
WEARS = {GILT: 0.25, BUFF: 0.25, FADED: 0.25, TARRED: 0.0, NAVY: 0.0, ENSIGN: 0.0}
# Judgement: how far under water the hull goes on, deeper than a harbour's waves.
UNDER_M = 1.5
# Judgement: the red paint over the water, the white line on it, and the white rail.
BOOT_M, LINE_M, RAIL_M = 2.3, 0.2, 0.6
# Judgement: half the hull's width, in shares of it, by how far forward of its middle,
# in shares of half its length: a round stern and a fine bow.
PLAN = (
    (-1.0, 0.0),
    (-0.995, 0.5),
    (-0.98, 0.65),
    (-0.93, 0.73),
    (-0.86, 0.79),
    (-0.75, 0.88),
    (-0.6, 0.96),
    (-0.4, 1.0),
    (0.35, 1.0),
    (0.6, 0.86),
    (0.78, 0.6),
    (0.92, 0.27),
    (1.0, 0.0),
)
# Judgement: the waterline's ends, in shares of half the length, under the overhang of
# stern and bow, and the powers of the plan's widths it has aft and forward.
AFLOAT, FINER = (-0.9, 0.86), (4.0, 1.35)
# Judgement: the gallery round a stern: how far along each side it reaches, how far it
# and its mouldings stand off the hull, its windows, and the gilt between two of them.
GALLERY_M, GALLERY_OFF_M, MOULDING_OFF_M = 6.0, 0.3, 0.55
GALLERY_WINDOWS, GILT_M = 17, 0.16
# Judgement: its lowest and highest edge, its windows' and its white mouldings', in
# shares of the rail's height.
GALLERY, PANES = (0.44, 0.81), (0.56, 0.705)
MOULDINGS = ((0.44, 0.463), (0.517, 0.54), (0.715, 0.738), (0.787, 0.81))
# Judgement: a gun port's length and height, and its frame's width.
PORT_M, FRAME_M = (0.75, 1.5), 0.16
# Judgement: the ledges that spread the shrouds: how far under the rail, how far off the
# hull, and how thick.
LEDGE_DOWN_M, LEDGE_OFF_M, LEDGE_M = 1.9, 0.5, 0.15
# Judgement: a davit's foot under the rail, and its head over it, off the hull and aft.
DAVIT_DOWN_M, DAVIT_M, DAVIT_WIDE_M = 1.9, (4.3, 2.4, 2.6), 0.38
# Judgement: the steps up a side, and how far apart they are.
STEP_M, STEP_EVERY_M = (1.3, 0.12), 0.42
# Judgement: a chain's links: their length and width, and how thick their iron is; and
# how far it sags from a straight line.
LINK_M, LINK_THICK_M, SAG_M = (0.56, 0.32), 0.09, 0.35
# Judgement: a gaff leaves its mast this far under the platform.
GAFF_DOWN_M = 4.0
# Judgement: an ensign's length and height, and its staff's.
ENSIGN_M, STAFF_M = (4.2, 2.2), 6.0
# Judgement: spars are drawn with 12 sides, which shade round, links with 6 and ropes
# with 3.
SPAR_SIDES, LINK_SIDES, ROPE_SIDES = 12, 6, 3
# Judgement: the thickness of a shroud and of a stay.
SHROUD_M, STAY_M = 0.05, 0.035
# Judgement: the rungs across the shrouds, and how far apart they are.
RATLINE_M, RATLINE_EVERY_M = 0.012, 0.4
# Judgement: how much of a lower mast's width a topmast and a topgallant mast have.
TOPMAST, TOPGALLANT = 0.6, 0.35
# Judgement: a spar's thin end, in shares of its thick one.
TAPER = 0.75
# Judgement: a mast's platforms, at the lower mast's head and the topmast's, in its
# widths across; how deep they are for that, and how thick.
PLATFORMS, PLATFORM_DEEP, PLATFORM_M = (4.4, 1.8), 0.7, 0.3
# Judgement: how far aft of a mast the ropes down its sides land on the rail, in shares
# of its height: the shrouds, and the backstays from the topmast's head and the truck.
SHROUDS = tuple(np.linspace(-0.035, 0.13, 9).tolist())
BACKSTAYS = (0.15, 0.18)
# Judgement: the highest ropes meet a mast this far under its truck.
UNDER_TRUCK_M = 2.0
# Judgement: a bowsprit's foot, in shares of the hull's length forward of its middle;
# where its thick part ends and its thin one starts, and where the foremast's stays
# land, in shares of its own length.
SPRIT_FOOT, SPRIT_PARTS, SPRIT_STAYS = 0.4, (0.55, 0.45), (0.5, 0.8, 1.0)


class Yard(NamedTuple):
    """A spar across a mast, `up_m` over the water."""

    up_m: float
    long_m: float


class Mast(NamedTuple):
    """A mast in three lengths, its heights over the water.

    It stands `at_m` forward of the hull's middle, `wide_m` thick. The lower mast ends
    at `cap_m`, a little over the platform at `top_m`, the topmast at `trees_m` and the
    topgallant mast at `truck_m`. A gaff of `gaff_m` points up and aft from under the
    platform. Its paint is `faded` or fresh.
    """

    at_m: float
    wide_m: float
    top_m: float
    cap_m: float
    trees_m: float
    truck_m: float
    yards: tuple[Yard, ...]
    gaff_m: float = 0.0
    faded: bool = False


class Funnel(NamedTuple):
    """A round funnel `at_m` forward of the hull's middle, its top `up_m` over the
    water.
    """

    at_m: float
    wide_m: float
    up_m: float
    faded: bool = False


class Ports(NamedTuple):
    """`count` gun ports down each side, their middles from `aft_m` to `fore_m` forward
    of the hull's middle and `up_m` over the water.
    """

    aft_m: float
    fore_m: float
    count: int
    up_m: float


class Ship(NamedTuple):
    """A ship from her waterline up: `long_m` over all, her rail `rail_m` over the
    water, her masts leaning aft by `rake_deg`, and a bowsprit reaching `sprit_m` past
    the hull and up to `sprit_up_m`. On each side a davit hangs out at each of
    `davits_m`, and steps climb at `steps_m`. Cowls that catch air for below stand on
    her deck at `cowls_m`. All three are measured forward from her middle.
    """

    long_m: float
    beam_m: float
    rail_m: float
    rake_deg: float
    sprit_m: float
    sprit_up_m: float
    masts: tuple[Mast, ...]
    funnels: tuple[Funnel, ...] = ()
    ports: Ports | None = None
    davits_m: tuple[float, ...] = ()
    cowls_m: tuple[float, ...] = ()
    steps_m: float | None = None


def grown(ship: Ship) -> Faces:
    """`ship` about her middle, her waterline at 0 and her bow to +Y."""
    faces = Faces()
    _hull(faces, ship)
    _gallery(faces, ship)
    _moorings(faces, ship)
    _sides(faces, ship)
    for at_m in ship.cowls_m:
        _cowl(faces, np.array([0.0, at_m, ship.rail_m]))
    _ensign(faces, ship)
    _figurehead(faces, ship)
    for funnel in ship.funnels:
        _funnel(faces, funnel, ship.rail_m)
    for mast in ship.masts:
        _mast(faces, ship, mast)
    _stays(faces, ship)
    faces.wear = [WEARS.get(rgb, WORN) for rgb in faces.colours]
    return faces


def ends_m(ship: Ship, up_m: float) -> tuple[float, float]:
    """How far her stern and her stem reach forward of her middle at a height."""
    along_m = _ring(ship, up_m / ship.rail_m)[:, 1]
    return float(along_m.min()), float(along_m.max())


def _ring(ship: Ship, share: float) -> np.ndarray:
    """(N, 2) her plan at a share of the way up from the water to the rail."""
    along, wide = np.array(PLAN).T
    middle, half = sum(AFLOAT) / 2, (AFLOAT[1] - AFLOAT[0]) / 2
    # Judgement: bow and stern reach out faster the higher they are, the stern no
    # further than her gallery.
    out = np.where(along < 0.0, min(share / GALLERY[1], 1.0), share) ** 1.5
    y_m = ship.long_m / 2 * (out * along + (1 - out) * (middle + half * along))
    # Judgement: her stern is as wide as her rail from the gallery up, and tucks in
    # under it; her bow widens evenly all the way.
    under = 1.0 - min(share / GALLERY[0], 1.0) ** 2
    finer = np.where(along < 0.0, (FINER[0] - 1) * under, (FINER[1] - 1) * (1 - share))
    x_m = ship.beam_m / 2 * wide ** (1.0 + finer)
    right, left = np.c_[x_m, y_m], np.c_[-x_m, y_m]
    return np.concatenate([right, left[-2:0:-1]])


def _hull(faces: Faces, ship: Ship) -> None:
    boot, line = BOOT_M / ship.rail_m, (BOOT_M + LINE_M) / ship.rail_m
    white = 1.0 - RAIL_M / ship.rail_m
    levels = [(0.0, RED), (boot, RED), (line, WHITE)]
    levels += [(share, BLACK) for share in np.linspace(line, white, 12)[1:]]
    low = _ring(ship, 0.0), -UNDER_M
    for share, rgb in levels:
        high = _ring(ship, share), share * ship.rail_m
        faces.band(low, high, Part.IRON, rgb)
        low = high
    (a, za), b, zb = low, _ring(ship, 1.0), ship.rail_m
    n, stern = len(a), (GALLERY_M + 1.0 - ship.long_m / 2)
    for i in range(n):
        k = (i + 1) % n
        rgb = BLACK if max(b[i, 1], b[k, 1]) < stern else WHITE
        faces.add([(*a[i], za), (*a[k], za), (*b[k], zb), (*b[i], zb)], Part.IRON, rgb)
    faces.add([(*p, zb) for p in b], Part.DECK, WHITE)


def _stern(ship: Ship, share: float, off_m: float) -> np.ndarray:
    """(N, 2) evenly round the stern, anticlockwise, `off_m` off the hull."""
    hull = _ring(ship, share)
    right = hull[: len(PLAN)]
    end_m = GALLERY_M - ship.long_m / 2
    side = right[right[:, 1] < end_m]
    x_m = float(np.interp(end_m, right[:, 1], right[:, 0]))
    side = np.vstack([side, [x_m, end_m]])
    path = np.vstack([side[:0:-1] * [-1.0, 1.0], side])
    along_m = np.r_[0.0, np.cumsum(np.hypot(*np.diff(path, axis=0).T))]
    at_m = np.linspace(0.0, along_m[-1], GALLERY_WINDOWS + 1)
    even = np.c_[[np.interp(at_m, along_m, axis) for axis in path.T]].T
    ahead = np.gradient(even, axis=0)
    ahead /= np.linalg.norm(ahead, axis=1)[:, None]
    return even + off_m * np.c_[ahead[:, 1], -ahead[:, 0]]


def _wrapped(
    faces: Faces, ship: Ship, span: tuple[float, float], off_m: float, rgb: Rgb
) -> None:
    """A band round the stern between two shares of the rail's height."""
    (low_in, high_in), (low, high) = (
        [
            np.c_[plan, np.full(len(plan), share * ship.rail_m)]
            for share in span
            for plan in [_stern(ship, share, off)]
        ]
        for off in (0.0, off_m)
    )
    for i in range(GALLERY_WINDOWS):
        k = i + 1
        faces.add([low[i], low[k], high[k], high[i]], Part.IRON, rgb)
        faces.add([high[i], high[k], high_in[k], high_in[i]], Part.IRON, rgb)
        faces.add([low[k], low[i], low_in[i], low_in[k]], Part.IRON, rgb)
    faces.add([low_in[0], low[0], high[0], high_in[0]], Part.IRON, rgb)
    faces.add([low[-1], low_in[-1], high_in[-1], high[-1]], Part.IRON, rgb)


def _gallery(faces: Faces, ship: Ship) -> None:
    """Windows round her stern, gilt between them, under and over white mouldings."""
    for span in ((GALLERY[0], PANES[0]), (PANES[1], GALLERY[1])):
        _wrapped(faces, ship, span, GALLERY_OFF_M, BLACK)
    for span in MOULDINGS:
        _wrapped(faces, ship, span, MOULDING_OFF_M, WHITE)
    # Judgement: a dark pane that fills its frame.
    glazed = Facade(width=0.9, height=0.9, seed=0.9)
    low, high = (_stern(ship, share, GALLERY_OFF_M) for share in PANES)
    z0, z1 = (share * ship.rail_m for share in PANES)
    for a, b, c, d in zip(low, low[1:], high[1:], high, strict=False):
        edge = GILT_M / math.dist(a, b)
        for start, stop in ((0.0, edge), (edge, 1.0)):
            foot, head = b - a, c - d
            corners = [(*(a + start * foot), z0), (*(a + stop * foot), z0)]
            corners += [(*(d + stop * head), z1), (*(d + start * head), z1)]
            if start == 0.0:
                faces.add(corners, Part.IRON, GILT)
            else:
                bays = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
                faces.add(corners, Part.WALL, BLACK, bays, glazed)


def _moorings(faces: Faces, ship: Ship) -> None:
    """Her rudder, and the four chains that hold her stern."""
    aft_m = AFLOAT[0] * ship.long_m / 2
    # Judgement: a rudder 2.6 m long and half a metre thick, up to the counter.
    blade = np.array([[-0.25, -2.6], [0.25, -2.6], [0.25, 0.3], [-0.25, 0.3]])
    top_m = GALLERY[0] * ship.rail_m
    plan = blade + np.array([0.0, aft_m])
    faces.band((plan, -UNDER_M), (plan, top_m), Part.IRON, RED)
    faces.add([(*p, top_m) for p in plan], Part.IRON, RED)
    # Judgement: a chain falls by twice what it reaches aft.
    round_m = _stern(ship, GALLERY[0], 0.0)
    for i in (4, 7, 10, 13):
        high = np.array([*round_m[i], top_m])
        fall_m = top_m + UNDER_M - LINK_M[0]
        low = high - np.array([-0.3 * high[0], fall_m / 2, fall_m])
        _chain(faces, high, low)


def _chain(faces: Faces, high: np.ndarray, low: np.ndarray) -> None:
    """Links from `high` to `low`, each turned a quarter from the one before."""
    long_m, wide_m = LINK_M
    pitch_m = long_m - 2 * LINK_THICK_M
    share = np.linspace(0.0, 1.0, round(math.dist(high, low) / pitch_m) + 1)[:, None]
    path = high + share * (low - high)
    path[:, 2] -= 4 * SAG_M * (share * (1 - share))[:, 0]
    # Judgement: a link's iron runs round six corners, its ends half as wide.
    bend = np.array([(-1, 0.5), (-0.5, 1), (0.5, 1), (1, 0.5), (1, -0.5), (0.5, -1)])
    bend = np.vstack([bend, [(-0.5, -1), (-1, -0.5)]])
    bend *= (np.array([long_m, wide_m]) - LINK_THICK_M) / 2
    for i, (a, b) in enumerate(pairwise(path)):
        along = (b - a) / math.dist(a, b)
        across = np.cross(along, [1.0, 0.0, 0.0])
        across /= np.linalg.norm(across)
        if i % 2:
            across = np.cross(along, across)
        corners = (a + b) / 2 + bend @ np.array([along, across])
        for p, q in zip(corners, np.roll(corners, -1, axis=0), strict=True):
            _spar(faces, p, q, LINK_THICK_M, LINK_THICK_M, RUST, LINK_SIDES)


def _beside(ship: Ship, side: float, y_m: float, up_m: float) -> np.ndarray:
    """(3,) on the hull's `side`, 1 for starboard, at a height."""
    hull = _ring(ship, up_m / ship.rail_m)[: len(PLAN)]
    return np.array([side * np.interp(y_m, hull[:, 1], hull[:, 0]), y_m, up_m])


def _on_side(
    faces: Faces,
    ship: Ship,
    side: float,
    middle: tuple[float, float],
    size_m: tuple[float, float],
    off_m: float,
    rgb: Rgb,
) -> None:
    """A slab on the hull about `middle`, (forward, up), `size_m` long and high."""
    (y_m, up_m), (long_m, tall_m) = middle, size_m
    foot, head = [], []
    for along, up in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        at = (y_m + along * long_m / 2, up_m + up * tall_m / 2)
        foot.append(_beside(ship, side, *at))
        head.append(foot[-1] + np.array([side * off_m, 0.0, 0.0]))
    if side < 0.0:
        foot, head = foot[::-1], head[::-1]
    faces.add(head, Part.IRON, rgb)
    for i in range(4):
        k = (i + 1) % 4
        faces.add([foot[i], foot[k], head[k], head[i]], Part.IRON, rgb)


def _sides(faces: Faces, ship: Ship) -> None:
    """What stands off her sides: ports, ledges under the shrouds, davits and steps."""
    long_m, tall_m = PORT_M
    ports: list[tuple[float, float]] = []
    if ship.ports is not None:
        aft_m, fore_m, count, up_m = ship.ports
        ports = [(y_m, up_m) for y_m in np.linspace(aft_m, fore_m, count).tolist()]
    shrouded_m = [
        [mast.at_m - aft * mast.truck_m for aft in (SHROUDS[-1], SHROUDS[0])]
        for mast in ship.masts
    ]
    ledge_m = ship.rail_m - LEDGE_DOWN_M
    for side in (-1.0, 1.0):
        for middle in ports:
            frame = (long_m + 2 * FRAME_M, tall_m + 2 * FRAME_M)
            _on_side(faces, ship, side, middle, frame, 0.06, GREY)
            _on_side(faces, ship, side, middle, PORT_M, 0.1, BLACK)
        for aft_m, fore_m in shrouded_m:
            middle, size_m = ((aft_m + fore_m) / 2, ledge_m), (fore_m - aft_m, LEDGE_M)
            _on_side(faces, ship, side, middle, size_m, LEDGE_OFF_M, BLACK)
        for y_m in ship.davits_m:
            foot = _beside(ship, side, y_m, ship.rail_m - DAVIT_DOWN_M)
            up_m, out_m, aft_m = DAVIT_M
            head = np.array([foot[0] + side * out_m, y_m - aft_m, ship.rail_m + up_m])
            _spar(faces, foot, head, DAVIT_WIDE_M, TAPER * DAVIT_WIDE_M, BLACK)
        if ship.steps_m is not None:
            for up_m in np.arange(BOOT_M + 0.6, ship.rail_m - 1.0, STEP_EVERY_M):
                at = (ship.steps_m, float(up_m))
                _on_side(faces, ship, side, at, STEP_M, 0.25, GREY)


def _cowl(faces: Faces, foot: np.ndarray) -> None:
    """A pipe out of the deck, its wide mouth turned forward."""
    # Judgement: a man and a half high and as wide as an arm is long.
    neck, mouth = (foot + np.array([0.0, *to]) for to in ((0.0, 1.9), (0.55, 2.3)))
    _spar(faces, foot, neck, 0.7, 0.7, BUFF)
    _spar(faces, neck - [0.0, 0.2, 0.15], mouth, 0.8, 1.4, BUFF)
    _spar(faces, mouth, mouth + 0.02 * (mouth - neck), 1.25, 1.25, WHITE)


def _figurehead(faces: Faces, ship: Ship) -> None:
    """A white figure that leans out under the bowsprit, its scrolls run back gilt."""
    # Judgement: 2.9 m tall from 2 m under the rail, and how far each part of it leans
    # out from the stem behind it.
    up_m = ship.rail_m - 2.0
    feet, chest, chin, crown = (
        np.array([0.0, ends_m(ship, min(z_m, ship.rail_m))[1] + out_m, z_m])
        for z_m, out_m in (
            (up_m, -0.2),
            (up_m + 1.9, 0.6),
            (up_m + 2.3, 0.9),
            (up_m + 2.9, 1.1),
        )
    )
    _spar(faces, feet, chest, 0.6, 1.15, WHITE)
    _spar(faces, chest, chin, 1.15, 0.45, WHITE)
    _spar(faces, chin, crown, 0.6, 0.45, WHITE)
    for side in (-1.0, 1.0):
        aft = _beside(ship, side, feet[1] - 3.3, up_m - 0.9)
        _spar(faces, aft, feet, 0.3, 0.5, GILT)


def _ensign(faces: Faces, ship: Ship) -> None:
    """A red ensign that flies aft from a staff at her stern."""
    foot = np.array([0.0, 1.2 - ship.long_m / 2, ship.rail_m])
    # Judgement: the staff leans aft by a quarter of its height.
    tip = foot + STAFF_M * np.array([0.0, -0.24, 0.97])
    _spar(faces, foot, tip, 0.14, 0.1, BUFF)
    long_m, tall_m = ENSIGN_M
    folds = np.linspace(0.0, 1.0, 9)
    # Judgement: a light wind lets it droop, in two waves.
    x_m = 0.35 * np.sin(4 * np.pi * folds) * folds
    y_m, z_m = -0.8 * long_m * folds, -0.35 * long_m * folds**1.5
    top = tip + np.c_[x_m, y_m, z_m]
    for i, (a, b) in enumerate(pairwise(top)):
        for low, high in ((0.5, 0.0), (1.0, 0.5)):
            rgb = NAVY if i < 4 and high == 0.0 else ENSIGN
            down = [np.array([0.0, 0.0, -share * tall_m]) for share in (low, high)]
            quad = [a + down[0], b + down[0], b + down[1], a + down[1]]
            faces.add(quad, Part.TRIM, rgb)


def _funnel(faces: Faces, funnel: Funnel, deck_m: float) -> None:
    plan = ring(24, funnel.wide_m) + np.array([0.0, funnel.at_m])
    rgb = FADED if funnel.faded else BUFF
    faces.band((plan, deck_m), (plan, funnel.up_m), Part.IRON, rgb)
    faces.add([(*p, funnel.up_m) for p in plan], Part.IRON, BLACK)


def _at(ship: Ship, mast: Mast, up_m: float) -> np.ndarray:
    """(3,) a mast's middle at a height."""
    aft_m = math.tan(math.radians(ship.rake_deg)) * (up_m - ship.rail_m)
    return np.array([0.0, mast.at_m - aft_m, up_m])


class _Length(NamedTuple):
    """One of a mast's three lengths, its middle `ahead_m` of the lower one's."""

    foot_m: float
    head_m: float
    thick_m: float
    ahead_m: float


def _lengths(ship: Ship, mast: Mast) -> tuple[_Length, _Length, _Length]:
    wide_m = mast.wide_m
    # Judgement: an upper mast stands just before the one it is lashed to.
    top_m = 0.8 * wide_m
    gallant_m = top_m + 0.8 * TOPMAST * wide_m
    return (
        _Length(ship.rail_m, mast.cap_m, wide_m, 0.0),
        _Length(mast.top_m, mast.trees_m, TOPMAST * wide_m, top_m),
        _Length(mast.trees_m - 1.0, mast.truck_m, TOPGALLANT * wide_m, gallant_m),
    )


def _held(ship: Ship, mast: Mast, up_m: float) -> tuple[np.ndarray, float]:
    """The middle, (3,), and the thickness of the length that ropes and yards are
    fast to at a height: the lower mast up to its platform, then the one over it.
    """
    lower, top, gallant = _lengths(ship, mast)
    length = gallant if up_m > mast.trees_m else top if up_m > mast.top_m else lower
    share = (up_m - length.foot_m) / (length.head_m - length.foot_m)
    middle = _at(ship, mast, up_m) + np.array([0.0, length.ahead_m, 0.0])
    return middle, length.thick_m * (1.0 - share * (1.0 - TAPER))


def _mast(faces: Faces, ship: Ship, mast: Mast) -> None:
    wide_m, rgb = mast.wide_m, FADED if mast.faded else BUFF
    for foot_m, head_m, thick_m, ahead_m in _lengths(ship, mast):
        ahead = np.array([0.0, ahead_m, 0.0])
        foot, head = (_at(ship, mast, z) + ahead for z in (foot_m, head_m))
        _spar(faces, foot, head, thick_m, TAPER * thick_m, rgb)
    for up_m, wide in zip((mast.top_m, mast.trees_m), PLATFORMS, strict=True):
        side_m, low_m = wide * wide_m, up_m - PLATFORM_M
        plan = ring(4, 1.0) * np.array([side_m, PLATFORM_DEEP * side_m])
        plan += _held(ship, mast, up_m)[0][:2]
        faces.box(plan, low_m, up_m, rgb)
        faces.add([(*p, low_m) for p in plan[::-1]], Part.TRIM, rgb)
    for yard in mast.yards:
        # Judgement: a yard is a fortieth of its length thick, half that at its ends.
        thick_m, reach = yard.long_m / 40, np.array([yard.long_m / 2, 0.0, 0.0])
        middle, mast_m = _held(ship, mast, yard.up_m)
        # Judgement: it sinks a tenth of the way into the mast.
        middle[1] += 0.9 * (mast_m + thick_m) / 2
        for end in (middle - reach, middle + reach):
            _spar(faces, middle, end, thick_m, thick_m / 2, rgb)
    if mast.gaff_m > 0.0:
        # Judgement: it rises by 40 degrees.
        jaw = _at(ship, mast, mast.top_m - GAFF_DOWN_M) - [0.0, wide_m / 2, 0.0]
        peak = jaw + mast.gaff_m * np.array([0.0, -0.77, 0.64])
        thick_m = mast.gaff_m / 40
        _spar(faces, jaw, peak, thick_m, TAPER * thick_m, rgb)
    _shrouds(faces, ship, mast)


def _heads(ship: Ship, mast: Mast) -> list[np.ndarray]:
    """Where ropes meet a mast: at its platforms and near its truck, each (3,)."""
    heights = (mast.top_m, mast.trees_m, mast.truck_m - UNDER_TRUCK_M)
    return [_held(ship, mast, z)[0] for z in heights]


def _shrouds(faces: Faces, ship: Ship, mast: Mast) -> None:
    rail = _ring(ship, 1.0)[: len(PLAN)]
    top, trees, truck = _heads(ship, mast)
    rim_m = PLATFORMS[0] * mast.wide_m / 2

    def lands(side: float, aft: float) -> tuple[float, float, float]:
        y_m = mast.at_m - aft * mast.truck_m
        x_m = float(np.interp(y_m, rail[:, 1], rail[:, 0]))
        return side * x_m, y_m, ship.rail_m

    for side in (-1.0, 1.0):
        for aft in SHROUDS:
            _rope(faces, lands(side, aft), top, SHROUD_M)
        aft_foot, fore_foot = (np.array(lands(side, SHROUDS[i])) for i in (-1, 0))
        rungs = np.arange(1.0, 0.9 * (top[2] - ship.rail_m), RATLINE_EVERY_M)
        for climbed in rungs / (top[2] - ship.rail_m):
            ends = (at + climbed * (top - at) for at in (aft_foot, fore_foot))
            _rope(faces, *ends, RATLINE_M)
        for back_m in (-0.8, 0.0, 0.8):
            _rope(faces, top + np.array([side * rim_m, back_m, 0.0]), trees, SHROUD_M)
        for head, aft in zip((trees, truck), BACKSTAYS, strict=True):
            _rope(faces, lands(side, aft), head, STAY_M)


def _stays(faces: Faces, ship: Ship) -> None:
    """The bowsprit, and the ropes that hold each mast from ahead."""
    foot = np.array([0.0, SPRIT_FOOT * ship.long_m, ship.rail_m])
    tip = np.array([0.0, ship.long_m / 2 + ship.sprit_m, ship.sprit_up_m])
    ends, starts = (foot + share * (tip - foot) for share in SPRIT_PARTS)
    masts = sorted(ship.masts, key=lambda mast: -mast.at_m)
    wide_m = masts[0].wide_m
    _spar(faces, foot, ends, wide_m, TAPER * wide_m, FADED)
    thin_m = TOPMAST * wide_m
    _spar(faces, starts, tip, thin_m, TAPER * thin_m, FADED)
    for ahead, mast in zip([None, *masts], masts, strict=False):
        if ahead is None:
            feet = [foot + share * (tip - foot) for share in SPRIT_STAYS]
        else:
            heights = (ship.rail_m, ahead.top_m, ahead.trees_m)
            feet = [_held(ship, ahead, z)[0] for z in heights]
        for low, high in zip(feet, _heads(ship, mast), strict=True):
            _rope(faces, low, high, STAY_M)


def _rope(
    faces: Faces, a: np.ndarray | tuple[float, ...], b: np.ndarray, thick_m: float
) -> None:
    _spar(faces, np.array(a), b, thick_m, thick_m, TARRED, ROPE_SIDES)


def _spar(
    faces: Faces,
    a: np.ndarray,
    b: np.ndarray,
    wide_a_m: float,
    wide_b_m: float,
    rgb: Rgb,
    sides: int = SPAR_SIDES,
) -> None:
    """A closed round bar between two points, (3,), `wide_a_m` and `wide_b_m` thick."""
    along = (b - a) / math.dist(a, b)
    aside = np.eye(3)[np.argmin(np.abs(along))]
    u = np.cross(along, aside)
    u /= np.linalg.norm(u)
    basis = np.array([u, np.cross(along, u)])
    low: list[list[float]] = (a + ring(sides, wide_a_m) @ basis).tolist()
    high: list[list[float]] = (b + ring(sides, wide_b_m) @ basis).tolist()
    for i in range(sides):
        k = (i + 1) % sides
        faces.add([low[i], low[k], high[k], high[i]], Part.IRON, rgb)
    faces.add(low[::-1], Part.IRON, rgb)
    faces.add(high, Part.IRON, rgb)
