"""The shape of a square-rigged ship moored for good: hull, masts, yards, funnels."""

import math
from itertools import pairwise
from typing import NamedTuple

import numpy as np

from seascape.physics.buildings import PROUD_M, WHITE, Facade, Faces, Part, Rgb, ring

# Judgement: linear RGB of fresh paint and tarred rope, by the look of photographs.
BLACK: Rgb = (0.022, 0.022, 0.025)
RED: Rgb = (0.24, 0.035, 0.03)
BUFF: Rgb = (0.5, 0.21, 0.06)
TARRED: Rgb = (0.03, 0.027, 0.025)
# Judgement: how shabby, 0 to 1: a museum paints it every few years.
WORN = 0.25
# Judgement: how far under water the hull goes on, deeper than a harbour's waves.
UNDER_M = 1.5
# Judgement: the red paint over the water, and the white rail.
BOOT_M, RAIL_M = 1.6, 0.6
# Judgement: half the hull's width, in shares of it, by how far forward of its middle,
# in shares of half its length: a round stern and a fine bow.
PLAN = ((-1.0, 0.0), (-0.985, 0.32), (-0.94, 0.56), (-0.85, 0.74), (-0.65, 0.93))
PLAN += ((-0.4, 1.0), (0.35, 1.0), (0.6, 0.86), (0.78, 0.6), (0.92, 0.27), (1.0, 0.0))
# Judgement: the waterline's ends, in shares of half the length, under the overhang of
# stern and bow, and how much finer it is there.
AFLOAT, FINER = (-0.9, 0.86), 1.35
# Judgement: a stern's moulding, its windows and a moulding over them, each from one
# share of the rail's height to the next.
GALLERY = (0.42, 0.45, 0.63, 0.66)
# Judgement: how many of the plan's steps each side of the stern's middle they reach.
GALLERY_STEPS = 3
# Judgement: spars are drawn with 12 sides, which shade round, and ropes with 3.
SPAR_SIDES, ROPE_SIDES = 12, 3
# Judgement: the thickness of a shroud and of a stay.
SHROUD_M, STAY_M = 0.07, 0.045
# Judgement: how much of a lower mast's width a topmast and a topgallant mast have.
TOPMAST, TOPGALLANT = 0.6, 0.35
# Judgement: a spar's thin end, in shares of its thick one.
TAPER = 0.75
# Judgement: a mast's platforms, at the lower mast's head and the topmast's, in its
# widths across; how deep they are for that, and how thick.
PLATFORMS, PLATFORM_DEEP, PLATFORM_M = (4.4, 1.8), 0.7, 0.3
# Judgement: how far aft of a mast the ropes down its sides land on the rail, in shares
# of its height: the shrouds, and the backstays from the topmast's head and the truck.
SHROUDS = tuple(np.linspace(-0.016, 0.11, 9).tolist())
BACKSTAYS = (0.12, 0.16)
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
    topgallant mast at `truck_m`.
    """

    at_m: float
    wide_m: float
    top_m: float
    cap_m: float
    trees_m: float
    truck_m: float
    yards: tuple[Yard, ...]


class Funnel(NamedTuple):
    """A round funnel `at_m` forward of the hull's middle, its top `up_m` over the
    water.
    """

    at_m: float
    wide_m: float
    up_m: float


class Ship(NamedTuple):
    """A ship from her waterline up: `long_m` over all, her rail `rail_m` over the
    water, her masts leaning aft by `rake_deg`, and a bowsprit reaching `sprit_m` past
    the hull and up to `sprit_up_m`.
    """

    long_m: float
    beam_m: float
    rail_m: float
    rake_deg: float
    sprit_m: float
    sprit_up_m: float
    masts: tuple[Mast, ...]
    funnels: tuple[Funnel, ...] = ()


def grown(ship: Ship) -> Faces:
    """`ship` about her middle, her waterline at 0 and her bow to +Y."""
    faces = Faces(worn=WORN)
    _hull(faces, ship)
    for funnel in ship.funnels:
        _funnel(faces, funnel, ship.rail_m)
    for mast in ship.masts:
        _mast(faces, ship, mast)
    _stays(faces, ship)
    return faces


def _ring(ship: Ship, share: float) -> np.ndarray:
    """(N, 2) her plan at a share of the way up from the water to the rail."""
    along, wide = np.array(PLAN).T
    middle, half = sum(AFLOAT) / 2, (AFLOAT[1] - AFLOAT[0]) / 2
    # Judgement: bow and stern reach out faster the higher they are.
    out = share**1.5
    y_m = ship.long_m / 2 * (out * along + (1 - out) * (middle + half * along))
    x_m = ship.beam_m / 2 * wide ** (FINER + (1 - FINER) * share)
    right, left = np.c_[x_m, y_m], np.c_[-x_m, y_m]
    return np.concatenate([right, left[-2:0:-1]])


def _hull(faces: Faces, ship: Ship) -> None:
    boot, white = BOOT_M / ship.rail_m, 1.0 - RAIL_M / ship.rail_m
    levels = [(0.0, RED), (boot, RED)]
    levels += [(share, BLACK) for share in np.linspace(boot, white, 6)[1:]]
    levels += [(1.0, WHITE)]
    low = _ring(ship, 0.0), -UNDER_M
    for share, rgb in levels:
        high = _ring(ship, share), share * ship.rail_m
        faces.band(low, high, Part.IRON, rgb)
        low = high
    faces.add([(*p, ship.rail_m) for p in low[0]], Part.DECK, WHITE)
    _gallery(faces, ship)


def _gallery(faces: Faces, ship: Ship) -> None:
    """The windows round her stern, between two white mouldings."""
    glazed = Facade(width=0.5, height=0.7, seed=0.4)
    for (low, high), windows in zip(
        pairwise(GALLERY), (False, True, False), strict=True
    ):
        rows = [_ring(ship, share) for share in (low, high)]
        z0, z1 = low * ship.rail_m, high * ship.rail_m
        n = len(rows[0])
        for i in range(-GALLERY_STEPS, GALLERY_STEPS):
            ends = [i % n, (i + 1) % n]
            along = rows[0][ends[1]] - rows[0][ends[0]]
            long_m = math.hypot(*along)
            out = PROUD_M * np.array([along[1], -along[0]]) / long_m
            (a, b), (d, c) = (row[ends] + out for row in rows)
            corners = [(*a, z0), (*b, z0), (*c, z1), (*d, z1)]
            if not windows:
                faces.add(corners, Part.IRON, WHITE)
                continue
            # Judgement: a window every 1.2 m.
            u = max(round(long_m / 1.2), 1)
            bays = [(0.0, 0.0), (u, 0.0), (u, 1.0), (0.0, 1.0)]
            faces.add(corners, Part.WALL, BLACK, bays, glazed)


def _funnel(faces: Faces, funnel: Funnel, deck_m: float) -> None:
    plan = ring(24, funnel.wide_m) + np.array([0.0, funnel.at_m])
    faces.band((plan, deck_m), (plan, funnel.up_m), Part.IRON, BUFF)
    faces.add([(*p, funnel.up_m) for p in plan], Part.IRON, BLACK)


def _at(ship: Ship, mast: Mast, up_m: float) -> np.ndarray:
    """(3,) a mast's middle at a height."""
    aft_m = math.tan(math.radians(ship.rake_deg)) * (up_m - ship.rail_m)
    return np.array([0.0, mast.at_m - aft_m, up_m])


def _mast(faces: Faces, ship: Ship, mast: Mast) -> None:
    wide_m = mast.wide_m
    lengths = (
        (ship.rail_m, mast.cap_m, 1.0),
        (mast.top_m, mast.trees_m, TOPMAST),
        (mast.trees_m - 1.0, mast.truck_m, TOPGALLANT),
    )
    # Judgement: an upper mast stands just before the one it is lashed to.
    before_m = 0.0
    for foot_m, head_m, share in lengths:
        foot, head = (_at(ship, mast, z) for z in (foot_m, head_m))
        ahead = np.array([0.0, before_m, 0.0])
        thick_m = wide_m * share
        _spar(faces, foot + ahead, head + ahead, thick_m, TAPER * thick_m, BUFF)
        before_m += wide_m * share * 0.8
    for up_m, wide in zip((mast.top_m, mast.trees_m), PLATFORMS, strict=True):
        side_m, low_m = wide * wide_m, up_m - PLATFORM_M
        plan = ring(4, 1.0) * np.array([side_m, PLATFORM_DEEP * side_m])
        plan += _at(ship, mast, up_m)[:2]
        faces.box(plan, low_m, up_m, BLACK)
        faces.add([(*p, low_m) for p in plan[::-1]], Part.TRIM, BLACK)
    for yard in mast.yards:
        middle = _at(ship, mast, yard.up_m) + np.array([0.0, wide_m, 0.0])
        # Judgement: a yard is a fiftieth of its length thick, half that at its ends.
        thick_m, reach = yard.long_m / 50, np.array([yard.long_m / 2, 0.0, 0.0])
        for end in (middle - reach, middle + reach):
            _spar(faces, middle, end, thick_m, thick_m / 2, BUFF)
    _shrouds(faces, ship, mast)


def _heads(ship: Ship, mast: Mast) -> list[np.ndarray]:
    """Where ropes meet a mast: at its platforms and near its truck, each (3,)."""
    heights = (mast.top_m, mast.trees_m, mast.truck_m - UNDER_TRUCK_M)
    return [_at(ship, mast, z) for z in heights]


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
    _spar(faces, foot, ends, wide_m, TAPER * wide_m, BUFF)
    thin_m = TOPMAST * wide_m
    _spar(faces, starts, tip, thin_m, TAPER * thin_m, BUFF)
    for ahead, mast in zip([None, *masts], masts, strict=False):
        if ahead is None:
            feet = [foot + share * (tip - foot) for share in SPRIT_STAYS]
        else:
            heights = (ship.rail_m, ahead.top_m, ahead.trees_m)
            feet = [_at(ship, ahead, z) for z in heights]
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
