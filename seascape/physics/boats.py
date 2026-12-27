"""The shape of a harbour's working boats: a car ferry, a tug, a trawler, a potter."""

import math
from itertools import pairwise
from typing import Literal, NamedTuple, assert_never

import numpy as np

from seascape.physics.buildings import WHITE, Faces, Part, Rgb, ring, spar
from seascape.physics.ironwork import ALLOY, STEEL, TYRE, Ironwork, up, wheel

type BoatName = Literal["ferry", "tug", "trawler", "potter"]

# Judgement: linear RGB of a working boat's paint, by the look of photographs.
HULLS: tuple[Rgb, ...] = (
    (0.02, 0.022, 0.025),
    (0.012, 0.035, 0.13),
    (0.3, 0.025, 0.02),
    (0.015, 0.1, 0.05),
    (0.05, 0.2, 0.38),
)
LIVERIES: tuple[Rgb, ...] = ((0.02, 0.05, 0.22), (0.03, 0.2, 0.19), (0.4, 0.03, 0.03))
STRIPES: tuple[Rgb, ...] = (WHITE, (0.6, 0.27, 0.02), (0.6, 0.45, 0.05))
BOOT: Rgb = (0.12, 0.025, 0.02)
DECK_GREEN: Rgb = (0.03, 0.05, 0.035)
DECK_RED: Rgb = (0.13, 0.04, 0.03)
BLACK: Rgb = (0.02, 0.02, 0.022)
ORANGE: Rgb = (0.6, 0.16, 0.02)
NET: Rgb = (0.02, 0.15, 0.11)
YELLOW: Rgb = (0.55, 0.36, 0.02)
# Judgement: how shabby, 0 to 1: a ferry is painted more often than a trawler.
FERRY_WORN, WORKED_WORN = (0.2, 0.4), (0.45, 0.8)
# Judgement: a hull goes on deeper than a harbour's wave troughs.
UNDER_M = 1.0
# Judgement: a bulwark's thickness, and how far under its rail a deck is laid across.
BULWARK_M, LID_M = 0.15, 0.08


class Station(NamedTuple):
    """The hull's section `at` forward of its middle, in shares of half its length: its
    half width at the rail, in shares of half the beam, and its rail over the water.
    """

    at: float
    wide: float
    rail_m: float


class Hull(NamedTuple):
    """A hull `long_m` over all. At the water it is `waist` of its beam wide, and its
    stem and its stern stand back by `rakes_m`, (bow, stern).
    """

    long_m: float
    beam_m: float
    deck_m: float
    waist: float
    rakes_m: tuple[float, float]
    stations: tuple[Station, ...]


# https://www.multi-maritime.no/mm62fd, a ferry for 50 cars: its length and breadth, and
# its car deck over the water, its depth less its draught. Judgement: the rest by eye on
# the pictures there.
FERRY = Hull(
    66.4,
    14.2,
    5.55 - 3.8,
    0.92,
    (3.0, 3.0),
    (
        Station(-1.0, 0.45, 5.6),
        Station(-0.93, 0.68, 5.7),
        Station(-0.8, 0.9, 6.0),
        Station(-0.66, 1.0, 8.6),
        Station(0.66, 1.0, 8.6),
        Station(0.8, 0.9, 6.0),
        Station(0.93, 0.68, 5.7),
        Station(1.0, 0.45, 5.6),
    ),
)
# https://medialibrary.damen.com/m/6f16341d89af7432/original/Stan-Tug-1606.pdf: its
# length and beam. Judgement: the rest scaled off the drawing there.
TUG = Hull(
    16.76,
    5.94,
    0.75,
    0.93,
    (0.35, 0.25),
    (
        Station(-1.0, 0.72, 1.45),
        Station(-0.96, 0.88, 1.45),
        Station(-0.6, 0.97, 1.45),
        Station(-0.1, 1.0, 1.5),
        Station(0.3, 0.98, 1.85),
        Station(0.55, 0.85, 2.1),
        Station(0.75, 0.62, 2.3),
        Station(0.9, 0.34, 2.45),
        Station(1.0, 0.06, 2.55),
    ),
)
# https://www.worldfishing.net/new-scallop-trawler-from-macduff/132092.article: its
# length and breadth. Judgement: the rest by eye on the photograph there.
TRAWLER = Hull(
    14.95,
    6.5,
    1.0,
    0.94,
    (0.9, 0.2),
    (
        Station(-1.0, 0.86, 2.3),
        Station(-0.9, 0.96, 2.3),
        Station(-0.2, 1.0, 2.2),
        Station(0.15, 1.0, 2.3),
        Station(0.25, 0.98, 3.1),
        Station(0.5, 0.88, 3.35),
        Station(0.75, 0.62, 3.6),
        Station(0.92, 0.28, 3.8),
        Station(1.0, 0.05, 3.9),
    ),
)
# https://www.intrafish.com/fisheries/8m-multi-purpose-vessel-type-jmd8/1-1-602597: its
# length and beam. Judgement: the rest by eye on photographs of its like.
POTTER = Hull(
    7.98,
    3.55,
    0.45,
    0.9,
    (0.7, 0.1),
    (
        Station(-1.0, 0.84, 1.05),
        Station(-0.6, 0.97, 1.05),
        Station(0.0, 1.0, 1.15),
        Station(0.3, 0.95, 1.3),
        Station(0.6, 0.74, 1.5),
        Station(0.85, 0.38, 1.7),
        Station(1.0, 0.05, 1.85),
    ),
)


SIDE_M = max(station.rail_m for station in FERRY.stations)
UPPER_M = SIDE_M - LID_M


def grown(boat: BoatName, rng: np.random.Generator) -> Faces:
    """`boat` about its middle, its waterline at 0 and its bow to +Y. `rng` draws its
    paint and wear. Judgement: what its `Hull` doesn't hold is by eye on what it cites.
    """
    faces = Faces(worn=rng.uniform(*(FERRY_WORN if boat == "ferry" else WORKED_WORN)))
    rig = Ironwork(faces, np.eye(3))
    match boat:
        case "ferry":
            _ferry(rig, LIVERIES[int(rng.integers(len(LIVERIES)))])
        case "tug":
            _tug(rig, HULLS[int(rng.integers(len(HULLS)))])
        case "trawler":
            _trawler(rig, *_painted(rng))
        case "potter":
            _potter(rig, *_painted(rng))
        case _:
            assert_never(boat)
    return faces


def _painted(rng: np.random.Generator) -> tuple[Rgb, Rgb]:
    """A fishing boat's hull and its stripe."""
    paint = HULLS[int(rng.integers(len(HULLS)))]
    return paint, STRIPES[int(rng.integers(len(STRIPES)))]


def _ring(hull: Hull, share: float | np.ndarray, inset_m: float = 0.0) -> np.ndarray:
    """(N, 3) round the hull, anticlockwise from its stern's right, at a share of the
    way up from the water to the rail, one for all or for each station.
    """
    at, wide, rail_m = np.array(hull.stations).T
    half_m = hull.long_m / 2
    bow_m, stern_m = hull.rakes_m
    back_m = (1.0 - share) * np.where(at > 0.0, bow_m, stern_m)
    y_m = at * (half_m - inset_m - back_m)
    x_m = wide * hull.beam_m / 2 * (hull.waist + (1.0 - hull.waist) * share)
    x_m = np.maximum(x_m - inset_m, 0.02)
    right = np.c_[x_m, y_m, share * rail_m]
    return np.vstack([right, right[::-1] * [-1.0, 1.0, 1.0]])


def _floor(hull: Hull) -> np.ndarray:
    """(N, 3) the deck's edge, inside the bulwark."""
    rail_m = np.array(hull.stations)[:, 2]
    return _ring(hull, hull.deck_m / rail_m, BULWARK_M)


def _half_m(hull: Hull, y_m: float, share: float = 1.0) -> float:
    """Half its width `y_m` forward of its middle, at a share of the way up."""
    half = _ring(hull, share)[: len(hull.stations)]
    return float(np.interp(y_m, half[:, 1], half[:, 0]))


def _strip(
    faces: Faces, low: np.ndarray, high: np.ndarray, rgb: Rgb, part: Part = Part.IRON
) -> None:
    """A strip from one ring, (N, 3), out and up to another."""
    for a, b, c, d in zip(
        low, np.roll(low, -1, 0), np.roll(high, -1, 0), high, strict=True
    ):
        faces.add([a, b, c, d], part, rgb)


def _level(points: np.ndarray, up_m: float) -> np.ndarray:
    return np.c_[points[:, :2], np.full(len(points), up_m)]


def _hulled(
    rig: Ironwork, hull: Hull, bands: list[tuple[float, Rgb]], deck: Rgb, inner: Rgb
) -> None:
    """The hull in `bands`, each up to a share of its rail, and its deck inside the
    bulwark.
    """
    low = _level(_ring(hull, 0.0), -UNDER_M)
    for share, rgb in [(0.0, BOOT), *bands]:
        high = _ring(hull, share)
        _strip(rig.faces, low, high, rgb)
        low = high
    inside = _ring(hull, 1.0, BULWARK_M)
    _strip(rig.faces, low, inside, inner)
    floor = _floor(hull)
    _strip(rig.faces, inside, floor, inner)
    rig.faces.add(floor.tolist(), Part.IRON, deck)


def _lidded(
    rig: Ironwork, hull: Hull, along: tuple[float, float], rgb: Rgb, deck: Rgb
) -> None:
    """A deck laid from rail to rail between two of the hull's stations, closed under
    its ends down to the hull's own.
    """
    whole = _ring(hull, 1.0, BULWARK_M / 2)
    n = len(hull.stations)
    kept = [i for i, s in enumerate(hull.stations) if along[0] <= s.at <= along[1]]
    drop = up(LID_M)
    right = whole[kept] - drop
    left = (whole[[2 * n - 1 - i for i in kept]] - drop).copy()
    for i in range(len(kept) - 1):
        rig.faces.add([left[i], right[i], right[i + 1], left[i + 1]], Part.IRON, deck)
    for at, turn in ((0, 1), (-1, -1)):
        if abs(hull.stations[kept[at]].at) == 1.0:
            continue
        a, b = (left[at], right[at])[::turn]
        low_a, low_b = _floor(hull)[[2 * n - 1 - kept[at], kept[at]]][::turn]
        rig.faces.add([low_a, low_b, b, a], Part.IRON, rgb)


def _glazed(
    rig: Ironwork, low: np.ndarray, high: np.ndarray, spans: list[tuple[float, float]]
) -> None:
    """Panes over `spans`, in shares, of the plate from the edge `low`, (2, 3), up to
    `high`, a little off it.
    """
    out = np.cross(low[1] - low[0], high[0] - low[0])
    out = 0.03 * out / np.linalg.norm(out)
    for start, stop in spans:
        corners = [
            low[0] + start * (low[1] - low[0]),
            low[0] + stop * (low[1] - low[0]),
        ]
        corners += [high[0] + stop * (high[1] - high[0])]
        corners += [high[0] + start * (high[1] - high[0])]
        rig.pane([corner + out for corner in corners])


def _house(
    rig: Ironwork,
    foot: np.ndarray,
    head: np.ndarray,
    up_m: tuple[float, float],
    rgb: Rgb,
    roof: Rgb,
    glass: tuple[float, float] | None = None,
    pane_m: float = 1.1,
) -> float:
    """A house from the plan `foot`, (N, 2), to `head`, its roof standing out a little.
    Panes about `pane_m` long run round it between the shares `glass` of its height.
    Returns how high its roof is.
    """
    low, high = (
        np.c_[foot, np.full(len(foot), up_m[0])],
        np.c_[head, np.full(len(head), up_m[1])],
    )
    _strip(rig.faces, low, high, rgb)
    if glass is not None:
        for i in range(len(low)):
            k = (i + 1) % len(low)
            ends = low[[i, k]], high[[i, k]]
            sill, lintel = (ends[0] + share * (ends[1] - ends[0]) for share in glass)
            n = max(1, round(math.dist(sill[0], sill[1]) / pane_m))
            gap = 0.12
            spans = [((j + gap / 2) / n, (j + 1 - gap / 2) / n) for j in range(n)]
            _glazed(rig, sill, lintel, spans)
    middle = head.mean(axis=0)
    eaves = middle + (head - middle) * 1.06
    top_m = up_m[1] + 0.14
    rig.faces.band((eaves, up_m[1]), (eaves, top_m), Part.IRON, roof)
    rig.faces.add([(*p, top_m) for p in eaves], Part.IRON, roof)
    rig.faces.add([(*p, up_m[1]) for p in eaves[::-1]], Part.IRON, roof)
    return top_m


def _plan(
    right_m: tuple[float, float], ahead_m: tuple[float, float], cut_m: float = 0.0
) -> np.ndarray:
    """(N, 2) a rectangle, its two forward corners cut off by `cut_m`."""
    (x0, x1), (y0, y1) = right_m, ahead_m
    if cut_m == 0.0:
        return np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
    corners = [(x0, y0), (x1, y0), (x1, y1 - cut_m), (x1 - cut_m, y1)]
    return np.array([*corners, (x0 + cut_m, y1), (x0, y1 - cut_m)])


def _railed(rig: Ironwork, path: list[tuple[float, float, float]]) -> None:
    """A hand rail along `path`, a post at most 2 m from the next."""
    ends = [np.array(path[0])]
    for a, b in pairwise(np.array(path)):
        n = math.ceil(math.dist(a, b) / 2.0)
        ends += [a + (b - a) * (k + 1) / n for k in range(n)]
    rig.rail(ends)


def _radar(rig: Ironwork, foot: np.ndarray, wide_m: float) -> None:
    """A radar's bar, turned as it stopped, on a stub."""
    rig.bar(foot, foot + up(0.35), 0.18, WHITE)
    reach = np.array([0.9, 0.44, 0.0]) * wide_m / 2
    spar(rig.faces, foot + up(0.42) - reach, foot + up(0.42) + reach, 0.16, 0.16, WHITE)


def _aerial(rig: Ironwork, foot: np.ndarray, tall_m: float) -> None:
    rig.bar(foot, foot + up(tall_m), 0.035, WHITE, 4)


def _line(rig: Ironwork, a: np.ndarray, b: np.ndarray) -> None:
    # Judgement: a single stay or warp, where `ROPE_M` stands for several.
    rig.rope(a, b, 0.03)


def _ball(rig: Ironwork, middle: np.ndarray, wide_m: float, rgb: Rgb) -> None:
    """A buoy or a fender, of plastic."""
    low, high = middle - up(wide_m / 2), middle + up(wide_m / 2)
    third = up(wide_m / 4)
    for a, b, wide_a, wide_b in (
        (low, middle - third, 0.5, 0.95),
        (middle - third, middle + third, 0.95, 0.95),
        (middle + third, high, 0.95, 0.5),
    ):
        spar(rig.faces, a, b, wide_a * wide_m, wide_b * wide_m, rgb, 10, Part.TRIM)


def _ferry(rig: Ironwork, livery: Rgb) -> None:
    """A deck of cars from ramp to ramp between high sides, a saloon over it and the
    bridge over that, the same both ways.
    """
    deck = FERRY.deck_m / SIDE_M
    bands = [(0.05, BOOT), (deck - 0.03, WHITE), (deck, BLACK), (1.0, WHITE)]
    _hulled(rig, FERRY, bands, DECK_GREEN, WHITE)
    _lidded(rig, FERRY, (-0.7, 0.7), BLACK, DECK_GREEN)
    for side in (-1.0, 1.0):
        _side(rig, side, livery)
    _bridge(rig, _saloon(rig), livery)
    for end in (-1.0, 1.0):
        _ramp(rig, end)
        _pole(rig, np.array([end * 4.6, end * 21.8, FERRY.deck_m]), 17.5)
        rig.box(
            (-end * 4.2, -end * 6.0),
            (end * 20.9, end * 23.2),
            (FERRY.deck_m, 10.2),
            WHITE,
        )
        for off_m in (-0.7, 0.0, 0.7):
            pipe = np.array([-end * 5.1, end * 22.2 + off_m, 10.2])
            spar(rig.faces, pipe, pipe + up(1.3), 0.45, 0.45, BLACK)
    _tender(rig, np.array([5.4, -16.0, UPPER_M + 1.0]))
    for y_m in (14.6, 16.2, 17.8):
        _raft(rig, np.array([5.8, y_m, UPPER_M + 0.37]), (1.3, 0.75))


def _side(rig: Ironwork, side: float, livery: Rgb) -> None:
    """A ferry's windows, and two bands of its owner's colour, on `side`, 1 for
    starboard.
    """
    windows = [(y_m, 2.0, 4.2, 1.4) for y_m in np.arange(-20.5, -10.0, 2.5).tolist()]
    windows += [(y_m, 2.0, 4.2, 1.4) for y_m in np.arange(10.5, 18.5, 2.5).tolist()]
    windows += [(y_m, 0.7, 6.3, 0.9) for y_m in (-9.0, -4.0, 1.0, 6.0)]
    turn = 1 if side > 0 else -1

    def edge(
        ends_m: tuple[float, float], up_m: float, off_m: float = 0.0
    ) -> np.ndarray:
        """(2, 3) along the hull at a height, anticlockwise seen from outside."""
        x_m = side * (_half_m(FERRY, 0.0, up_m / SIDE_M) + off_m)
        return np.array([(x_m, y_m, up_m) for y_m in ends_m[::turn]])

    for y_m, long_m, up_m, tall_m in windows:
        ends_m = y_m, y_m + long_m
        _glazed(rig, edge(ends_m, up_m), edge(ends_m, up_m + tall_m), [(0.0, 1.0)])
    for y_m, low_m, high_m in ((-9.0, 3.1, 4.0), (-7.0, 2.4, 3.0)):
        low = edge((y_m, y_m + 17.0), low_m, 0.02)
        high = edge((y_m + 2.0, y_m + 19.0), high_m, 0.02)
        rig.faces.add([*low, *high[::-1]], Part.IRON, livery)


def _saloon(rig: Ironwork) -> float:
    """The passengers' deck and the rails round it; returns how high its roof is."""
    fore = [(6.2, 10.4), (3.6, 13.0), (-3.6, 13.0), (-6.2, 10.4)]
    plan = np.array([*fore, *((-x, -y) for x, y in fore)])
    roof_m = _house(rig, plan, plan, (UPPER_M, 11.6), WHITE, WHITE, (0.38, 0.8), 1.7)
    around = [(0.97 * x, 0.97 * y, roof_m) for x, y in [*plan, plan[0]]]
    _railed(rig, around)
    for end in (-1.0, 1.0):
        y_m, x_m = end * 20.8, 6.7
        path = [(-x_m, end * 11.0), (-x_m, y_m), (x_m, y_m), (x_m, end * 11.0)]
        _railed(rig, [(x, y, UPPER_M) for x, y in path])
    return roof_m


def _bridge(rig: Ironwork, foot_m: float, livery: Rgb) -> None:
    """A round wheelhouse on a round foot, and what stands on its roof."""
    sill_m = _house(rig, ring(12, 8.4), ring(12, 6.4), (foot_m, 13.2), WHITE, WHITE)
    plans = ring(12, 6.4), ring(12, 7.8)
    low_m = _house(rig, *plans, (sill_m, 15.6), WHITE, WHITE, (0.3, 0.9), 2)
    top_m = low_m + 0.45
    cap = ring(12, 8.6)
    rig.faces.band((cap, low_m), (cap, top_m), Part.IRON, livery)
    rig.faces.add([(*p, top_m) for p in cap], Part.IRON, livery)
    rig.faces.add([(*p, low_m) for p in cap[::-1]], Part.IRON, livery)
    mast = np.array([0.0, 0.0, top_m])
    spar(rig.faces, mast, mast + up(3.4), 0.5, 0.25, WHITE)
    for ahead_m, up_m in ((0.6, 1.4), (-0.6, 2.4)):
        rig.bar(mast + up(up_m), mast + np.array([0.0, ahead_m, up_m]), 0.14, WHITE)
        _radar(rig, mast + np.array([0.0, ahead_m, up_m]), 2.4)
    for x_m in (-2.0, 2.0):
        _aerial(rig, mast + np.array([x_m, 0.0, 0.0]), 3.0)


def _ramp(rig: Ironwork, end: float) -> None:
    """The ramp at one `end`, 1 for the bow, folded up against the raked hull."""
    hull = _ring(FERRY, 0.0), _ring(FERRY, 1.0)
    low, high = (
        np.array([0.0, end * ring_[:, 1].max(), ring_[0, 2]]) for ring_ in hull
    )

    def at(x_m: float, share: float, off_m: float) -> np.ndarray:
        return low + share * (high - low) + np.array([x_m, end * off_m, 0.0])

    x0, x1 = 2.6 * end, -2.6 * end
    panel = [
        at(x0, 0.3, 0.04),
        at(x1, 0.3, 0.04),
        at(x1, 0.99, 0.04),
        at(x0, 0.99, 0.04),
    ]
    rig.faces.add([p.tolist() for p in panel], Part.IRON, ALLOY)
    for x_m in (-2.4, -1.2, 0.0, 1.2, 2.4):
        rig.bar(at(x_m, 0.33, 0.1), at(x_m, 0.96, 0.1), 0.2, STEEL)


def _raft(rig: Ironwork, middle: np.ndarray, size_m: tuple[float, float]) -> None:
    """A life raft in its barrel, `size_m` long and thick."""
    half = np.array([0.0, size_m[0] / 2, 0.0])
    spar(rig.faces, middle - half, middle + half, size_m[1], size_m[1], WHITE)


def _pole(rig: Ironwork, foot: np.ndarray, head_m: float) -> None:
    """A mast of three pipes, with rungs, that carries lights."""
    spots = [np.array([x, y, 0.0]) for x, y in ((-0.3, 0.0), (0.3, 0.0), (0.0, 0.5))]
    tall = up(head_m - foot[2])
    for spot in spots:
        rig.bar(foot + spot, foot + spot + tall, 0.12, WHITE)
    for up_m in np.arange(7.0, head_m - foot[2], 0.8).tolist():
        # Judgement: a rung stands a little over the last, so no two share a plane.
        for k, (a, b) in enumerate(pairwise([*spots, spots[0]])):
            rung = foot + up(up_m + 0.07 * k)
            rig.bar(rung + a, rung + b, 0.05, WHITE, 4)
    for share in (0.7, 0.85, 1.0):
        lamp = foot + share * tall
        rig.box(
            (lamp[0] - 0.55, lamp[0] + 0.55),
            (lamp[1] - 0.12, lamp[1] + 0.12),
            (lamp[2], lamp[2] + 0.2),
            BLACK,
        )


def _tender(rig: Ironwork, middle: np.ndarray) -> None:
    """An orange rescue boat under its davit."""
    along = np.array([0.0, 1.0, 0.0])
    for x_m in (-0.75, 0.75):
        a, b = (middle + np.array([x_m, y, 0.0]) for y in (-2.4, 1.4))
        spar(rig.faces, a, b, 0.55, 0.55, ORANGE, part=Part.TRIM)
        tip = middle + np.array([0.0, 2.6, 0.35])
        spar(rig.faces, b, tip, 0.55, 0.4, ORANGE, part=Part.TRIM)
    x_m, y_m, z_m = middle.tolist()
    rig.box((x_m - 0.6, x_m + 0.6), (y_m - 2.2, y_m + 1.5), (z_m - 0.35, z_m), ORANGE)
    rig.box((x_m - 0.3, x_m + 0.3), (y_m - 1.0, y_m), (z_m, z_m + 0.7), BLACK)
    foot = middle - 1.4 * np.array([1.0, 0.0, 0.0]) - up(1.0)
    elbow = foot + up(3.2)
    rig.bar(foot, elbow, 0.4, WHITE)
    head = middle + up(2.6)
    rig.bar(elbow, head, 0.3, WHITE)
    _line(rig, head, middle + 0.2 * along)


def _tug(rig: Ironwork, paint: Rgb) -> None:
    """Low aft for the tow, high at the bow, under a wheelhouse that sees all round."""
    bands = [(0.12, BOOT), (0.45, paint), (0.62, BLACK), (1.0, paint)]
    _hulled(rig, TUG, bands, DECK_RED, YELLOW)
    _rubbered(rig)
    trunk = _plan((-1.75, 1.75), (-0.3, 5.9), 1.0)
    floor_m = _house(rig, trunk, trunk, (TUG.deck_m, 1.95), WHITE, DECK_RED)
    foot, head = (
        _plan((-1.68, 1.68), (-0.2, y_m), cut_m)
        for y_m, cut_m in ((4.95, 0.85), (4.6, 0.75))
    )
    glass = (0.32, 0.86)
    roof_m = _house(rig, foot, head, (floor_m, 4.1), WHITE, WHITE, glass, 1.3)
    _railed(
        rig,
        [
            (-1.5, 3.0, roof_m),
            (-1.5, 0.0, roof_m),
            (1.5, 0.0, roof_m),
            (1.5, 3.0, roof_m),
        ],
    )
    mast = np.array([0.0, 0.55, roof_m])
    spar(rig.faces, mast, np.array([0.0, 0.4, 8.4]), 0.24, 0.12, WHITE)
    for up_m, wide_m in ((5.7, 1.5), (7.0, 1.2), (8.0, 1.9)):
        arm = np.array([wide_m / 2, 0.0, 0.0])
        at = np.array([0.0, 0.48, up_m])
        rig.bar(at - arm, at + arm, 0.08, WHITE)
        for x_m in (-wide_m / 2, wide_m / 2):
            lamp = at + np.array([x_m, 0.0, 0.0])
            rig.bar(lamp, lamp + up(0.25), 0.18, BLACK, 8)
    _radar(rig, np.array([0.0, 2.2, 6.0]), 1.8)
    rig.bar(np.array([0.0, 2.2, roof_m]), np.array([0.0, 2.2, 6.0]), 0.16, WHITE)
    for x_m in (-0.9, 0.9):
        _raft(rig, np.array([x_m, 1.8, roof_m + 0.27]), (1.0, 0.55))
        pipe = np.array([1.9 * x_m, -0.6, TUG.deck_m])
        spar(rig.faces, pipe, pipe + up(3.6), 0.35, 0.35, BLACK)
    _aerial(rig, np.array([1.3, 0.4, roof_m]), 3.5)
    _tow_gear(rig)


def _rubbered(rig: Ironwork) -> None:
    """The rubber round a tug, tyres down her sides, and a roll at her stem to push
    with.
    """
    belt = _ring(TUG, 0.52)
    for i, (a, b) in enumerate(pairwise([*belt, belt[0]])):
        if math.dist(a, b) > 0.3:
            thick_m = 0.3 + 0.02 * (i % 2)
            spar(rig.faces, a, b, thick_m, thick_m, TYRE, 8, Part.TRIM)
    stem = np.array([0.0, TUG.long_m / 2 - 0.1, 0.0])
    spar(rig.faces, stem + up(-0.3), stem + up(2.7), 0.38, 0.38, TYRE, 12, Part.TRIM)
    for side in (-1.0, 1.0):
        for y_m in (-6.0, -4.0, -2.0, 0.0, 2.0):
            x_m = side * (_half_m(TUG, y_m, 0.52) + 0.3)
            wheel(
                rig.faces,
                np.array([x_m, y_m, 0.65]),
                np.array([1.0, 0, 0]),
                (0.8, 0.25),
            )


def _tow_gear(rig: Ironwork) -> None:
    """Aft on a tug: the hook she tows with, a winch, a folded crane and bollards."""
    rig.box((-0.7, 0.7), (-2.0, -1.0), (TUG.deck_m, 1.6), BLACK)
    drum = np.array([0.0, -3.0, TUG.deck_m + 0.39])
    half = np.array([0.65, 0.0, 0.0])
    spar(rig.faces, drum - half, drum + half, 0.8, 0.8, NET)
    post = np.array([-1.5, -3.2, TUG.deck_m])
    rig.bar(post, post + up(1.9), 0.3, YELLOW)
    rig.bar(post + up(1.9), post + np.array([1.4, -1.9, 1.3]), 0.22, YELLOW)
    for side in (-1.0, 1.0):
        for y_m in (-6.6, 6.3):
            foot = np.array([side * (1.7 if y_m < 0 else 0.7), y_m, TUG.deck_m])
            rig.bar(foot, foot + up(1.0), 0.22, BLACK)


def _trawler(rig: Ironwork, paint: Rgb, stripe: Rgb) -> None:
    """A whaleback over the bow, the wheelhouse aft, and between them the goalpost that
    lifts her nets.
    """
    bands = [(0.1, BOOT), (0.52, paint), (0.58, stripe), (0.78, paint), (1.0, WHITE)]
    _hulled(rig, TRAWLER, bands, DECK_GREEN, WHITE)
    _lidded(rig, TRAWLER, (0.25, 1.0), WHITE, DECK_GREEN)
    deck_m = TRAWLER.deck_m
    house = _plan((-2.35, 2.35), (-6.6, -0.9))
    floor_m = _house(rig, house, house, (deck_m, 3.35), WHITE, WHITE)
    for side in (-1.0, 1.0):
        for y_m in (-5.6, -4.0):
            port = np.array([side * 2.35, y_m, 2.5])
            axis = np.array([side * 0.05, 0.0, 0.0])
            spar(rig.faces, port - axis, port + axis, 0.4, 0.4, BLACK)
    foot, head = (
        _plan((-1.65, 1.65), (-4.4, y_m), cut_m)
        for y_m, cut_m in ((-1.2, 0.6), (-1.0, 0.6))
    )
    glass = (0.42, 0.85)
    roof_m = _house(rig, foot, head, (floor_m, 5.75), WHITE, paint, glass, 0.8)
    mast = np.array([0.0, -3.4, roof_m])
    spar(rig.faces, mast, mast + up(3.6), 0.28, 0.14, WHITE)
    bracket = mast + np.array([0.0, 0.35, 1.6])
    rig.bar(mast + up(1.6), bracket, 0.12, WHITE)
    _radar(rig, bracket, 1.6)
    for x_m in (-0.7, 0.7):
        foot = mast + np.array([x_m, 0.05 * x_m, 0.0])
        rig.bar(foot, mast + up(2.6), 0.09, WHITE)
        rig.bar(mast + np.array([x_m, 0, 2.9]), mast + up(2.9), 0.07, WHITE)
    for x_m in (-1.4, 1.4):
        _aerial(rig, np.array([x_m, -4.0, roof_m]), 3.2)
    _raft(rig, np.array([1.1, -5.4, floor_m + 0.29]), (1.0, 0.6))
    _railed(
        rig,
        [
            (x, y, floor_m)
            for x, y in ((-2.2, -4.6), (-2.2, -6.5), (2.2, -6.5), (2.2, -4.6))
        ],
    )
    _goalpost(rig, 0.5, 9.0)
    _foremast(rig)
    _gear(rig, paint)


def _foremast(rig: Ironwork) -> None:
    """The mast on a trawler's whaleback, stayed to the stem, with the derrick that
    lands the catch, and the rail round it.
    """
    fore = np.array([0.0, 4.4, 3.35])
    truck = np.array([0.0, 4.2, 10.4])
    spar(rig.faces, fore, truck, 0.26, 0.14, WHITE)
    _line(rig, truck - up(0.6), np.array([0.0, 7.2, 3.9]))
    for side in (-1.0, 1.0):
        _line(rig, truck - up(0.6), np.array([side * 2.3, 2.6, 3.3]))
    rig.bar(fore + up(1.2), np.array([1.2, 1.2, 7.4]), 0.16, YELLOW)
    _line(rig, truck - up(1.0), np.array([1.2, 1.2, 7.4]))
    for up_m in (8.6, 9.6):
        at = np.array([0.0, 4.25, up_m])
        for x_m in (-0.3, 0.3):
            lamp = at + np.array([x_m, 0.1, 0.0])
            rig.bar(lamp, lamp + up(0.3), 0.2, BLACK, 8)
    bow = [(s.at, s.wide, s.rail_m) for s in TRAWLER.stations if s.at >= 0.5]
    for side in (-1.0, 1.0):
        reach = TRAWLER.beam_m / 2 - 0.12
        _railed(
            rig,
            [(side * w * reach, a * (TRAWLER.long_m / 2 - 0.12), z) for a, w, z in bow],
        )


def _gear(rig: Ironwork, paint: Rgb) -> None:
    """A trawler's winch, nets heaped at the sides and fenders along the rail."""
    winch = np.array([0.0, 1.0, TRAWLER.deck_m + 0.55])
    half = np.array([1.4, 0.0, 0.0])
    spar(rig.faces, winch - half, winch + half, 0.75, 0.75, paint)
    for side in (-1.0, 1.0):
        for k in range(5):
            heap = np.array([side * 2.95, -0.7 + 0.42 * k, 2.15 + 0.12 * (k % 2)])
            low = heap - np.array([side * 0.25, 0.0, 1.0])
            spar(rig.faces, low, heap, 0.5, 0.42, NET, 8, Part.TRIM)
        for y_m, rgb in ((-5.6, ORANGE), (-3.0, WHITE), (3.6, ORANGE)):
            x_m = side * (_half_m(TRAWLER, y_m) + 0.22)
            _ball(rig, np.array([x_m, y_m, 1.2]), 0.5, rgb)
            _line(
                rig, np.array([x_m, y_m, 1.4]), np.array([x_m - side * 0.25, y_m, 2.4])
            )


def _goalpost(rig: Ironwork, y_m: float, top_m: float) -> None:
    """Two posts and a beam across the deck, braced, a boom folded up on either side."""
    foot_m = TRAWLER.deck_m
    left, right = (np.array([x, y_m, 0.0]) for x in (-2.5, 2.5))
    for foot, over in ((left, right), (right, left)):
        inward = np.sign(over[0]) * 0.35
        head = foot + np.array([inward, 0.0, top_m])
        spar(rig.faces, foot + up(foot_m), head, 0.26, 0.2, WHITE)
        across = over + np.array([-inward, 0.0, 0.0])
        rig.bar(
            foot + np.array([inward / 2, 0.02 * inward, 5.4]),
            across + up(8.7),
            0.14,
            WHITE,
        )
        side = -np.sign(over[0])
        boom = (
            foot + np.array([side * 0.45, 0.35, 2.4]),
            head + np.array([side * 0.5, 0.9, -0.4]),
        )
        rig.bar(*boom, 0.18, WHITE)
        _line(rig, boom[1], head)
        block = head - np.array([side * 0.3, 0.0, 0.5])
        _ball(rig, block, 0.35, YELLOW)
        _line(rig, block, np.array([side * 0.9, 1.0, foot_m + 0.9]))
        rig.bar(head, np.array([side * 1.0, -1.4, 5.95]), 0.14, WHITE)
    beam = np.array([2.6, 0.0, 0.0])
    middle = np.array([0.0, y_m, top_m])
    rig.bar(middle - beam, middle + beam, 0.24, WHITE)


def _potter(rig: Ironwork, paint: Rgb, stripe: Rgb) -> None:
    """A small open boat: a cuddy at the bow, a wheelhouse to port and pots aft."""
    bands = [(0.12, BOOT), (0.72, paint), (0.8, stripe), (1.0, paint)]
    _hulled(rig, POTTER, bands, ALLOY, WHITE)
    _lidded(rig, POTTER, (0.3, 1.0), WHITE, WHITE)
    foot, head = (
        _plan((-1.35, 0.55), (-0.35, y_m), cut_m)
        for y_m, cut_m in ((1.35, 0.3), (1.15, 0.25))
    )
    glass, up_m = (0.52, 0.88), (POTTER.deck_m, 2.75)
    roof_m = _house(rig, foot, head, up_m, WHITE, WHITE, glass, 0.7)
    mast = np.array([-0.4, 0.1, roof_m])
    spar(rig.faces, mast, mast + up(1.7), 0.1, 0.06, ALLOY, 8)
    _radar(rig, np.array([-0.4, 0.7, roof_m]), 0.7)
    _aerial(rig, np.array([-1.1, 0.0, roof_m]), 2.4)
    hauler = np.array([1.35, 0.9, POTTER.deck_m])
    rig.bar(hauler, hauler + up(1.7), 0.12, STEEL)
    rig.bar(hauler + up(1.7), hauler + np.array([0.45, 0.0, 1.75]), 0.1, STEEL)
    wheel(
        rig.faces,
        hauler + np.array([0.45, 0.0, 1.45]),
        np.array([0, 1.0, 0]),
        (0.4, 0.12),
    )
    for i, x_m in enumerate((-1.0, -0.33, 0.34, 1.0)):
        for y_m in (-3.3, -2.6, -1.9):
            for up_m in (0.0, 0.45)[: 1 + (i % 3 != 0)]:
                _pot(rig, np.array([x_m, y_m, POTTER.deck_m + up_m]))
    for side in (-1.0, 1.0):
        for y_m, rgb in ((-2.4, ORANGE), (0.4, WHITE)):
            x_m = side * (_half_m(POTTER, y_m) + 0.14)
            _ball(rig, np.array([x_m, y_m, 0.6]), 0.32, rgb)


def _pot(rig: Ironwork, foot: np.ndarray) -> None:
    """A creel: a net over hoops. Judgement: sized by eye."""
    half = np.array([0.3, 0.0, 0.0])
    middle = foot + up(0.2)
    spar(rig.faces, middle - half, middle + half, 0.4, 0.4, NET, 7, Part.TRIM)
    for x_m in (-0.29, 0.0, 0.29):
        hoop = middle + np.array([x_m, 0.0, 0.0])
        rib = np.array([0.02, 0.0, 0.0])
        spar(rig.faces, hoop - rib, hoop + rib, 0.44, 0.44, BLACK, 7, Part.TRIM)
