"""The shape of a palm: a bare trunk, and one crown of arching fronds at its top."""

from collections.abc import Mapping
from typing import Literal, NamedTuple

import numpy as np

from seascape.physics.trees import CROWN_SHARE, GOLDEN_RAD, Rgba, Tree, unit

type PalmName = Literal["date", "fan"]

# Judgement: a frond's arc in 8 straight pieces, and a trunk's rings and sides.
PIECES = 8
RINGS = 120
SIDES = 12
# Judgement: how far a frond strays from its place in the crown, and leans off level.
STRAY_RAD = 0.2


class Palm(NamedTuple):
    """A kind of palm, in metres. Judgement where no source is named beside it, by eye
    on photographs of Cascais.

    Attributes:
        trunk_m: Its height up to the fronds, over a row's palms.
        radius_m: The trunk's, from the foot to the fronds.
        fronds: Living ones, and dead ones hanging under them.
        frond_m: A frond's length, its stalk and a fan's blade included.
        rise_rad: How steep the youngest and the oldest living frond leave the trunk.
        bend_rad: How far a level frond's tip bends down from there.
        stalk: The bare share of a frond.
        leaflets: On each side of a frond, or half a fan's.
        leaflet_m: Their length and width.
        fan: Whether they spread from the stalk's end, not along it.
        leaf_rgb: Visible reflectance, linear RGB, of the darkest and the lightest.
        bark_rgb: The same.
        passed: A leaflet's transmittance over all it does not absorb.
    """

    trunk_m: tuple[float, float]
    radius_m: tuple[tuple[float, float], ...]
    fronds: tuple[int, int]
    frond_m: float
    rise_rad: tuple[float, float]
    bend_rad: float
    stalk: float
    leaflets: int
    leaflet_m: tuple[float, float]
    fan: bool
    leaf_rgb: tuple[Rgba, Rgba]
    bark_rgb: tuple[Rgba, Rgba]
    passed: float


PALMS: Mapping[PalmName, Palm] = {
    # Phoenix canariensis, the Canary Island date palm. Fronds up to 20 feet long, their
    # leaflets 12 to 18 inches:
    # https://dendro.cnre.vt.edu/dendrology/syllabus/factsheet.cfm?ID=597. Judgement:
    # shorter fronds and more than its 50 of them, for the bay's dense round crowns.
    "date": Palm(
        trunk_m=(6.5, 9.0),
        radius_m=((0.0, 0.5), (0.06, 0.38), (0.85, 0.34), (0.94, 0.5), (1.0, 0.35)),
        fronds=(110, 6),
        frond_m=4.2,
        rise_rad=(1.45, -0.4),
        bend_rad=0.85,
        stalk=0.12,
        leaflets=85,
        leaflet_m=(0.42, 0.05),
        fan=False,
        leaf_rgb=((0.07, 0.095, 0.025, 1.0), (0.17, 0.2, 0.055, 1.0)),
        bark_rgb=((0.07, 0.055, 0.04, 1.0), (0.17, 0.14, 0.1, 1.0)),
        passed=0.25,
    ),
    # Washingtonia robusta, the Mexican fan palm. Its trunk is 1 m across at the foot
    # and 0.3 m near the top, with dry leaves left hanging under the crown:
    # https://www.monaconatureencyclopedia.com/washingtonia-robusta/?lang=en
    "fan": Palm(
        trunk_m=(10.0, 16.0),
        radius_m=((0.0, 0.5), (0.05, 0.3), (0.3, 0.2), (1.0, 0.15)),
        fronds=(38, 26),
        frond_m=2.1,
        rise_rad=(1.4, -0.5),
        bend_rad=0.7,
        stalk=0.5,
        leaflets=26,
        leaflet_m=(1.0, 0.07),
        fan=True,
        leaf_rgb=((0.045, 0.075, 0.02, 1.0), (0.12, 0.16, 0.05, 1.0)),
        bark_rgb=((0.1, 0.08, 0.06, 1.0), (0.24, 0.19, 0.13, 1.0)),
        passed=0.3,
    ),
}


class _Fronds(NamedTuple):
    """Each frond's arc: `points` (N, PIECES + 1, 3) from the crown's middle out, and
    the unit vectors `along`, `side` and `over` it at each, the same shape.
    """

    points: np.ndarray
    along: np.ndarray
    side: np.ndarray
    over: np.ndarray

    def at(self, share: np.ndarray) -> "_Fronds":
        """The arcs at `share` (M,) of their length instead."""
        place = np.clip(share, 0.0, 1.0) * PIECES
        i = np.minimum(place.astype(int), PIECES - 1)
        t = (place - i)[:, None]
        return _Fronds(*((1.0 - t) * a[:, i] + t * a[:, i + 1] for a in self))


def grow(palm: Palm, rng: np.random.Generator) -> Tree:
    """One `palm`, no two alike, in metres. Its dead fronds count as bark."""
    trunk_m = rng.uniform(*palm.trunk_m)
    points, faces, normals = _trunk(palm, trunk_m, rng)
    parts = [(points, faces, normals, False)]
    top = points[-1]
    living, dead = palm.fronds
    young, old = palm.rise_rad
    # Judgement: the dead hang all but straight down, 1.2 to 1.45 rad under level.
    for rise_rad, leafy in (
        (np.linspace(young, old, living), True),
        (np.linspace(-1.2, -1.45, dead), False),
    ):
        fronds = _arcs(palm, rise_rad, rng)
        for piece in (_stalks(fronds), _blades(palm, fronds, rng)):
            corners, normal = piece
            lit = unit((1 - CROWN_SHARE) * normal + CROWN_SHARE * unit(corners))
            order = np.arange(3 * len(corners)).reshape(-1, 3)
            # LWIR reads which side is in view: test_a_frond_faces_the_way_it_is_lit.
            edges = np.diff(corners, axis=1)
            facing = np.cross(edges[:, 0], edges[:, 1])
            away = (facing * normal[:, 0]).sum(axis=1) < 0.0
            order[away] = order[away, ::-1]
            parts.append(((corners + top).reshape(-1, 3), order, lit, leafy))
    first = np.cumsum([0, *(len(p) for p, *_ in parts[:-1])])
    return Tree(
        np.vstack([p for p, *_ in parts]),
        np.vstack([f + i for (_, f, *_), i in zip(parts, first, strict=True)]),
        np.vstack([n.reshape(-1, 3) for *_, n, _ in parts]),
        np.concatenate([np.full(len(f), leafy) for _, f, _, leafy in parts]),
    )


def _trunk(
    palm: Palm, tall_m: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A round trunk from the origin, closed by a point at its top, the last one."""
    up = np.linspace(0.0, 1.0, RINGS)
    radius_m = np.interp(up, *np.transpose(palm.radius_m))
    # Judgement: every other ring is the scar of a fallen frond, cut 0.03 of the radius
    # deep and facing 0.3 off level.
    scar = np.arange(RINGS) % 2
    radius_m *= 1.0 - 0.03 * scar
    tilt = np.column_stack([np.zeros((RINGS, 2)), 0.3 * (1.0 - 2.0 * scar)])
    # Judgement: a trunk strays 0.03 of its height off the plumb, and bends back.
    away = rng.uniform(0.0, 0.03) * tall_m * np.sin(up * np.pi * rng.uniform(0.5, 1.0))
    towards = rng.uniform(0.0, 2.0 * np.pi)
    middle = np.column_stack(
        [away * np.cos(towards), away * np.sin(towards), up * tall_m]
    )
    turn = np.linspace(0.0, 2.0 * np.pi, SIDES, endpoint=False)
    around = np.column_stack([np.cos(turn), np.sin(turn), np.zeros(SIDES)])
    points = (middle[:, None] + radius_m[:, None, None] * around).reshape(-1, 3)
    i = np.arange(SIDES)
    j = np.roll(i, -1)
    band = np.vstack([np.c_[i, j, j + SIDES], np.c_[i, j + SIDES, i + SIDES]])
    faces = (band + SIDES * np.arange(RINGS - 1)[:, None, None]).reshape(-1, 3)
    cap = np.c_[i, j, np.full(SIDES, SIDES)] + SIDES * (RINGS - 1)
    return (
        np.vstack([points, middle[-1]]),
        np.vstack([faces, cap]),
        np.vstack([unit(around + tilt[:, None]).reshape(-1, 3), [0.0, 0.0, 1.0]]),
    )


def _arcs(palm: Palm, rise_rad: np.ndarray, rng: np.random.Generator) -> _Fronds:
    """A frond for each `rise_rad`, bent by its weight: most where it lies level."""
    n = len(rise_rad)
    rise_rad = rise_rad + rng.normal(scale=STRAY_RAD / 2, size=n)
    turn = GOLDEN_RAD * np.arange(n) + rng.normal(scale=STRAY_RAD, size=n)
    out = np.column_stack([np.cos(turn), np.sin(turn), np.zeros(n)])[:, None]
    share = np.linspace(0.0, 1.0, PIECES + 1)
    # Judgement: the young stand stiff, and a blade bends most towards its tip.
    bend = palm.bend_rad * rng.uniform(0.7, 1.3, n) * (0.4 + 0.6 * np.cos(rise_rad))
    pitch = np.maximum(rise_rad[:, None] - bend[:, None] * share**1.4, -1.5)[..., None]
    up = np.array([0.0, 0.0, 1.0])
    along = np.cos(pitch) * out + np.sin(pitch) * up
    over = np.cos(pitch) * up - np.sin(pitch) * out
    side = np.cross(along, over)
    roll = rng.normal(scale=STRAY_RAD, size=n)[:, None, None]
    side, over = (
        np.cos(roll) * side + np.sin(roll) * over,
        np.cos(roll) * over - np.sin(roll) * side,
    )
    long_m = palm.frond_m * (palm.stalk if palm.fan else 1.0)
    step_m = long_m / PIECES * rng.uniform(0.85, 1.1, n)[:, None, None]
    steps = step_m * (along[:, 1:] + along[:, :-1]) / 2
    points = np.concatenate([np.zeros((n, 1, 3)), np.cumsum(steps, axis=1)], axis=1)
    # Judgement: a frond leaves from 0.7 of the way to the trunk's rim.
    return _Fronds(points + 0.7 * palm.radius_m[-1][1] * out, along, side, over)


def _stalks(fronds: _Fronds) -> tuple[np.ndarray, np.ndarray]:
    """Each frond's stalk, a ribbon: its triangles (N, 3, 3) and their normals."""
    # Judgement: 0.09 m wide where it leaves the trunk, 0.015 m at its end.
    half_m = np.linspace(0.045, 0.0075, PIECES + 1)[:, None]
    left, right = (
        fronds.points - half_m * fronds.side,
        fronds.points + (half_m * fronds.side),
    )
    one = np.stack([left[:, :-1], right[:, :-1], right[:, 1:]], axis=2)
    two = np.stack([left[:, :-1], right[:, 1:], left[:, 1:]], axis=2)
    over = np.broadcast_to(fronds.over[:, :-1, None], one.shape)
    return (
        np.concatenate([one, two]).reshape(-1, 3, 3),
        np.concatenate([over, over]).reshape(-1, 3, 3),
    )


def _blades(
    palm: Palm, fronds: _Fronds, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Each frond's leaflets: their triangles (N, 3, 3) and their normals."""
    long_m, wide_m = palm.leaflet_m
    sides = np.repeat([-1.0, 1.0], palm.leaflets)
    share = np.tile((np.arange(palm.leaflets) + 0.5) / palm.leaflets, 2)
    if palm.fan:
        base = fronds.at(np.ones(len(share)))
        # Judgement: a fan opens 2.4 rad to each side, its outer segments shorter.
        splay = 2.4 * share
        length_m = long_m * (1.0 - 0.45 * share**2)
        fold = 0.25
    else:
        base = fronds.at(palm.stalk + (1.0 - palm.stalk) * share)
        # Judgement: leaflets stand 1.2 rad off a frond's foot and 0.35 off its tip, and
        # are longest in the middle.
        splay = 1.2 - 0.85 * share
        length_m = long_m * np.sin(np.pi * (0.15 + 0.7 * share)) ** 0.6
        fold = 0.35
    shape = base.points.shape[:2]
    splay = splay + rng.normal(scale=0.06, size=shape)
    length_m = (length_m * rng.uniform(0.85, 1.1, shape))[..., None]
    across = sides[:, None] * base.side
    out = np.cos(splay)[..., None] * base.along + np.sin(splay)[..., None] * across
    out = unit(out + fold * np.sin(splay)[..., None] * base.over)
    edge = unit(np.cross(base.over, out)) * wide_m / 2
    # Judgement: a leaflet's end hangs under its weight, by a tenth of its length and a
    # fan's by three.
    hang = np.array([0.0, 0.0, 0.3 if palm.fan else 0.1])
    tip = base.points + length_m * (out - hang)
    normal = unit(base.over - 0.5 * fold * across)
    if palm.fan:
        # Judgement: a segment is widest 0.55 of the way out, where the fan splits.
        middle = base.points + 0.55 * length_m * out
        triangles = np.stack(
            [
                base.points,
                middle - edge,
                middle + edge,
                middle - edge,
                tip,
                middle + edge,
            ],
            axis=2,
        ).reshape(-1, 3, 3)
        normals = np.repeat(normal[:, :, None], 6, axis=2)
    else:
        triangles = np.stack([base.points - edge, base.points + edge, tip], axis=2)
        triangles = triangles.reshape(-1, 3, 3)
        normals = np.repeat(normal[:, :, None], 3, axis=2)
    return triangles, normals.reshape(-1, 3, 3)
