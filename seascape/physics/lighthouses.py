"""The shape of a lighthouse: stages one on another, under a lantern."""

import math
from collections.abc import Sequence
from itertools import pairwise
from typing import Literal, NamedTuple

import numpy as np

from seascape.physics.buildings import (
    IRON,
    RAIL_M,
    SLAB_M,
    WHITE,
    Facade,
    Faces,
    Part,
    Rgb,
)

type Paint = Literal["white", "red", "blue", "black", "stone"]
type Sides = Literal[4, 8, 24]

# Judgement: fresh gloss paint and glazed tile, linear, by the look of photographs.
PAINTS: dict[Paint, Rgb] = {
    "white": WHITE,
    "red": (0.45, 0.03, 0.03),
    "blue": (0.05, 0.08, 0.32),
    "black": (0.025, 0.025, 0.028),
    "stone": (0.33, 0.3, 0.24),
}
# Judgement: a cornerstone's width, on sides at least three times as wide.
CORNERSTONE_M = 0.9
# Judgement: a window's width and height, in stages from this tall up.
WINDOW_M, WINDOWED_M = (0.6, 1.1), 3.0
# Judgement: the lantern roof's overhang, and its dome as (share of its width, of its
# height).
OVERHANG_M = 0.15
DOME = ((1.0, 0.0), (0.88, 0.35), (0.6, 0.65), (0.25, 0.82), (0.08, 0.86), (0.08, 1.0))
# Judgement: whitewashed every few years, and out in every storm.
WORN = 0.35


class Stage(NamedTuple):
    """Part of the shaft, up to `to_m` over the foot, `foot_m` wide at its bottom and
    `head_m` at its top, with a railed gallery `gallery_m` wide on top where not 0.
    """

    to_m: float
    foot_m: float
    head_m: float
    paint: Paint
    gallery_m: float = 0.0


class Tower(NamedTuple):
    """A lighthouse from its foot up. Widths are across its sides, 24 for a round one.

    `corners` are of bare stone where `cornerstones`. The lantern is `lantern_m` wide,
    glass from the last stage up to `glass_m` and a roof in `roof` up to `height_m`.
    """

    sides: Sides
    stages: tuple[Stage, ...]
    lantern_m: float
    glass_m: float
    height_m: float
    roof: Paint
    cornerstones: bool = False


def ring(sides: int, width_m: float) -> np.ndarray:
    """(sides, 2), anticlockwise about the origin, its first side toward +Y."""
    turn = math.pi / 2 + math.pi / sides * (2 * np.arange(sides) - 1)
    out_m = width_m / 2 / math.cos(math.pi / sides)
    return out_m * np.c_[np.cos(turn), np.sin(turn)]


def grown(tower: Tower) -> Faces:
    """`tower` about the origin, its front to +Y."""
    faces = Faces(worn=WORN)
    low_m = 0.0
    for stage in tower.stages:
        _stage(faces, tower, stage, low_m)
        low_m = stage.to_m
    _lantern(faces, tower, low_m)
    return faces


def _stage(faces: Faces, tower: Tower, stage: Stage, low_m: float) -> None:
    sides, high_m, rgb = tower.sides, stage.to_m, PAINTS[stage.paint]
    foot, head = ring(sides, stage.foot_m), ring(sides, stage.head_m)
    edges = zip(foot, np.roll(foot, -1, 0), np.roll(head, -1, 0), head, strict=True)
    for corners in edges:
        for (start, stop), of in _strips(corners, tower.cornerstones, rgb):
            a, b, c, d = corners
            plan = (_along(a, b, start), _along(a, b, stop))
            plan += (_along(d, c, stop), _along(d, c, start))
            heights = (low_m, low_m, high_m, high_m)
            face = [(*p, z) for p, z in zip(plan, heights, strict=True)]
            faces.add(face, Part.TRIM, of)
    faces.add([(*p, high_m) for p in head], Part.TRIM, rgb)
    if high_m - low_m > WINDOWED_M:
        # Judgement: a window on each of four sides, where a stair climbs past.
        for i in range(0, sides, sides // 4):
            edge = [i, (i + 1) % sides]
            _window(faces, foot[edge], head[edge], low_m, high_m)
    if stage.gallery_m > 0.0:
        _gallery(faces, ring(sides, stage.gallery_m), high_m, rgb)


def _along(a: np.ndarray, b: np.ndarray, share: float) -> np.ndarray:
    return a + share * (b - a)


def _strips(
    corners: Sequence[np.ndarray], cornerstones: bool, rgb: Rgb
) -> list[tuple[tuple[float, float], Rgb]]:
    """The shares of a side between its cornerstones, and each strip's colour."""
    edge = CORNERSTONE_M / math.dist(corners[0], corners[1])
    if not cornerstones or edge > 1 / 3:
        return [((0.0, 1.0), rgb)]
    stone = PAINTS["stone"]
    colours = (stone, rgb, stone)
    return list(zip(pairwise((0.0, edge, 1.0 - edge, 1.0)), colours, strict=True))


def _window(
    faces: Faces, foot: np.ndarray, head: np.ndarray, low_m: float, high_m: float
) -> None:
    """A pane halfway up a side, whose edge runs along `foot`, (2, 2), and `head`."""
    wide_m, tall_m = WINDOW_M
    middle_m = (low_m + high_m) / 2
    along = (foot[1] - foot[0]) / math.dist(*foot)
    # Judgement: 4 cm off the wall keeps the two from sharing a plane.
    out = np.array([along[1], -along[0]]) * 0.04
    corners = []
    for z_m, side in ((-1, -1), (-1, 1), (1, 1), (1, -1)):
        up_m = middle_m + z_m * tall_m / 2
        share = (up_m - low_m) / (high_m - low_m)
        at = _along(foot.mean(0), head.mean(0), share)
        corners.append((*(at + side * along * wide_m / 2 + out), up_m))
    bays = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    pane = Facade(width=0.7, height=0.8)
    faces.add(corners, Part.WALL, PAINTS["stone"], bays, pane)


def _gallery(faces: Faces, plan: np.ndarray, floor_m: float, rgb: Rgb) -> None:
    """A slab under rails whose `bays` are metres along and up."""
    faces.add([(*p, floor_m - SLAB_M) for p in plan[::-1]], Part.TRIM, rgb)
    faces.box(plan, floor_m - SLAB_M, floor_m + 0.01, rgb)
    for a, b in zip(plan, np.roll(plan, -1, 0), strict=True):
        wide_m, low, high = math.dist(a, b), floor_m, floor_m + RAIL_M
        corners = [(*a, low), (*b, low), (*b, high), (*a, high)]
        metres = [(0.0, 0.0), (wide_m, 0.0), (wide_m, RAIL_M), (0.0, RAIL_M)]
        faces.add(corners, Part.RAIL, IRON, metres)


def _lantern(faces: Faces, tower: Tower, low_m: float) -> None:
    # Judgement: a lantern is round or many-sided on any tower.
    sides = max(tower.sides, 8)
    plan, rgb = ring(sides, tower.lantern_m), PAINTS[tower.roof]
    glazed = Facade(width=0.86, height=0.9)
    for i, (a, b) in enumerate(zip(plan, np.roll(plan, -1, 0), strict=True)):
        corners = [(*a, low_m), (*b, low_m), (*b, tower.glass_m), (*a, tower.glass_m)]
        bays = [(i, 0.0), (i + 1.0, 0.0), (i + 1.0, 1.0), (i, 1.0)]
        faces.add(corners, Part.WALL, rgb, bays, glazed)
    eaves = ring(sides, tower.lantern_m + 2 * OVERHANG_M)
    faces.add([(*p, tower.glass_m) for p in eaves[::-1]], Part.TRIM, rgb)
    rise_m = tower.height_m - tower.glass_m
    rings = [(wide * eaves, tower.glass_m + up * rise_m) for wide, up in DOME]
    for low, high in pairwise(rings):
        faces.band(low, high, Part.TRIM, rgb)
    faces.add([(*p, tower.height_m) for p in rings[-1][0]], Part.TRIM, rgb)
