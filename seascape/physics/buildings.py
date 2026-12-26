"""The shape of a town's buildings and piers, raised from their outlines."""

import math
from typing import Literal, NamedTuple

import cv2
import numpy as np

from seascape.physics.houses import Part

type Kind = Literal["house", "block", "shed", "church", "tower", "pier"]

# Judgement: a gable spans no more than this, over a plan that fills its rectangle this
# far, on walls no taller than this; anything wider, taller or more broken up is flat.
GABLE_M = 17.0
GABLED_WALLS_M = 18.0
RECTANGULAR = 0.78
PITCH_RAD = (0.45, 0.8)


class Footprint(NamedTuple):
    """Where a structure stands, and how tall.

    `outline_m` is its corners (N, 2) in world, anticlockwise from above. Its walls rise
    `height_m` from `ground_m`, its floor's height in world, and run down to `foot_m`.
    """

    outline_m: np.ndarray
    ground_m: float
    foot_m: float
    height_m: float
    kind: Kind


class Face(NamedTuple):
    """Corners (N, 3) in world, anticlockwise seen from outside, and what they are of.

    `wall_m` (N, 2) is each corner's place on its wall: along it, and up from the floor.
    """

    part: Part
    corners_m: np.ndarray
    wall_m: np.ndarray


def raised(footprint: Footprint, rng: np.random.Generator) -> list[Face]:
    """A structure's walls and its roof or deck, gabled along its longer side where it
    is narrow, low and near enough a rectangle.
    """
    outline = footprint.outline_m
    origin = outline[0]
    (middle, size, turn_deg) = cv2.minAreaRect((outline - origin).astype(np.float32))
    long_m, short_m = max(size), min(size)
    x, y = (outline - origin).T
    area_m2 = float(x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2
    gabled = (
        footprint.kind in ("house", "block", "shed", "church")
        and short_m < GABLE_M
        and footprint.height_m <= GABLED_WALLS_M
        and area_m2 > RECTANGULAR * long_m * short_m
    )
    if not gabled:
        top = footprint.ground_m + footprint.height_m
        return [*_walls(footprint, outline), _level(outline, top)]
    turn = math.radians(turn_deg) + (math.pi / 2 if size[1] > size[0] else 0.0)
    along = np.array([math.cos(turn), math.sin(turn)]) * long_m / 2
    out = np.array([-math.sin(turn), math.cos(turn)]) * short_m / 2
    centre = origin + middle
    plan = centre + np.array([-along - out, along - out, along + out, out - along])
    eaves = footprint.ground_m + footprint.height_m
    ridge = eaves + short_m / 2 * math.tan(rng.uniform(*PITCH_RAD))
    a, b, c, d = (np.array([*corner, eaves]) for corner in plan)
    aft, fore = (np.array([*(centre + s * along), ridge]) for s in (-1.0, 1.0))
    roof = [[a, b, fore, aft], [c, d, aft, fore]]
    ends = [[b, c, fore], [d, a, aft]]
    return [
        *_walls(footprint, plan),
        *(_plain(Part.ROOF, corners) for corners in roof),
        *(_plain(Part.WALL, corners) for corners in ends),
    ]


def _walls(footprint: Footprint, plan: np.ndarray) -> list[Face]:
    foot = footprint.foot_m
    top = footprint.ground_m + footprint.height_m
    low, high = foot - footprint.ground_m, footprint.height_m
    faces = []
    for a, b in zip(plan, np.roll(plan, -1, axis=0), strict=True):
        long = math.dist(a, b)
        corners = np.array([[*a, foot], [*b, foot], [*b, top], [*a, top]])
        wall = np.array([[0.0, low], [long, low], [long, high], [0.0, high]])
        faces.append(Face(Part.WALL, corners, wall))
    return faces


def _level(plan: np.ndarray, up_m: float) -> Face:
    return _plain(Part.ROOF, np.column_stack([plan, np.full(len(plan), up_m)]))


def _plain(part: Part, corners: np.ndarray | list[np.ndarray]) -> Face:
    """A face with no windows: all of it at its wall's floor."""
    return Face(part, np.asarray(corners), np.zeros((len(corners), 2)))
