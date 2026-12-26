"""The shape of a shore's houses: walls, windows and a gabled roof."""

import math
from enum import IntEnum

import numpy as np

# Judgement: a house's plan, down to a boathouse's, long side and short, its walls'
# height and its roof's pitch.
LONG_M, SHORT_M, WALL_M = (3.0, 9.0), (2.5, 6.0), (2.2, 3.5)
PITCH_RAD = (math.radians(25.0), math.radians(45.0))
# Judgement: the eaves overhang, and the walls run on into sloping ground.
EAVES_M = 0.4
FOOTING_M = 4.0
# Judgement: a window's size, its sill's height, its closest neighbour and its stand off
# the wall, which keeps the two from sharing a plane.
WINDOW_M, SILL_M, WINDOW_SPACING_M, PROUD_M = (1.1, 1.3), 0.8, 2.6, 0.03
TALLEST_M = WALL_M[1] + SHORT_M[1] / 2 * math.tan(PITCH_RAD[1])


class Part(IntEnum):
    """What a face is of."""

    WALL = 0
    ROOF = 1
    WINDOW = 2


def shape(rng: np.random.Generator) -> list[tuple[Part, np.ndarray]]:
    """A house's faces, each its corners (N, 3), anticlockwise seen from outside.

    In its own frame: +X along the ridge, +Y out of a long wall and +Z up, from the
    middle of its floor. Its two sides are one turned half way about +Z.
    """
    half_x, half_y = (rng.uniform(*size) / 2 for size in (LONG_M, SHORT_M))
    wall, slope = rng.uniform(*WALL_M), math.tan(rng.uniform(*PITCH_RAD))
    ridge, eaves = wall + half_y * slope, wall - EAVES_M * slope
    foot = -FOOTING_M
    wide, top = WINDOW_M[0] / 2, SILL_M + WINDOW_M[1]
    count = int(2 * half_x // WINDOW_SPACING_M)
    faces = []
    for x, y, s in ((half_x, half_y, 1.0), (-half_x, -half_y, -1.0)):
        ex, ey = x + s * EAVES_M, y + s * EAVES_M
        long = [(x, y, foot), (-x, y, foot), (-x, y, wall), (x, y, wall)]
        end = [(x, -y, foot), (x, y, foot), (x, y, wall), (x, 0, ridge), (x, -y, wall)]
        roof = [(ex, ey, eaves), (-ex, ey, eaves), (-ex, 0, ridge), (ex, 0, ridge)]
        faces += [(Part.WALL, long), (Part.WALL, end), (Part.ROOF, roof)]
        out = y + s * PROUD_M
        for i in range(count):
            at = (i - (count - 1) / 2) * WINDOW_SPACING_M
            a, b = at + s * wide, at - s * wide
            corners = [(a, out, SILL_M), (b, out, SILL_M), (b, out, top), (a, out, top)]
            faces.append((Part.WINDOW, corners))
    return [(part, np.array(corners, dtype=float)) for part, corners in faces]
