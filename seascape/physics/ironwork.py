"""Plate, bars, ropes, rails, panes and tyres, which cranes and boats are made of."""

from collections.abc import Sequence
from itertools import pairwise
from typing import NamedTuple

import numpy as np

from seascape.physics.buildings import GLAZED, SPAR_SIDES, Faces, Part, Rgb, spar

# Judgement: linear RGB of bare steel, aluminium, rope and tyres, by the look of
# photographs.
STEEL: Rgb = (0.3, 0.31, 0.32)
ALLOY: Rgb = (0.42, 0.42, 0.41)
ROPE: Rgb = (0.05, 0.048, 0.045)
TYRE: Rgb = (0.022, 0.021, 0.02)
# Judgement: thicker than one rope, as it stands for several.
ROPE_M = 0.06


class Ironwork(NamedTuple):
    """Draws a part of a body: `R_body_part`, (3, 3), takes its right, ahead and up to
    the body's. Points, (3,), are in the body's frame, a box's bounds in the part's.
    """

    faces: Faces
    R_body_part: np.ndarray

    def at(self, right_m: float, ahead_m: float, up_m: float) -> np.ndarray:
        """A point of it, (3,), on the body."""
        return self.R_body_part @ np.array([right_m, ahead_m, up_m])

    def bar(
        self, a: np.ndarray, b: np.ndarray, wide_m: float, rgb: Rgb, sides: int = 6
    ) -> None:
        """A round bar between two points on the body."""
        spar(self.faces, a, b, wide_m, wide_m, rgb, sides)

    def rope(self, a: np.ndarray, b: np.ndarray, wide_m: float = ROPE_M) -> None:
        """A rope, greased against rust."""
        aged, self.faces.worn = self.faces.worn, 0.0
        self.bar(a, b, wide_m, ROPE, 4)
        self.faces.worn = aged

    def box(
        self,
        right_m: tuple[float, float],
        ahead_m: tuple[float, float],
        up_m: tuple[float, float],
        rgb: Rgb,
    ) -> None:
        """A closed box along the part's axes."""
        (x0, x1), (y0, y1) = sorted(right_m), sorted(ahead_m)
        plan = np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
        plan = plan @ self.R_body_part[:2, :2].T
        self.faces.band((plan, up_m[0]), (plan, up_m[1]), Part.IRON, rgb)
        self.faces.add([(*p, up_m[1]) for p in plan], Part.IRON, rgb)
        self.faces.add([(*p, up_m[0]) for p in plan[::-1]], Part.IRON, rgb)

    def pane(self, corners: Sequence[np.ndarray]) -> None:
        """Glass in a dark frame."""
        bays = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
        self.faces.add([p.tolist() for p in corners], Part.WALL, ALLOY, bays, GLAZED)

    def rail(self, ends: list[np.ndarray]) -> None:
        """A hand rail through `ends`, a post at each."""
        for up_m in (0.55, 1.1):
            for a, b in pairwise(ends):
                self.bar(a + up(up_m), b + up(up_m), 0.05, STEEL, 4)
        closed = len(ends) > 1 and np.array_equal(ends[0], ends[-1])
        for foot in ends[closed:]:
            self.bar(foot, foot + up(1.1), 0.06, STEEL, 4)


def up(up_m: float) -> np.ndarray:
    """`up_m` straight up, (3,)."""
    return np.array([0.0, 0.0, up_m])


def wheel(
    faces: Faces, middle: np.ndarray, axle: np.ndarray, size_m: tuple[float, float]
) -> None:
    """A tyre about `middle`, its (diameter, width) `size_m`, on the unit `axle`."""
    tall_m, wide_m = size_m
    half = axle * wide_m / 2
    spar(
        faces, middle - half, middle + half, tall_m, tall_m, TYRE, SPAR_SIDES, Part.TRIM
    )
    hub = axle * (wide_m / 2 + 0.03)
    spar(faces, middle - hub, middle + hub, tall_m / 2, tall_m / 2, STEEL, SPAR_SIDES)
