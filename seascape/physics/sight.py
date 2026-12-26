"""What hills hide from an eye."""

import math
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np

# Judgement: the most bearings and ranges a skyline samples. Fewer keep more plants the
# hills hide, more slow the build. Bearings 28 m apart, 9 km off, miss gaps under 20 m.
FINEST = (2048, 512)


class Hill(NamedTuple):
    """Ground on an even grid in its own frame, `land`."""

    x_m: np.ndarray
    """(N,), along `land`'s +X."""
    y_m: np.ndarray
    """(M,), along its +Y."""
    z_m: np.ndarray
    """(N, M), in world."""
    centre_m: tuple[float, float]
    """`land`'s origin, in world."""
    R_world_land: np.ndarray
    """(2, 2), in the horizontal plane."""

    @property
    def cell_m(self) -> float:
        """The grid's shorter step."""
        return float(min(self.x_m[1] - self.x_m[0], self.y_m[1] - self.y_m[0]))

    def under(self, p_world: np.ndarray) -> np.ndarray:
        """The lowest corner of the grid's cell at each of `p_world` (..., 2), so never
        over the ground there; -inf off the grid.
        """
        z_m = self.z_m
        lowest_m = np.min([z_m[:-1, :-1], z_m[1:, :-1], z_m[:-1, 1:], z_m[1:, 1:]], 0)
        steps_m = self.x_m[1] - self.x_m[0], self.y_m[1] - self.y_m[0]
        p_land = (p_world - self.centre_m) @ self.R_world_land
        cell = np.floor((p_land - (self.x_m[0], self.y_m[0])) / steps_m).astype(int)
        on = np.all((cell >= 0) & (cell < lowest_m.shape), axis=-1)
        found_m = np.full(on.shape, -np.inf)
        found_m[on] = lowest_m[tuple(cell[on].T)]
        return found_m


class Skyline:
    """How steeply an eye, (3,) in world, must look up to clear `hills`, by bearing and
    range.
    """

    def __init__(self, eye: np.ndarray, hills: Sequence[Hill]) -> None:
        self.eye = eye
        cell_m = min(hill.cell_m for hill in hills)
        corners = [
            hill.centre_m + np.array([x, y]) @ hill.R_world_land.T - eye[:2]
            for hill in hills
            for x in hill.x_m[[0, -1]]
            for y in hill.y_m[[0, -1]]
        ]
        far_m = max(np.hypot(*corner) for corner in corners)
        bearings = min(math.ceil(2 * math.pi * far_m / cell_m), FINEST[0])
        self.ranges_m = np.linspace(
            cell_m, far_m, min(math.ceil(far_m / cell_m), FINEST[1]), dtype=np.float32
        )
        way = 2 * math.pi * np.arange(bearings, dtype=np.float32)[:, None] / bearings
        p_world = np.stack(
            [np.sin(way) * self.ranges_m, np.cos(way) * self.ranges_m], -1
        )
        ground_m = np.max([hill.under(p_world + eye[:2]) for hill in hills], axis=0)
        slope = np.maximum.accumulate((ground_m - eye[2]) / self.ranges_m, axis=1)
        self.slope = np.minimum(slope, np.roll(slope, -1, axis=0))

    def clears(self, points: np.ndarray) -> np.ndarray:
        """Which `points` (..., 3), in world, the eye sees over the hills. It errs
        to yes, but for gaps narrower than its bearings.
        """
        east_m, north_m, up_m = np.moveaxis(points - self.eye, -1, 0)
        range_m = np.maximum(np.hypot(east_m, north_m), self.ranges_m[0])
        bearings, ranges = self.slope.shape
        turn = np.arctan2(east_m, north_m) / (2 * math.pi) % 1.0
        step_m = self.ranges_m[1] - self.ranges_m[0]
        i = (turn * bearings).astype(int) % bearings
        j = ((range_m - self.ranges_m[0]) / step_m).astype(int)
        return up_m / range_m >= self.slope[i, np.minimum(j, ranges - 1)]
