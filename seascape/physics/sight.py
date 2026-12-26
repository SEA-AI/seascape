"""What hills hide from an eye."""

import math
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np

# Judgement: the most a skyline is sampled, by bearing and by range. Wider land is
# sampled coarser than its own grid.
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

    def under(self, east_m: np.ndarray, north_m: np.ndarray) -> np.ndarray:
        """The ground's height at its sample nearest each point; -inf off the grid."""
        x_m, y_m = east_m - self.centre_m[0], north_m - self.centre_m[1]
        (xx, xy), (yx, yy) = self.R_world_land
        i = np.rint((x_m * xx + y_m * yx - self.x_m[0]) / np.diff(self.x_m[:2]))
        j = np.rint((x_m * xy + y_m * yy - self.y_m[0]) / np.diff(self.y_m[:2]))
        n, m = self.z_m.shape
        on = (i >= 0) & (i < n) & (j >= 0) & (j < m)
        found = np.full(east_m.shape, -np.inf, np.float32)
        found[on] = self.z_m[i[on].astype(int), j[on].astype(int)]
        return found


class Skyline:
    """How steeply an eye must look up to clear `hills`, by bearing and range."""

    def __init__(self, eye: np.ndarray, hills: Sequence[Hill]) -> None:
        """`eye` is (3,), in world."""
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
        east_m = eye[0] + np.sin(way) * self.ranges_m
        north_m = eye[1] + np.cos(way) * self.ranges_m
        ground_m = np.max([hill.under(east_m, north_m) for hill in hills], axis=0)
        slope = np.maximum.accumulate((ground_m - eye[2]) / self.ranges_m, axis=1)
        self.slope = np.minimum(slope, np.roll(slope, -1, axis=0))

    def clears(self, points: np.ndarray) -> np.ndarray:
        """Which `points` (..., 3), in world, the eye sees over the hills. Between
        samples it errs to yes.
        """
        east_m, north_m, up_m = np.moveaxis(points - self.eye, -1, 0)
        range_m = np.maximum(np.hypot(east_m, north_m), self.ranges_m[0])
        bearings, ranges = self.slope.shape
        turn = np.arctan2(east_m, north_m) / (2 * math.pi) % 1.0
        step_m = self.ranges_m[1] - self.ranges_m[0]
        nearer = ((range_m - self.ranges_m[0]) / step_m).astype(int) - 1
        i, j = (turn * bearings).astype(int) % bearings, np.minimum(nearer, ranges - 1)
        return (j < 0) | (up_m / range_m >= self.slope[i, j])
