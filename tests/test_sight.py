import math

import numpy as np
import pytest

from seascape import angles
from seascape.physics.sight import Hill, Skyline

EYE = np.array([0.0, 0.0, 5.0])


def _ridge(range_m: float, bearing_deg: float) -> Hill:
    """A 20 m high wall 400 m long, square to its bearing."""
    y_m = np.arange(-30.0, 31.0, 5.0)
    x_m = np.arange(-200.0, 201.0, 5.0)
    east, north, _ = range_m * angles.direction(bearing_deg, 0.0)
    return Hill(
        x_m,
        y_m,
        np.tile(np.where(np.abs(y_m) < 15.0, 20.0, 0.0), (len(x_m), 1)),
        (float(east), float(north)),
        angles.turned(bearing_deg, 0.0)[:2, :2],
    )


def _at(range_m: float, bearing_deg: float, up_m: float) -> np.ndarray:
    return np.array([*(range_m * angles.direction(bearing_deg, 0.0))[:2], up_m])


@pytest.mark.parametrize("bearing_deg", [0.0, 40.0, 215.0])
def test_a_ridge_hides_what_stands_behind_it(bearing_deg: float) -> None:
    line = Skyline(EYE, [_ridge(1500.0, bearing_deg), _ridge(500.0, bearing_deg)])
    hidden = [_at(1000.0, bearing_deg + turn, 10.0) for turn in (-15.0, 0.0, 15.0)]
    clear = [
        _at(1000.0, bearing_deg, 60.0),
        _at(400.0, bearing_deg, 10.0),
        _at(1000.0, bearing_deg + 40.0, 10.0),
    ]
    assert not line.clears(np.array(hidden)).any()
    assert line.clears(np.array(clear)).all()


@pytest.mark.parametrize("eye", [(0.0, -900.0, 5.0), (40.0, 0.0, None)])
def test_rough_ground_hides_nothing_in_sight(
    eye: tuple[float, float, float | None],
) -> None:
    rng = np.random.default_rng(0)
    x_m, y_m = np.arange(-400.0, 401.0, 5.0), np.arange(-150.0, 151.0, 5.0)
    rolling = 20.0 * np.sin(x_m[:, None] / 40.0) * np.cos(y_m / 30.0)
    z_m = rolling + rng.uniform(0.0, 4.0, rolling.shape)
    hill = Hill(x_m, y_m, z_m, (0.0, 0.0), np.eye(2))

    def ground(east_m: np.ndarray, north_m: np.ndarray) -> np.ndarray:
        """Bilinear, and under every point off the grid."""
        i, j = (east_m - x_m[0]) / 5.0, (north_m - y_m[0]) / 5.0
        a, b = np.floor(i).astype(int), np.floor(j).astype(int)
        on = (a >= 0) & (b >= 0) & (a < len(x_m) - 1) & (b < len(y_m) - 1)
        a, b = np.where(on, a, 0), np.where(on, b, 0)
        s, t = i - a, j - b
        up_m = (1 - s) * ((1 - t) * z_m[a, b] + t * z_m[a, b + 1])
        up_m += s * ((1 - t) * z_m[a + 1, b] + t * z_m[a + 1, b + 1])
        return np.where(on, up_m, -math.inf)

    east_m, north_m, up_m = eye
    if up_m is None:
        up_m = 3.0 + float(ground(np.array(east_m), np.array(north_m)))
    at = np.array([east_m, north_m, up_m])
    feet = rng.uniform((-390.0, -140.0), (390.0, 140.0), (3000, 2))
    tops = np.column_stack([feet, ground(*feet.T) + rng.uniform(1.0, 15.0, 3000)])
    # Judgement: a step under half a metre on the longest line.
    along = np.linspace(0.0, 1.0, 3000)[:, None]
    lines = [at + along * (top - at) for top in tops]
    seen = np.array([np.all(p[:, 2] >= ground(p[:, 0], p[:, 1])) for p in lines])
    kept = Skyline(at, [hill]).clears(tops)
    assert not np.any(seen & ~kept)
    # Judgement: most of what is hidden is found.
    assert np.mean(~kept) > 0.5 * np.mean(~seen)
