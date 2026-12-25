"""The shape of an island, a dome whose shore and hills are eroded by fractal noise, and
of its boulders.

Turcotte, Fractals and Chaos in Geology and Geophysics, 2nd ed., Cambridge, 1997, ch. 7:
the power of a topographic profile falls as wavenumber^-2, Brownian noise. An isotropic
surface with that profile has a 2D power density of wavenumber^-3.
"""

import numpy as np

# Judgement: the share of its height noise can take off an island, under 1. More breaks
# it into skerries; less leaves the bare dome.
EROSION = 0.8
# Judgement: how many splits shape a boulder.
SPLITS = 14


def fractal(
    shape: tuple[int, int], cell_m: float, outer_m: float, rng: np.random.Generator
) -> np.ndarray:
    """A periodic Brownian surface over `shape`, of zero mean and unit variance.

    Args:
        shape: Samples each way.
        cell_m: Between samples, both ways.
        outer_m: The longest relief: the spectrum is flat past it.
        rng: Its draws.
    """
    k = np.hypot(
        np.fft.fftfreq(shape[0], cell_m)[:, None],
        np.fft.rfftfreq(shape[1], cell_m)[None, :],
    )
    amplitude = np.maximum(k, 1.0 / outer_m) ** -1.5
    amplitude[0, 0] = 0.0
    surface = np.fft.irfft2(np.fft.rfft2(rng.standard_normal(shape)) * amplitude, shape)
    return surface / surface.std()


def island(
    width_m: float,
    depth_m: float,
    height_m: float,
    cell_m: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """An island in its own frame: its samples' x (N,) and y (M,), and its height over
    the sea there (N, M). It peaks at `height_m` and is under water outside the ellipse
    of `width_m` along x by `depth_m` along y.
    """
    # Odd, so one sample is the centre, where the dome stands clear of the noise.
    n, m = (2 * int(np.ceil(size / cell_m / 2)) + 1 for size in (width_m, depth_m))
    x_m = np.linspace(-width_m / 2, width_m / 2, n)
    y_m = np.linspace(-depth_m / 2, depth_m / 2, m)
    # The noise is periodic: a longer tile keeps one shore from repeating the other.
    noise = fractal((2 * n, 2 * m), cell_m, min(width_m, depth_m), rng)[:n, :m]
    dome = 1.0 - (2 * x_m[:, None] / width_m) ** 2 - (2 * y_m / depth_m) ** 2
    # The noise only takes away, so no shore lies outside the ellipse, and never all of
    # the summit, so some land always stands.
    eroded = dome - EROSION * np.clip(0.5 + noise / 4, 0.0, 1.0)
    return x_m, y_m, eroded * height_m / eroded.max()


def boulder_radius(ways: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """How far a split rock reaches along each unit vector of `ways` (N, 3): to the
    nearest of the planes that cut a ball of radius 1.
    """
    normals = rng.standard_normal((SPLITS, 3))
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    # Judgement: a split takes at most half the ball's radius, less from its top.
    distance = rng.uniform(0.5, 1.0, SPLITS)
    past = np.max(ways @ (normals * [1.0, 1.0, 0.8]).T / distance, axis=1)
    return 1.0 / np.maximum(past, 1.0)
