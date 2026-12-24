"""The shape of an island: a dome whose shore and hills are eroded by fractal noise.

Turcotte, Fractals and Chaos in Geology and Geophysics, 2nd ed., Cambridge, 1997, ch. 7:
the power of a topographic profile falls as wavenumber^-2, Brownian noise. An isotropic
surface with that profile has a 2D power density of wavenumber^-3.
"""

import numpy as np

# Judgement: the share of its height noise can take off an island, under 1. More breaks
# it into skerries; less leaves the bare dome.
EROSION = 0.8


def fractal(
    shape: tuple[int, int], cell_m: float, outer_m: float, rng: np.random.Generator
) -> np.ndarray:
    """A periodic Brownian surface over `shape`, of zero mean and unit variance.

    Args:
        shape: Samples along and across.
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
    """An island about its centre: samples along its width (N,), across its depth (M,),
    and its height over the sea there (N, M), under water outside the ellipse of
    `width_m` by `depth_m` and `height_m` at its summit.
    """
    n, m = (int(np.ceil(size / cell_m)) + 1 for size in (width_m, depth_m))
    along = np.linspace(-width_m / 2, width_m / 2, n)
    across = np.linspace(-depth_m / 2, depth_m / 2, m)
    # The noise is periodic: a longer tile keeps one shore from repeating the other.
    noise = fractal((2 * n, 2 * m), cell_m, min(width_m, depth_m), rng)[:n, :m]
    dome = 1.0 - (2 * along[:, None] / width_m) ** 2 - (2 * across / depth_m) ** 2
    # The noise only takes away, so no shore lies outside the ellipse, and never all of
    # the summit, so some land always stands.
    eroded = dome - EROSION * np.clip(0.5 + noise / 4, 0.0, 1.0)
    return along, across, eroded * height_m / eroded.max()
