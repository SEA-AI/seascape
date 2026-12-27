"""The shape of an island, a dome whose shore and hills are eroded by fractal noise, and
of its boulders.

Turcotte, Fractals and Chaos in Geology and Geophysics, 2nd ed., Cambridge, 1997, ch. 7:
the power of a topographic profile falls as wavenumber^-2, Brownian noise. An isotropic
surface with that profile has a 2D power density of wavenumber^-3.
"""

from typing import Literal

import numpy as np

from seascape.physics.houses import FOOTING_M

type Shore = Literal["rock", "shingle"]

# Judgement: finer than a stand; the trees, not the facets, draw the skyline.
CELL_M = 5.0
# Judgement: deep enough that no wave's trough shows the edge of the ground.
SEABED_M = 5.0
# Judgement: how high the sea's spray keeps trees off the rock.
SPRAY_M = 0.8
# Judgement: the longest clearing or stand.
STAND_M = 150.0
# Judgement: trees give up the lowest ground first, waves and ice having stripped its
# soil: how high that reaches, how far it outweighs the stands, in their standard
# deviations, and the longest cove or point, whose shelter or exposure moves that height
# by a factor e, one standard deviation.
STRIPPED_M = 4.0
STRIPPED = 3.0
COVE_M = 300.0
TURF_M = 2.0
# Judgement: how many houses make a village, how far one spreads, the closest two, how
# high over the sea most stand and how far off each keeps what grows or lies about.
VILLAGE = 15
VILLAGE_M = 40.0
HOUSE_SPACING_M = 12.0
HOUSE_RISE_M = 8.0
YARD_M = 9.0
# Visible reflectance, linear RGB, darkest and lightest. Judgement: weathered granite,
# and last year's grass and moss.
ROCK_RGB = ((0.08, 0.083, 0.08, 1.0), (0.24, 0.24, 0.232, 1.0))
FLOOR_RGB = ((0.04, 0.045, 0.018, 1.0), (0.15, 0.15, 0.055, 1.0))
# Judgement: grass and crops in summer.
FIELD_RGB = ((0.05, 0.075, 0.02, 1.0), (0.15, 0.145, 0.055, 1.0))
# Judgement: flint pebbles, from wet grey to dry tan, and worn asphalt and concrete.
SHINGLE_RGB = ((0.13, 0.1, 0.066, 1.0), (0.32, 0.26, 0.18, 1.0))
PAVING_RGB = ((0.09, 0.088, 0.083, 1.0), (0.24, 0.23, 0.21, 1.0))
# Judgement: boulders, m across, and the closest two.
BOULDER_M = (0.3, 3.5)
BOULDER_SPACING_M = 2.5
# Judgement: the share of the places for a boulder on bare rock that hold one.
BOULDER_COVER = 0.7
SPLITS = 14
# Judgement: the share of its height noise can take off an island, under 1. More breaks
# it into skerries; less leaves the bare dome.
EROSION = 0.8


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


def _odd_samples(size_m: float) -> int:
    """Samples over `size_m`, one at its middle, where the dome stands clear of the
    noise.
    """
    return 2 * int(np.ceil(size_m / CELL_M / 2)) + 1


def island(
    width_m: float,
    depth_m: float,
    height_m: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """An island in its own frame: its samples' x (N,) and y (M,), and its height over
    the sea there (N, M). It peaks at `height_m` and is under water outside the ellipse
    of `width_m` along x by `depth_m` along y, down to a rim of seabed.

    The noise only takes away, so no shore lies outside the ellipse, and never all of
    the summit, so some land always stands. A cell of seabed runs all round, or the
    grid's own edge would touch the shore and show between waves. The noise is periodic,
    so its tile is twice as long, which keeps one shore from repeating the other.
    """
    n, m = (_odd_samples(size_m) for size_m in (width_m, depth_m))
    x_m = np.linspace(-width_m / 2, width_m / 2, n)
    y_m = np.linspace(-depth_m / 2, depth_m / 2, m)
    noise = fractal((2 * n, 2 * m), CELL_M, min(width_m, depth_m), rng)[:n, :m]
    dome = 1.0 - (2 * x_m[:, None] / width_m) ** 2 - (2 * y_m / depth_m) ** 2
    eroded = dome - EROSION * np.clip(0.5 + noise / 4, 0.0, 1.0)
    up_m = np.maximum(eroded * height_m / eroded.max(), -SEABED_M)
    x_m, y_m = (np.pad(v, 1, "reflect", reflect_type="odd") for v in (x_m, y_m))
    return x_m, y_m, np.pad(up_m, 1, constant_values=-SEABED_M)


def offshore_m(p_land: np.ndarray, width_m: float, depth_m: float) -> float:
    """How far a point (2,), in the island's own frame, lies outside the ellipse
    `island` keeps its shore in; negative inside.

    A point's distance to a convex shape is the most it lies past the tangent facing
    any way. Sampled every 0.1 deg, it can only fall short.
    """
    ways = np.radians(np.arange(0.0, 360.0, 0.1))
    facing = np.column_stack([np.cos(ways), np.sin(ways)])
    tangent_m = np.linalg.norm(facing * (width_m / 2, depth_m / 2), axis=1)
    return float((facing @ p_land - tangent_m).max())


def wooded(up_m: np.ndarray, cover: float, rng: np.random.Generator) -> np.ndarray:
    """Which samples of an `island`'s heights (N, M) stand under forest: stands and
    clearings over `cover` of those clear of the spray, the lowest cleared first.
    """
    stands = fractal(up_m.shape, CELL_M, STAND_M, rng)
    exposure = fractal(up_m.shape, CELL_M, COVE_M, rng)
    reach_m = STRIPPED_M * np.exp(exposure)
    stands += STRIPPED * np.exp(-np.maximum(up_m, 0.0) / reach_m)
    inland = up_m > SPRAY_M
    order = np.argsort(np.where(inland, stands, np.inf), axis=None)
    under = np.zeros(inland.size, dtype=bool)
    under[order[: round(cover * inland.sum())]] = True
    return under.reshape(inland.shape)


def settled(
    x_m: np.ndarray,
    y_m: np.ndarray,
    up_m: np.ndarray,
    wooded: np.ndarray,
    count: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where on an `island` houses stand, in villages by the shore: at most `count` flat
    indices into its samples, fewer where its dry, level ground runs out, how far each
    one's floor lies over its sample, and which samples (N, M) lie in a yard.

    A floor is as high as the ground gets a cell around it, and stands only where that
    ground falls no more than a footing.
    """
    yard = np.zeros(up_m.shape, dtype=bool)
    about = np.lib.stride_tricks.sliding_window_view(np.pad(up_m, 1, "edge"), (3, 3))
    top_m = about.max(axis=(2, 3))
    level = top_m - about.min(axis=(2, 3)) < FOOTING_M
    dry = np.flatnonzero((up_m > SPRAY_M) & level)
    if not count or not len(dry):
        return np.empty(0, dtype=int), np.empty(0), yard
    p_m = np.column_stack([x_m[dry // len(y_m)], y_m[dry % len(y_m)]])
    # Judgement: open ground draws a house ten times as often as the wood.
    log_low = -up_m.flat[dry] / HOUSE_RISE_M - np.log(10.0) * wooded.flat[dry]
    low = np.exp(log_low)
    away_m = np.full(len(dry), np.inf)
    for centre in rng.choice(p_m, -(-count // VILLAGE), p=low / low.sum()):
        away_m = np.minimum(away_m, np.hypot(*(p_m - centre).T))
    # Ordered as if drawn one by one, each by its weight (Efraimidis & Spirakis,
    # Information Processing Letters 97, 2006).
    log_weight = log_low - 0.5 * (away_m / VILLAGE_M) ** 2
    sites = []
    for i in np.argsort(-(log_weight + rng.gumbel(size=len(dry)))):
        if len(sites) == count:
            break
        if sites and np.hypot(*(p_m[sites] - p_m[i]).T).min() < HOUSE_SPACING_M:
            continue
        sites.append(i)
        dx_m, dy_m = x_m - p_m[i, 0], y_m - p_m[i, 1]
        near = np.ix_(np.abs(dx_m) < YARD_M, np.abs(dy_m) < YARD_M)
        yard[near] |= np.hypot(dx_m[near[0]], dy_m[near[1]]) < YARD_M
    at = dry[sites]
    return at, (top_m - up_m).flat[at], yard


def quads(n: int, m: int) -> np.ndarray:
    """The faces (F, 4) between the points of an (n, m) grid laid out row by row."""
    corner = (np.arange(n - 1)[:, None] * m + np.arange(m - 1)).ravel()
    return corner[:, None] + np.array([0, m, m + 1, 1])


def boulder(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """A rock 1 m across at its widest, a ball split along planes: points (N, 3) and
    quads (F, 4).
    """
    down = np.linspace(0.0, np.pi, 17)[:, None]
    turn = np.linspace(0.0, 2.0 * np.pi, 33)
    ways = np.stack(
        np.broadcast_arrays(
            np.sin(down) * np.cos(turn), np.sin(down) * np.sin(turn), np.cos(down)
        ),
        axis=-1,
    )
    normals = rng.standard_normal((SPLITS, 3))
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    # Judgement: a split takes at most half the ball's radius, less from its top.
    distance = rng.uniform(0.5, 1.0, SPLITS)
    past = np.max(ways @ (normals * [1.0, 1.0, 0.8]).T / distance, axis=-1)
    points = (ways / np.maximum(past, 1.0)[..., None]).reshape(-1, 3)
    return points / np.ptp(points, axis=0).max(), quads(len(down), len(turn))
