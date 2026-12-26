"""Slope variance: Cox & Munk's totals, and what a pixel leaves undrawn.

Slope variance: Cox & Munk, "Measurement of the roughness of the sea surface from
photographs of the sun's glitter", JOSA 44(11) 838, 1954 (doi:10.1364/JOSA.44.000838),
clean-sea fit, equation 13, and the slick-surface fit beside it, over the oil they laid;
their upwind and crosswind fits split each between the axes.

Filtering: Bruneton, Neyret & Holzschuch, "Real-time realistic ocean lighting using
seamless transitions from geometry to BRDF", Computer Graphics Forum 29(2) 487, 2010
(doi:10.1111/j.1467-8659.2009.01618.x): a pixel draws the waves longer than its
footprint and takes the slope variance of the rest as roughness.

Glitter: Longuet-Higgins, "Reflection and refraction at a random moving surface. II.
Number of specular points in a Gaussian surface", JOSA 50(9) 845, 1960
(doi:10.1364/JOSA.50.000845): specular points per area and slope are p(slope)
E|det H|, H the surface's Hessian, independent of the slope at a point.

Groups: Isserlis, "On a formula for the product-moment coefficient of any order of a
normal frequency distribution in any number of variables", Biometrika 12(1/2) 134, 1918
(doi:10.2307/2331932): a Gaussian sea's slopes have E[s_a s_b s_c s_d] = C_ab C_cd +
C_ac C_bd + C_ad C_bc, so the mean square slope over a footprint varies with
2 sum_ab C_ab^2 averaged over pairs of its points.

Slicks: Alpers & Huhnerfuss, "The damping of ocean waves by surface films: a new look
at an old problem", JGR 94(C5) 6251, 1989 (doi:10.1029/JC094iC05p06251): on the long
side of its Marangoni resonance, at centimetres, a film damps more the shorter the wave,
so a slick takes the shortest waves first.
"""

import math
from collections.abc import Callable
from functools import cache
from typing import NamedTuple

import numpy as np

from seascape.physics.earth import GRAVITY_MS2
from seascape.physics.waves.spectrum import (
    CAPILLARY_PEAK_RAD_M,
    LOWEST_OF_PEAK,
    Wave,
    columns,
    curvature_spectrum,
    peak_omega_rad_s,
    wind_at_m,
)

# Cox & Munk 1954's fits of mean square slope against wind speed at 12.5 m, intercept
# then per m/s: clean sea (eq. 13), then slick.
SLOPE_VARIANCE_INTERCEPT = 0.003
SLOPE_VARIANCE_PER_MPS = 0.00512
SLICK_VARIANCE_INTERCEPT = 0.008
SLICK_VARIANCE_PER_MPS = 0.00156
# Cox & Munk 1954, per axis: (intercept, per m/s) upwind, then crosswind.
AXES_CLEAN = ((0.0, 0.00316), (0.003, 0.00192))
AXES_SLICK = ((0.005, 0.00078), (0.003, 0.00084))

# Where Cox & Munk measured their wind.
COX_MUNK_WIND_HEIGHT_M = 12.5

# A judgement: along over across of the footprint the slope's spread is taken over, a
# grazing pixel's, where the roughness moves the radiance most.
SPREAD_ASPECT = 10.0
# A judgement: the short waves' slope laid on wavenumbers and headings, and the draws
# from it that pair with each other.
SPREAD_WAVENUMBERS, SPREAD_HEADINGS, SPREAD_DRAWS = 128, 64, 600
# A judgement: the footprints the spread is taken at, four a decade, between which it is
# interpolated.
SPREAD_FOOTPRINTS_M = np.geomspace(1e-3, 1e4, 29)


def cox_munk_slope(wind_speed_mps: float) -> float:
    """Total RMS surface slope. Dimensionless, a tangent."""
    wind = wind_at_m(wind_speed_mps, COX_MUNK_WIND_HEIGHT_M)
    return math.sqrt(SLOPE_VARIANCE_INTERCEPT + SLOPE_VARIANCE_PER_MPS * wind)


def cox_munk_slick_slope(wind_speed_mps: float) -> float:
    """Total RMS slope under a slick: Cox & Munk's slick fit, capped at the clean one,
    as a slick never roughens the sea.
    """
    wind = wind_at_m(wind_speed_mps, COX_MUNK_WIND_HEIGHT_M)
    slick = SLICK_VARIANCE_INTERCEPT + SLICK_VARIANCE_PER_MPS * wind
    return min(math.sqrt(slick), cox_munk_slope(wind_speed_mps))


def _axis_shares(
    wind_speed_mps: float, axes: tuple[tuple[float, float], ...]
) -> tuple[float, float]:
    wind = wind_at_m(wind_speed_mps, COX_MUNK_WIND_HEIGHT_M)
    up, cross = (a + b * wind for a, b in axes)
    return up / (up + cross), cross / (up + cross)


def cox_munk_variances(wind_speed_mps: float) -> tuple[float, float]:
    """Upwind and crosswind slope variance: the total fit, split as the axes' fits."""
    total = cox_munk_slope(wind_speed_mps) ** 2
    up, cross = _axis_shares(wind_speed_mps, AXES_CLEAN)
    # Below the axes' fits' crossing the upwind fit runs to 0: a near-calm sea, with no
    # wind to orient it, is isotropic.
    if up < cross:
        up = cross = 0.5
    return total * up, total * cross


def cox_munk_slick_variances(wind_speed_mps: float) -> tuple[float, float]:
    """Upwind and crosswind slope variance under a slick: the slick total split as its
    axes' fits, upwind capped at the clean sea's, as a film only damps; the clean
    split turns isotropic in light wind, the slick's does not.
    """
    total = cox_munk_slick_slope(wind_speed_mps) ** 2
    up_share, _ = _axis_shares(wind_speed_mps, AXES_SLICK)
    up = min(total * up_share, cox_munk_variances(wind_speed_mps)[0])
    return up, total - up


@cache
def lattice(count: int) -> np.ndarray:
    """(x, y, t) in [0, 1)^3 by Roberts' additive recurrence on the root of
    x^4 = x + 1 (Roberts 2018, "The unreasonable effectiveness of quasirandom
    sequences"): evenly spread, without a generator.
    """
    root = 1.0
    for _ in range(64):
        root = (1 + root) ** (1 / 4)
    step = root ** -np.arange(1, 4)
    return np.mod(0.5 + np.outer(np.arange(1, count + 1), step), 1.0)


def slope_variance(field: tuple[Wave, ...]) -> float:
    """Also the downward acceleration's variance over g^2, as omega^2 = g k."""
    return sum((w.amplitude_m * w.k_rad_m) ** 2 / 2 for w in field)


def curvature_variance(field: tuple[Wave, ...]) -> float:
    """m4, the fourth moment of the spectrum: sum a^2 k^4 / 2."""
    return sum((w.amplitude_m * w.k_rad_m**2) ** 2 / 2 for w in field)


def specular_cell_m2(wind: tuple[Wave, ...]) -> float:
    """The sea per specular point, per unit area of slope: 1 / E|det H|.

    Isotropic, as the short waves that carry the curvature are: det H = A^2 - B, A
    normal of variance m4 / 4 and B exponential of mean m4 / 4, so E|det H| =
    m4 / (2 sqrt 3).
    """
    m4 = curvature_variance(wind)
    return 2 * math.sqrt(3) / m4 if m4 > 0.0 else math.inf


def twinkle_hz(wind: tuple[Wave, ...]) -> float:
    """A judgement: specular points live as long as the curvature that makes them, so
    they are re-drawn at its mean frequency, weighted by each wave's share of m4.
    """
    m4 = curvature_variance(wind)
    if m4 <= 0.0:
        return 0.0
    moment = sum(
        w.omega_rad_s**2 * (w.amplitude_m * w.k_rad_m**2) ** 2 / 2 for w in wind
    )
    return math.sqrt(moment / m4) / (2 * math.pi)


def visibility(wavelength_m: np.ndarray, footprint_m: np.ndarray | float) -> np.ndarray:
    """How much of a wave a pixel draws, 1 whole and 0 left to the roughness: a box's
    transfer function, sin(pi x) / (pi x) at x footprints per wavelength (Goodman,
    Introduction to Fourier Optics, 2005, table 2.1), so 2 / pi at half a wavelength.
    Held at 0 past its first zero, as the shader's.

    Args:
        wavelength_m: Crest to crest, 2 pi / k.
        footprint_m: The pixel's extent on the sea across the wave's crests.
    """
    x = np.asarray(footprint_m) / np.asarray(wavelength_m)
    return np.where(x < 1.0, np.sinc(x), 0.0)


class Mesh(NamedTuple):
    """The mesh that carries the sea's longer waves as geometry.

    Args:
        shortest_m: The shortest wave it carries; the default carries none.
        edge_px: Its edge, in pixels' width on the sea.
        edge_m: Its edge near the camera, where `edge_px` would be finer.
    """

    shortest_m: float = math.inf
    edge_px: float = 1.0
    edge_m: float = 0.0

    def carries(self, wave: Wave) -> bool:
        """Whether the mesh moves by `wave`, rather than the normals tilting."""
        return 2 * math.pi / wave.k_rad_m >= self.shortest_m

    def faded(
        self, wavelength_m: np.ndarray, across_m: np.ndarray | float
    ) -> np.ndarray:
        """How much of a wave the vertices are moved by: `visibility` over one edge, so
        none is shorter than an edge.
        """
        return visibility(wavelength_m, self._edge_m(across_m))

    def sloped(
        self, wavelength_m: np.ndarray, across_m: np.ndarray | float
    ) -> np.ndarray:
        """How much of a wave's slope the mesh shows. A vertex's normal averages the
        faces round it, a box two edges wide, on top of `faded`.

        Args:
            wavelength_m: Crest to crest, 2 pi / k.
            across_m: The pixel's width on the sea; its length along the view does not
                matter, as the front of one wave hides the next.
        """
        edge_m = self._edge_m(across_m)
        return visibility(wavelength_m, edge_m) * visibility(wavelength_m, 2 * edge_m)

    def _edge_m(self, across_m: np.ndarray | float) -> np.ndarray:
        return np.maximum(self.edge_px * np.asarray(across_m), self.edge_m)


NO_MESH = Mesh()


def mss_spread(
    wind_speed_mps: float,
    fetch_m: float | None,
    footprint_m: float,
    mesh: Mesh = NO_MESH,
) -> float:
    """How much the mean square of the slope a pixel leaves unresolved varies from one
    of its footprints to the next, relative to its mean: the short waves come in
    groups.

    The short waves are taken as isotropic, as for the glitter.

    Args:
        wind_speed_mps: The wind at 10 m, U10, which the short waves grow in.
        fetch_m: The distance the wind has blown over; None for a fully developed sea.
        footprint_m: The footprint's geometric mean; it is `SPREAD_ASPECT` times as
            long as it is wide.
        mesh: Shows the waves it carries, whose groups the frame then holds itself.
    """
    spreads = _mss_spreads(wind_speed_mps, fetch_m, mesh)
    at = math.log(footprint_m)
    return float(np.interp(at, np.log(SPREAD_FOOTPRINTS_M), spreads))


@cache
def _mss_spreads(
    wind_speed_mps: float, fetch_m: float | None, mesh: Mesh
) -> np.ndarray:
    return np.array(
        [
            _mss_spread_at(wind_speed_mps, fetch_m, float(f), mesh)
            for f in SPREAD_FOOTPRINTS_M
        ]
    )


def _mss_spread_at(
    wind_speed_mps: float, fetch_m: float | None, footprint_m: float, mesh: Mesh
) -> float:
    """Isserlis's spread over a footprint, as `mss_spread`: the relative variance of
    its mean |s|^2 is 2 E[cos^2(theta_1 - theta_2) |H(k_1 - k_2)|^2], k_1 and k_2 drawn
    independently from the slope spectrum the pixel leaves, H the footprint's box
    transfer function.
    """
    if wind_speed_mps <= 0.0:
        return 0.0
    along = footprint_m * math.sqrt(SPREAD_ASPECT)
    across = footprint_m / math.sqrt(SPREAD_ASPECT)
    # From the sea's longest wave; Elfouhaily's capillaries are gone by ten times their
    # peak.
    longest = LOWEST_OF_PEAK * peak_omega_rad_s(wind_speed_mps, fetch_m)
    k = np.geomspace(
        longest**2 / GRAVITY_MS2, 10 * CAPILLARY_PEAK_RAD_M, SPREAD_WAVENUMBERS
    )
    heading = (np.arange(SPREAD_HEADINGS) + 0.5) * (2 * math.pi / SPREAD_HEADINGS)
    # The footprint across a wave running at `heading` off the view, as the shader's.
    seen_m = np.hypot(across, along * np.cos(heading))
    wavelength_m = 2 * math.pi / k[:, None]
    shown = np.where(
        wavelength_m >= mesh.shortest_m,
        mesh.sloped(wavelength_m, across),
        visibility(wavelength_m, seen_m[None, :]),
    )
    # Slope variance per log wavenumber and radian is B(k) / 2 pi.
    left = curvature_spectrum(k, wind_speed_mps, fetch_m)[:, None] * (1 - shown**2)
    if left.sum() <= 0.0:
        return 0.0
    cdf = np.cumsum(left.ravel()) / left.sum()
    picks = np.searchsorted(cdf, lattice(SPREAD_DRAWS)[:, :2], side="right")
    picks = np.minimum(picks, cdf.size - 1)
    wavenumber = k[picks // SPREAD_HEADINGS]
    angle = heading[picks % SPREAD_HEADINGS]
    k_along, k_across = wavenumber * np.cos(angle), wavenumber * np.sin(angle)
    # np.sinc is sin(pi x) / (pi x); a box of L passes sin(q L / 2) / (q L / 2).
    passed = (
        np.sinc(np.subtract.outer(k_along[:, 0], k_along[:, 1]) * along / (2 * math.pi))
        * np.sinc(
            np.subtract.outer(k_across[:, 0], k_across[:, 1]) * across / (2 * math.pi)
        )
    ) ** 2
    turned = np.cos(np.subtract.outer(angle[:, 0], angle[:, 1])) ** 2
    return math.sqrt(2 * float((turned * passed).mean()))


class FadeAxis(NamedTuple):
    """cos^2 to a view (e, n) is (tx e + ty n)^2 + band."""

    tx: float
    ty: float
    band: float


def fade_axis(wave: Wave) -> FadeAxis:
    """cos^2 of a wave's angle to a view, its mean over the wave's `heading_band`."""
    axis = wave.toward_rad + wave.band_offset_rad
    focus = math.sqrt(wave.heading_concentration)
    return FadeAxis(
        focus * math.sin(axis),
        focus * math.cos(axis),
        (1 - wave.heading_concentration) / 2,
    )


def resolvable(field: tuple[Wave, ...], footprint_m: float) -> tuple[Wave, ...]:
    """The waves a pixel can draw: the rest are gone, a footprint a wavelength or
    wider.

    Args:
        field: Waves of any length.
        footprint_m: The finest footprint any pixel has.
    """
    return tuple(w for w in field if 2 * math.pi / w.k_rad_m > footprint_m)


def drawn_slope_variances(
    field: tuple[Wave, ...],
    footprint_m: float,
    wind_axis_rad: float,
    seen: Callable[[np.ndarray, float], np.ndarray] = visibility,
) -> tuple[float, float]:
    """The slope variance a pixel draws of a wave field, along and across the wind:
    the waves' own variance, each scaled by its visibility, without building them.

    Args:
        field: The waves whole; each is scaled here by its visibility at the
            footprint.
        footprint_m: The pixel's length on the sea; 0 draws every wave whole.
        wind_axis_rad: The wind's axis, a bearing; from or toward is the same axis.
        seen: How much of a wave is drawn, by its wavelength and the footprint:
            `Mesh.sloped` for the waves a mesh carries.
    """
    if not field:
        return 0.0, 0.0
    a, k, *_ = columns(field)
    along = np.cos(np.array([w.toward_rad for w in field]) - wind_axis_rad) ** 2
    shown = (a * k * seen(2 * math.pi / k, footprint_m)) ** 2 / 2
    return float(np.sum(shown * along)), float(np.sum(shown * (1 - along)))


def slick_survivors(
    wind_speed_mps: float, wind: tuple[Wave, ...], axis_rad: float
) -> tuple[Wave, ...]:
    """The longest waves that fit in Cox & Munk's slick variance on both axes, a
    budget the clean fit caps: what a slick leaves of the wind sea, damping the
    shortest first.

    Args:
        wind_speed_mps: The wind at 10 m, taken to the height Cox & Munk measured at.
        wind: The wind sea a slick damps.
        axis_rad: The wind's axis, a bearing; Cox & Munk's upwind variance lies along
            it.
    """
    budget = np.array(cox_munk_slick_variances(wind_speed_mps))
    left: list[Wave] = []
    # Wave by wave, so the cut can leave its last run of the spread one-sided.
    for wave in sorted(wind, key=lambda w: w.k_rad_m):
        budget -= drawn_slope_variances((wave,), 0.0, axis_rad)
        if np.any(budget < 0.0):
            break
        left.append(wave)
    return tuple(left)


def unresolved_slope_variances(
    wind_speed_mps: float,
    wind_axis_rad: float,
    wind: tuple[Wave, ...],
    swell: tuple[Wave, ...],
    footprint_m: float,
    fit: Callable[[float], tuple[float, float]] = cox_munk_variances,
) -> tuple[float, float]:
    """The slope variance a pixel leaves undrawn, upwind and crosswind: Cox & Munk's
    per axis less what the wind sea draws, and a swell's own undrawn part. A sea short
    of fetch keeps Cox & Munk's open-ocean total, so the lobe takes the slope of its
    missing long waves.

    Args:
        wind_speed_mps: The wind at 10 m the total is fitted at.
        wind_axis_rad: The wind's axis, a bearing; from or toward is the same axis.
        wind: The wind sea's waves; those the footprint resolves are subtracted.
        swell: The swell's waves, whose undrawn part adds to the total.
        footprint_m: The pixel's length on the sea.
        fit: Upwind and crosswind slope variance at a wind speed, each axis's own;
            Cox & Munk's clean sea by default.
    """
    drawn = drawn_slope_variances(wind, footprint_m, wind_axis_rad)
    swell_all = drawn_slope_variances(swell, 0.0, wind_axis_rad)
    swell_drawn = drawn_slope_variances(swell, footprint_m, wind_axis_rad)
    up, cross = (
        max(total - d, 0.0) + a - s
        for total, d, a, s in zip(
            fit(wind_speed_mps), drawn, swell_all, swell_drawn, strict=True
        )
    )
    return up, cross
