"""Colour temperature, white balance and a camera's tone curve."""

from collections.abc import Callable
from typing import Literal

import numpy as np

from seascape.physics.lwir import planck

# https://en.wikipedia.org/wiki/Illuminant_D65: the white of a linear sRGB render.
D65_K = 6504.0

# IEC 61966-2-1: CIE XYZ to linear sRGB.
XYZ_TO_SRGB = np.array(
    [
        [3.2406, -1.5372, -0.4986],
        [-0.9689, 1.8758, 0.0415],
        [0.0557, -0.2040, 1.0570],
    ]
)

# ITU-R BT.709-6 item 3.2: luminance from linear R, G, B in sRGB's primaries.
LUMINANCE = (0.2126, 0.7152, 0.0722)

# The dominant wavelength of each sRGB primary (IEC 61966-2-1) from D65: where the
# line from D65 through the primary meets the spectral locus of the CIE 1931 2 degree
# colour-matching functions (CIE 015:2018). Limitation: a channel spans a band, and a
# sensor's response weights it.
SRGB_DOMINANT_M = (611.3e-9, 549.1e-9, 464.3e-9)


def planck_xy(t_k: float) -> tuple[float, float]:
    """The Planckian locus in CIE 1931 xy, from 1667 to 25000 K: Kim et al.'s cubic
    spline (US 7,024,034).
    """
    if not 1667.0 <= t_k <= 25000.0:
        raise ValueError(f"{t_k} K is outside the cubic's 1667-25000 K")
    u = 1e3 / t_k
    if t_k <= 4000.0:
        x = -0.2661239 * u**3 - 0.2343589 * u**2 + 0.8776956 * u + 0.179910
    else:
        x = -3.0258469 * u**3 + 2.1070379 * u**2 + 0.2226347 * u + 0.240390
    if t_k <= 2222.0:
        y = -1.1063814 * x**3 - 1.34811020 * x**2 + 2.18555832 * x - 0.20219683
    elif t_k <= 4000.0:
        y = -0.9549476 * x**3 - 1.37418593 * x**2 + 2.09137015 * x - 0.16748867
    else:
        y = 3.0817580 * x**3 - 5.87338670 * x**2 + 3.75112997 * x - 0.37001483
    return x, y


# The Bradford transform: Lam, "Metamerism and colour constancy", University of
# Bradford, 1985.
_XYZ_TO_CONES = np.array([
    [0.8951, 0.2664, -0.1614],
    [-0.7502, 1.7135, 0.0367],
    [0.0389, -0.0685, 1.0296],
])  # fmt: skip


def _matching(lam_nm: np.ndarray) -> np.ndarray:
    """The CIE 1931 2 degree colour-matching functions, (3, N): Wyman, Sloan & Shirley,
    "Simple Analytic Approximations to the CIE XYZ Color Matching Functions", JCGT 2(2)
    1, 2013, listing 1.
    """

    def lobe(peak: float, at_nm: float, below: float, above: float) -> np.ndarray:
        away = (lam_nm - at_nm) * np.where(lam_nm < at_nm, below, above)
        return peak * np.exp(-0.5 * away**2)

    x = lobe(1.056, 599.8, 0.0264, 0.0323) + lobe(0.362, 442.0, 0.0624, 0.0374)
    x += lobe(-0.065, 501.1, 0.0490, 0.0382)
    y = lobe(0.821, 568.8, 0.0213, 0.0247) + lobe(0.286, 530.9, 0.0613, 0.0322)
    z = lobe(1.217, 437.0, 0.0845, 0.0278) + lobe(0.681, 459.0, 0.0385, 0.0725)
    return np.stack([x, y, z])


def reflected_rgb(lam_nm: np.ndarray, reflectance: np.ndarray) -> np.ndarray:
    """A reflectance spectrum's linear sRGB under a Planckian light at `D65_K` adapted
    to the sRGB white, so a flat one is grey. Negative outside sRGB.

    Args:
        lam_nm: (N,), evenly spaced over the visible.
        reflectance: (N,).
    """
    seen = _matching(lam_nm) * planck(lam_nm * 1e-9, D65_K)
    cones = _XYZ_TO_CONES @ (seen / seen[1].sum())
    white = _XYZ_TO_CONES @ np.linalg.solve(XYZ_TO_SRGB, np.ones(3))
    adapted = (cones @ reflectance) * white / cones.sum(axis=1)
    return XYZ_TO_SRGB @ np.linalg.solve(_XYZ_TO_CONES, adapted)


def _srgb(t_k: float) -> np.ndarray:
    x, y = planck_xy(t_k)
    return XYZ_TO_SRGB @ np.array([x / y, 1.0, (1.0 - x - y) / y])


def white_balance_gains(error_k: float) -> tuple[float, float, float]:
    """The R, G, B gains of a camera that takes D65 light for `D65_K + error_k`: it
    divides out the light it guessed, relative to D65, with green fixed at 1.
    """
    gains = _srgb(D65_K) / _srgb(D65_K + error_k)
    r, _, b = gains / gains[1]
    return float(r), 1.0, float(b)


def srgb_decode(encoded: np.ndarray) -> np.ndarray:
    """IEC 61966-2-1's sRGB transfer function, inverted: encoded value to linear."""
    return np.where(
        encoded <= 0.04045, encoded / 12.92, ((encoded + 0.055) / 1.055) ** 2.4
    )


def srgb_hex_decode(srgb_hex: str) -> tuple[float, float, float]:
    """A `#rrggbb` sRGB colour's linear RGB."""
    encoded = np.frombuffer(bytes.fromhex(srgb_hex.removeprefix("#")), np.uint8)
    r, g, b = (float(c) for c in srgb_decode(encoded / 255.0))
    return r, g, b


def srgb_encode(linear: np.ndarray) -> np.ndarray:
    """IEC 61966-2-1's sRGB transfer function: linear value to encoded."""
    linear = np.clip(linear, 0.0, 1.0)
    return np.where(
        linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055
    )


# Grossberg & Nayar 2004's EMoR mean response f0, the mean of the 201 curves of DoRF
# (Columbia CAVE, emor.txt), at the irradiances `srgb_decode(TONE_IN)`.
EMOR_F0 = np.array([
    0.0000, 0.0305, 0.0638, 0.1078, 0.1620, 0.2266, 0.3020, 0.3844, 0.4696,
    0.5533, 0.6325, 0.7055, 0.7731, 0.8363, 0.8947, 0.9495, 1.0000,
])  # fmt: skip

TONE_IN = np.linspace(0.0, 1.0, len(EMOR_F0))

type Tone = Literal["bt709", "emor"]

_CURVES: dict[Tone, Callable[[np.ndarray], np.ndarray]] = {
    # ITU-R BT.709-6 item 1.2, the OETF, of linear light.
    "bt709": lambda linear: np.where(
        linear < 0.018, 4.5 * linear, 1.099 * linear**0.45 - 0.099
    ),
    "emor": lambda linear: np.interp(linear, srgb_decode(TONE_IN), EMOR_F0),
}


def tone_curve(tone: Tone, encoded: np.ndarray = TONE_IN) -> np.ndarray:
    """A camera's encoded output. EMoR's is linear between its knots.

    Args:
        tone: bt709, BT.709's OETF; or emor, EMoR's mean of measured camera curves
            (Grossberg & Nayar 2004).
        encoded: Inputs as sRGB encodes them, 0 to 1, decoded to linear light first.
    """
    return _CURVES[tone](srgb_decode(encoded))
