"""An uncooled LWIR camera's lens and focal plane, on the radiance Cycles renders.

Blender has no 8-14 um band, so diffraction, which scales with wavelength, and noise
quoted in kelvin act here, between the float render and `agc`.

Limitation: no bolometer lag, nominally 8 ms on a Boson (datasheet 102-2013-40 Rev
340, 2021, table 1).
"""

import functools
import math

import numpy as np
import numpy.typing as npt

from seascape.config import Camera, Microbolometer
from seascape.physics import lwir, optics

type FloatArray = npt.NDArray[np.float64]

_BAND_LAM = np.linspace(*lwir.BAND_M, 64)
# The background a NETD is quoted against: 30 C (Teledyne FLIR, Boson datasheet
# 102-2013-40, sec. 11.1, https://flir.netx.net/file/asset/52701/original/attachment/).
NETD_BACKGROUND_K = 303.15


def diffraction_mtf(
    freq_per_m: npt.ArrayLike, f_number: float, t_k: float
) -> FloatArray:
    """A circular aperture's MTF over the band.

    Each wavelength's is `optics.pupil_mtf`; the band weights them by the radiance a
    blackbody puts at each, as a flat detector sees it (Boreman, Modulation Transfer
    Function in Optical and Electro-Optical Systems, 2001).

    Args:
        freq_per_m: Spatial frequencies in the image plane, in cycles per metre.
        f_number: Focal length over aperture diameter; a higher one diffracts more.
        t_k: The temperature whose Planck spectrum weights the wavelengths.
    """
    return _weighted(_band_mtfs(freq_per_m, f_number), t_k)


def _band_mtfs(freq_per_m: npt.ArrayLike, f_number: float) -> FloatArray:
    """`optics.pupil_mtf` at `freq_per_m` for each of `_BAND_LAM`, on a new last
    axis; float64.
    """
    freq = np.asarray(freq_per_m, dtype=np.float64)
    return optics.pupil_mtf(freq[..., None], _BAND_LAM, f_number)


def _weighted(mono: FloatArray, t_k: float) -> FloatArray:
    """The mean of the per-wavelength MTFs on `mono`'s last axis, weighted by
    `t_k`'s Planck spectrum.
    """
    weight = lwir.planck(_BAND_LAM, t_k)
    return (mono * weight).sum(axis=-1) / weight.sum()


# Judgement: a rig's few camera models. An entry holds len(_BAND_LAM) float64s per
# rfft2 bin of the padded frame: about 90 MB at 640 x 512.
@functools.lru_cache(maxsize=4)
def _frame_mtfs(shape: tuple[int, int], f_number: float, pitch_m: float) -> FloatArray:
    """`_band_mtfs` at the rfft2 frequencies of a padded frame of `shape`:
    (shape[0], shape[1] // 2 + 1, len(_BAND_LAM)) float64, read-only, as every
    caller shares it.
    """
    fy = np.fft.fftfreq(shape[0])[:, None]
    fx = np.fft.rfftfreq(shape[1])[None, :]
    mtfs = _band_mtfs(np.hypot(fx, fy) / pitch_m, f_number)
    mtfs.flags.writeable = False
    return mtfs


def diffract(
    radiance: FloatArray, f_number: float, pitch_m: float, t_k: float
) -> FloatArray:
    """`radiance` through the lens's diffraction, the frame mirrored at its edges."""
    pad = optics.airy_reach_px(lwir.BAND_M[1], f_number, pitch_m)
    padded = np.pad(radiance, pad, mode="reflect")
    mtf = _weighted(_frame_mtfs(padded.shape, f_number, pitch_m), t_k)
    out = np.fft.irfft2(np.fft.rfft2(padded) * mtf, s=padded.shape)
    return out[pad:-pad, pad:-pad]


def falloff(shape: tuple[int, int], hfov_rad: float) -> FloatArray:
    """Natural vignetting, cos^4 of each pixel centre's field angle (Kerr 2007)."""
    height, width = shape
    focal_px = width / 2 / math.tan(hfov_rad / 2)
    y = np.arange(height) + 0.5 - height / 2
    x = np.arange(width) + 0.5 - width / 2
    tan2 = (x[None, :] ** 2 + y[:, None] ** 2) / focal_px**2
    return (1.0 + tan2) ** -2


class Noise:
    """One camera's noise over its frames in order, as radiance: a part that fades
    from frame to frame and a part that stays. The first frame, or a still, draws the
    noise a camera that has been running has.
    """

    def __init__(
        self,
        bolometer: Microbolometer,
        rng: np.random.Generator,
        step_s: float,
    ) -> None:
        tau_s = bolometer.noise_tau_s
        self._keep = math.exp(-step_s / tau_s) if tau_s else 0.0
        self._pattern = bolometer.fixed_pattern
        self._rng = rng
        (self._pattern_rng,) = rng.spawn(1)
        self._parts: tuple[FloatArray, FloatArray] | None = None
        # The noise is a radiance, so it reads larger in kelvin where the scene is
        # colder: a NETD varies with dW/dT (Boson datasheet 102-2013-40, sec. 11.1).
        self._sigma = lwir.band_radiance(NETD_BACKGROUND_K + bolometer.netd_k)
        self._sigma -= lwir.band_radiance(NETD_BACKGROUND_K)

    def __call__(self, shape: tuple[int, ...]) -> FloatArray:
        """The next frame's noise."""
        fading = self._rng.standard_normal(shape)
        if self._parts is None:
            fixed = self._pattern * self._pattern_rng.standard_normal(shape)
        else:
            last, fixed = self._parts
            fading = self._keep * last + math.sqrt(1 - self._keep**2) * fading
        self._parts = fading, fixed
        return self._sigma * (fading + fixed)


def seen(radiance: FloatArray, camera: Camera, noise: Noise) -> FloatArray:
    """The brightness temperature `camera` reads off a rendered `radiance` frame."""
    bolometer = camera.microbolometer
    if camera.lens.vignetting:
        radiance = radiance * falloff(radiance.shape, math.radians(camera.hfov_deg))
    if bolometer.f_number is not None and bolometer.pitch_um is not None:
        median_k = float(lwir.brightness_temperature(np.median(radiance)))
        radiance = diffract(
            radiance, bolometer.f_number, bolometer.pitch_um * 1e-6, median_k
        )
    if bolometer.netd_k > 0:
        radiance = radiance + noise(radiance.shape)
    return lwir.brightness_temperature(radiance)
