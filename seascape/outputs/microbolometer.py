"""An uncooled LWIR camera's lens and focal plane, on the radiance Cycles renders.

Blender has no 8-14 um band, so diffraction, which scales with wavelength, and noise
quoted in kelvin act here, between the float render and `agc`. So does the lag, which
smears a finished frame.
"""

import functools
import itertools
import math
from collections.abc import Sequence

import cv2
import numpy as np
import numpy.typing as npt

from seascape.config import Camera, Microbolometer
from seascape.outputs.calibration import intrinsics
from seascape.physics import lwir, optics

type FloatArray = npt.NDArray[np.float64]

_BAND_LAM = np.linspace(*lwir.BAND_M, 64)
# The background a NETD is quoted against: 30 C (Teledyne FLIR, Boson datasheet
# 102-2013-40, sec. 11.1, https://flir.netx.net/file/asset/52701/original/attachment/).
NETD_BACKGROUND_K = 303.15
# The window that holds over 99 % of the response (Carmichael et al., TRNeRF, 2025,
# sec. 4.1).
LAG_TAUS = 5
# Judgement: rounding, not a turn.
STILL_PX = 1e-6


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


def _outputs(bolometer: Microbolometer) -> list[tuple[float, float]]:
    """The age and weight of each output the camera's filter still holds, newest first,
    down to exp(-LAG_TAUS).
    """
    keep, rate_hz = bolometer.filter_keep, bolometer.filter_hz
    if not keep or rate_hz is None:
        return [(0.0, 1.0)]
    held = 1 + math.ceil(-LAG_TAUS / math.log(keep))
    return [(i / rate_hz, (1 - keep) * keep**i) for i in range(held)]


def memory_s(bolometer: Microbolometer) -> float:
    """How far back a reading reaches, through the pixel's lag and the filter."""
    oldest_s, _ = _outputs(bolometer)[-1]
    return oldest_s + LAG_TAUS * bolometer.lag_tau_s


def lag(
    radiance: FloatArray, camera: Camera, turned: Sequence[tuple[float, FloatArray]]
) -> FloatArray:
    """`radiance` as pixels that warm and cool with a time constant tau hold it: each
    averages what it faced a time t ago with weight exp(-t / tau) (Ramanagopal et al.,
    Pixel-Wise Motion Deblurring of Thermal Videos, 2020, eq. 8).

    A camera that filters from frame to frame averages that reading with its last
    output, at a weight of `filter_keep`.

    What it faced is read off the frame itself, turned back. A direction already out of
    the frame reads as the frame's edge.

    Limitation: only the camera's turning smears. What moves by itself, and what nears
    as the camera travels, stays sharp.

    Args:
        radiance: The frame, of `camera`'s size.
        camera: A pinhole.
        turned: The camera's rotation R_now_then at each age in seconds, from age 0 up;
            it turns evenly between them and rests before the oldest.
    """
    reach_s = memory_s(camera.microbolometer)
    ages_s = np.array([age_s for age_s, _ in turned])
    turns = [R_now_then for _, R_now_then in turned]
    K = np.array(intrinsics(camera))

    def homography(age_s: float) -> FloatArray:
        """From this frame's pixels to where each looked `age_s` ago."""
        i = int(np.searchsorted(ages_s, age_s, side="right")) - 1
        R_now_then = turns[i]
        if i + 1 < len(turns):
            step, _ = cv2.Rodrigues(turns[i].T @ turns[i + 1])
            share = (age_s - ages_s[i]) / (ages_s[i + 1] - ages_s[i])
            R_now_then = R_now_then @ cv2.Rodrigues(share * step)[0]
        return K @ R_now_then @ np.linalg.inv(K)

    height, width = radiance.shape
    corners = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]]
    )
    path = [
        cv2.perspectiveTransform(corners[None].astype(np.float64), homography(age_s))
        for age_s in (*ages_s[ages_s < reach_s], reach_s)
    ]
    moved_px = sum(
        np.linalg.norm(b - a, axis=-1).max() for a, b in itertools.pairwise(path)
    )
    if moved_px < STILL_PX:
        return radiance
    edges_s = np.linspace(
        0.0, reach_s, 1 + max(LAG_TAUS, math.ceil(min(moved_px, width + height)))
    )
    tau_s = camera.microbolometer.lag_tau_s
    since = sum(
        weight * -np.expm1(-np.maximum(edges_s - age_s, 0.0) / tau_s)
        for age_s, weight in _outputs(camera.microbolometer)
    )
    weights = np.diff(since) / since[-1]
    smeared = np.zeros_like(radiance)
    for (start_s, end_s), weight in zip(
        itertools.pairwise(edges_s.tolist()), weights, strict=True
    ):
        smeared += weight * cv2.warpPerspective(
            radiance,
            homography((start_s + end_s) / 2),
            (width, height),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )
    return smeared


def read_out(
    radiance: FloatArray, camera: Camera, turned: Sequence[tuple[float, FloatArray]]
) -> FloatArray:
    """`radiance` as read one row after another while the camera turns, the middle row
    at the frame's time (Carmichael et al., TRNeRF, WACV 2025, eq. 5).

    The camera turns through the readout as it did since the frame before, the newest
    two of `turned`. The limitations and the arguments are `lag`'s.
    """
    if len(turned) < 2:
        return radiance
    age_s, R_now_then = turned[1]
    height, width = radiance.shape
    K = np.array(intrinsics(camera))
    turn, _ = cv2.Rodrigues(R_now_then)
    rows = np.arange(height)
    ages_s = ((height - 1) / 2 - rows) * camera.microbolometer.row_readout_s
    cols = np.arange(width)
    pixels = np.stack([cols, np.zeros(width), np.ones(width)])
    seen_x, seen_y = np.empty((2, height, width), np.float32)
    for row, row_age_s in zip(rows, ages_s, strict=True):
        pixels[1] = row
        R_now_row, _ = cv2.Rodrigues(turn * row_age_s / age_s)
        x, y, z = K @ R_now_row @ np.linalg.inv(K) @ pixels
        seen_x[row], seen_y[row] = x / z, y / z
    read = cv2.remap(
        radiance, seen_x, seen_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    return read.astype(np.float64)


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


def seen(
    radiance: FloatArray,
    camera: Camera,
    noise: Noise,
    turned: Sequence[tuple[float, FloatArray]] = (),
) -> FloatArray:
    """The brightness temperature `camera` reads off a rendered `radiance` frame.

    Args:
        radiance: The frame.
        camera: Whose lens and focal plane it goes through.
        noise: The camera's, carried from frame to frame.
        turned: How it turned up to now, as `lag` takes it; empty, it rested.
    """
    bolometer = camera.microbolometer
    if bolometer.lag_tau_s > 0 and turned:
        radiance = lag(radiance, camera, turned)
    if bolometer.row_readout_s > 0 and turned:
        radiance = read_out(radiance, camera, turned)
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
