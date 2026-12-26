"""A thermal frame as a camera writes one: 16-bit counts, or 8-bit grey after AGC."""

import math
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from seascape.config import Agc as Flir
from seascape.config import Clahe, Toning

# The unit radiometric thermal cameras write, so real and rendered frames read alike.
CENTIKELVIN = 100
COUNTS = np.iinfo(np.uint16).max + 1
# Judgement: FLIR publishes no spatial extent for the Boson's detail filter.
SMOOTHING_PX = 5
# Measured: SEA.AI's own settings for the frames it records in 16-bit, which rebuild the
# 8-bit of 27 recorded Boson frames to a mean error under 3 grey levels. OpenCV
# truncates the clip to whole pixels a count, at least 1: on a 640 x 512 frame 4 acts as
# 1, and so does all under 6.4.
CLAHE_CLIP, CLAHE_TILE_PX = 4.0, 160


def counts(t_k: np.ndarray) -> np.ndarray:
    """Temperatures as 16-bit centikelvin."""
    hottest_k = np.iinfo(np.uint16).max / CENTIKELVIN
    if t_k.max() > hottest_k:
        raise ValueError(f"{t_k.max():.1f} K overflows 16-bit centikelvin")
    return np.rint(t_k * CENTIKELVIN).astype(np.uint16)


def kelvin(path: Path) -> np.ndarray | None:
    """The temperatures in a 16-bit centikelvin frame, or None for any other image."""
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None or image.dtype != np.uint16:
        return None
    return image / CENTIKELVIN


# Numerics: whole counts leave a smooth frame about this much detail.
ROUNDING_COUNTS = 1.0
# Judgement: what a smooth pixel still counts as, so a few noisy ones cannot take every
# grey from a frame that is smooth but for them.
SMOOTH_COUNTS = 0.01

# FLIR's AGC counts in 14 bits: the last two of the 16 are a fraction (FLIR Camera
# Adjustments, 2018, 102-2013-100-01 §2.0).
BIN_COUNTS = 4

type Layers = tuple[np.ndarray, np.ndarray | None]


def _clahe(t_k: np.ndarray) -> np.ndarray:
    tiles = max(1, round(max(t_k.shape) / CLAHE_TILE_PX))
    equalised = cv2.createCLAHE(CLAHE_CLIP, (tiles, tiles)).apply(counts(t_k))
    stretched = np.zeros(t_k.shape, np.uint8)
    return cv2.normalize(equalised, stretched, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)


def _layers(t_k: np.ndarray, setting: Flir) -> Layers:
    """A frame in counts, split into background and detail where the AGC splits it."""
    c = counts(t_k)
    if not setting.information_based:
        return c, None
    # A step well past `smoothing` stays in the background.
    c = c.astype(np.float32)
    low = cv2.bilateralFilter(c, SMOOTHING_PX, setting.smoothing, SMOOTHING_PX)
    return low, c - low


def _transfer(frames: list[Layers], setting: Flir) -> np.ndarray:
    c = np.concatenate([np.rint(low).ravel() for low, _ in frames]).astype(np.int64)
    weights = np.ones(c.size)
    details = [high for _, high in frames if high is not None]
    if details:
        # Judgement: the Boson+ datasheet weights detail pixels up (§6.8.1) without
        # saying by how much. Here a pixel counts in proportion to its detail, so a
        # smooth sky takes fewer greys, and frames of even texture equalise as plateau
        # does. A camera's noise is detail too.
        detail = np.concatenate([np.abs(high).ravel() for high in details])
        weights = np.maximum(detail - ROUNDING_COUNTS, SMOOTH_COUNTS)
    return _plateau(c, weights, setting)


def _plateau(c: np.ndarray, weights: np.ndarray, setting: Flir) -> np.ndarray:
    """Each bin's slope is the blend of its clipped histogram share and the linear
    ramp, scaled up until the curve fills 0-255 but never steeper than the max gain.
    A curve that cannot fill the range, as a bland frame's cannot, is centred on it.
    ACE bends the result.
    """
    bins = c // BIN_COUNTS
    low = int(bins.min())
    hist = np.bincount(bins - low, weights=weights)
    hist = np.minimum(hist, setting.plateau * weights.sum())
    slope = (
        setting.linear_fraction / hist.size
        + (1 - setting.linear_fraction) * hist / hist.sum()
    )
    # The gain that fills 255 once the steepest bins sit at the cap: at each
    # breakpoint the m steepest are clipped, and the fill is linear in between. A bin
    # the frame lacks has no slope to clip, and would make the fill 0 * inf:
    # test_without_a_linear_share_two_temperatures_take_two_greys.
    steepest = np.sort(slope[slope > 0])[::-1]
    gains = setting.max_gain / steepest
    filled = setting.max_gain * np.arange(1, steepest.size + 1) + gains * (
        steepest.sum() - np.cumsum(steepest)
    )
    gain = np.interp(255, np.r_[0, filled], np.r_[0, gains])
    slope = np.minimum(gain * slope, setting.max_gain)
    # Levels sit at the bins' edges, half a count below their first, so the end bins
    # keep the slope `_grey` reads:
    # test_detail_shows_on_a_background_of_one_temperature.
    level = 127.5 + np.r_[0, np.cumsum(slope)] - slope.sum() / 2
    level = 255.0 * np.clip(level / 255.0, 0.0, 1.0) ** (1.0 / setting.ace)
    edges = (low + np.arange(level.size)) * BIN_COUNTS - 0.5
    return np.interp(np.arange(COUNTS), edges, level)


def _grey(frame: Layers, curve: np.ndarray, setting: Flir) -> np.ndarray:
    """The background takes the curve, squeezed inside the detail headroom; detail
    goes on top at the curve's slope there, times DDE.
    """
    low, high = frame
    at = np.clip(np.rint(low), 0, COUNTS - 1).astype(np.int64)
    if high is None:
        return np.rint(curve[at]).astype(np.uint8)
    squeeze = (255 - 2 * setting.detail_headroom) / 255
    background = setting.detail_headroom + squeeze * curve[at]
    detail = setting.dde * squeeze * np.gradient(curve)[at] * high
    return np.rint(np.clip(background + detail, 0, 255)).astype(np.uint8)


class _Flir:
    """FLIR's AGC, its curve damped from one call to the next."""

    def __init__(self, setting: Flir, step_s: float) -> None:
        self._setting = setting
        self._keep = math.exp(-step_s / setting.tau_s)
        self._curve: np.ndarray | None = None

    def __call__(self, frames: Sequence[np.ndarray]) -> list[np.ndarray]:
        split = [_layers(t_k, self._setting) for t_k in frames]
        curve = _transfer(split, self._setting)
        if self._curve is not None:
            curve = self._keep * self._curve + (1 - self._keep) * curve
        self._curve = curve
        return [_grey(frame, curve, self._setting) for frame in split]


def _each_by_clahe(frames: Sequence[np.ndarray]) -> list[np.ndarray]:
    return [_clahe(t_k) for t_k in frames]


class Agc:
    """8-bit grey from one camera's frames in order, its transfer curve damped over
    time as a thermal camera damps its AGC, so a sequence does not flicker.

    A still is a sequence of one. Without a step between frames, each frame takes its
    own curve. CLAHE takes each frame on its own.
    """

    def __init__(self, setting: Toning, step_s: float = math.inf) -> None:
        self._tone = (
            _each_by_clahe if isinstance(setting, Clahe) else _Flir(setting, step_s)
        )

    def __call__(self, t_k: np.ndarray) -> np.ndarray:
        """The next frame, `t_k`, in 8-bit grey."""
        (grey,) = self.together([t_k])
        return grey

    def together(self, frames: Sequence[np.ndarray]) -> list[np.ndarray]:
        """Frames of the next moment in 8-bit grey, through one curve where the AGC has
        one.
        """
        return self._tone(frames)
