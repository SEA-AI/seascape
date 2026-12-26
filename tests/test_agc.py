"""The thermal camera's two outputs: 16-bit counts, and 8-bit grey after AGC."""

import math
import tomllib
from collections.abc import Sequence

import cv2
import numpy as np
import pytest

from seascape.config import PRESETS, Agc, Camera, Clahe
from seascape.outputs import agc

SHIPPED = {"factory": Agc()} | {
    path.stem: Agc.model_validate(tomllib.loads(path.read_text()))
    for path in sorted((PRESETS / "agc").glob("*.toml"))
    if path.stem != "clahe"
}
shipped = pytest.mark.parametrize("setting", SHIPPED.values(), ids=SHIPPED.keys())


def column(*t_k: float) -> np.ndarray:
    return np.array(t_k)[:, None]


def linear() -> agc.Agc:
    return agc.Agc(Agc(information_based=False, linear_fraction=1.0, ace=1.0))


def test_a_frame_is_stretched_to_the_full_range_with_its_middle_mid_grey() -> None:
    """Catches a gamma encode, which puts 0.5 at 0.74."""
    grey = linear()(column(270.0, 285.0, 300.0)).ravel().astype(int)
    assert grey == pytest.approx([0, 128, 255], abs=1)


@shipped
def test_a_target_is_not_flattened_to_white(setting: Agc) -> None:
    """A percentile stretch would trim the few rows a distant hull occupies."""
    grey = agc.Agc(setting)(column(*[285.0] * 200, *[300.0] * 5)).ravel().astype(int)
    black = setting.detail_headroom if setting.information_based else 0
    assert (grey[0], grey[-1]) == pytest.approx((black, 255 - black), abs=1)


@shipped
def test_a_frame_of_one_temperature_is_mid_grey_bent_by_ace(setting: Agc) -> None:
    mid = 255 * 0.5 ** (1 / setting.ace)
    if setting.information_based:
        mid = setting.detail_headroom + (255 - 2 * setting.detail_headroom) / 255 * mid
    mid = round(mid)
    assert agc.Agc(setting)(column(290.0, 290.0)).ravel().tolist() == [mid, mid]


@pytest.mark.parametrize("t_k", [290.0, 290.03])
def test_a_frame_of_one_temperature_is_mid_grey_at_either_end_of_a_bin(t_k) -> None:
    setting = Agc(information_based=False, ace=1.0, max_gain=100.0)
    assert agc.Agc(setting)(column(t_k, t_k)).ravel().tolist() == [128, 128]


def test_a_hot_exhaust_leaves_the_scene_its_contrast() -> None:
    """A sea and hull 10 K apart, and a hundredth of the frame at 230 C: linear gives
    the scene a few greys, equalisation most of them.
    """
    rng = np.random.default_rng(0)
    scene = rng.uniform(283.0, 293.0, (99, 100))
    t_k = np.vstack([scene, np.full((1, 100), 503.15)])
    assert np.ptp(linear()(t_k)[:-1]) < 15
    assert np.ptp(agc.Agc(Agc())(t_k)[:-1]) > 180


def textured() -> np.ndarray:
    """A smooth 285-290 K sea and, in it, a 1 K checkerboard at 288.5 K."""
    t_k = np.linspace(285.0, 290.0, 256)[:, None] * np.ones((1, 256))
    t_k[120:136, 120:136] = 288.5 + np.indices((16, 16)).sum(axis=0) % 2 - 0.5
    return t_k


def test_detail_takes_greys_from_a_smooth_background() -> None:
    """A textured target among the sea's own temperatures: information-based gives
    it more greys than plateau does, and the smooth sea fewer.
    """
    t_k = textured()
    target, sea = np.s_[124:132, 124:132], np.s_[:100]
    plateau = agc.Agc(Agc(information_based=False, max_gain=100.0))(t_k)
    boson = agc.Agc(Agc(detail_headroom=0, max_gain=100.0))(t_k)
    assert np.ptp(boson[target]) > np.ptp(plateau[target])
    assert np.ptp(boson[sea]) < np.ptp(plateau[sea])


def rippled(
    bands_k: Sequence[tuple[float, float]], ripples_k: Sequence[float]
) -> np.ndarray:
    """Bands of 64 rows, each a ramp between two temperatures with a ripple on it."""
    sign = (-1.0) ** np.add.outer(np.arange(64), np.arange(64))
    return np.concatenate(
        [
            np.linspace(*ends_k, 64)[:, None] + ripple_k * sign
            for ends_k, ripple_k in zip(bands_k, ripples_k, strict=True)
        ]
    )


def spans(grey: np.ndarray) -> np.ndarray:
    """The greys each band of 64 rows covers, clear of the steps between them, which are
    detail themselves.
    """
    rows = grey.astype(float).mean(axis=1).reshape(-1, 64)[:, 8:-8]
    return np.ptp(rows, axis=1)


WEIGHTED = {
    "linear_fraction": 0.0,
    "max_gain": 100.0,
    "plateau": 1.0,
    "ace": 1.0,
    "detail_headroom": 0,
}


def test_a_smooth_sky_leaves_most_greys_to_a_rippled_sea() -> None:
    t_k = rippled([(260.0, 262.0), (270.0, 272.0)], [0.0, 0.05])
    sky, sea = spans(agc.Agc(Agc(**WEIGHTED))(t_k))
    assert sky < 0.1 * sea


def test_greys_go_in_proportion_to_detail() -> None:
    """Of two seas alike but for their ripple, twice as strong on one."""
    t_k = rippled([(260.0, 264.0), (280.0, 284.0)], [0.2, 0.4])
    faint, strong = spans(agc.Agc(Agc(**WEIGHTED))(t_k))
    assert strong == pytest.approx(2.0 * faint, rel=0.1)


def test_a_smooth_camera_leaves_the_greys_to_the_one_beside_it() -> None:
    frames = [
        rippled([ends_k], [ripple_k])
        for ends_k, ripple_k in (((270.0, 272.0), 0.05), ((260.0, 262.0), 0.0))
    ]
    (sea,), (sky,) = map(spans, agc.Agc(Agc(**WEIGHTED)).together(frames))
    assert sky < 0.1 * sea


def test_rounding_is_no_detail() -> None:
    """Counts step once a row or less on the first of two smooth ramps, which leaves it
    more rounding than the second. The frame equalises as plateau does.
    """
    t_k = rippled([(260.0, 260.2), (260.2, 260.8)], [0.0, 0.0])
    boson, plateau = (
        spans(agc.Agc(Agc(**WEIGHTED | {"information_based": on}))(t_k))
        for on in (True, False)
    )
    # By hand: the first ramp's 20 counts span about 90 greys, so one spans under 5.
    assert boson == pytest.approx(plateau, abs=5)


def test_the_headroom_keeps_the_background_off_the_ends() -> None:
    """A smooth ramp has no detail: information-based, it spans the curve squeezed
    inside the headroom.
    """
    t_k = np.linspace(280.0, 300.0, 256)[:, None] * np.ones((1, 8))
    grey = agc.Agc(Agc(detail_headroom=40))(t_k).astype(int)
    assert (grey.min(), grey.max()) == pytest.approx((40, 215), abs=1)


def test_dde_gains_the_detail() -> None:
    t_k = textured()
    spread = [
        np.ptp(agc.Agc(Agc(dde=dde))(t_k)[124:132, 124:132]) for dde in (0.5, 1.0, 2.0)
    ]
    assert spread == sorted(spread)
    assert spread[0] < spread[-1]


@shipped
def test_noise_on_a_uniform_frame_gains_at_most_the_cap(setting: Agc) -> None:
    """A linear stretch would spread 50 mK of noise across all 256 greys. Noise is
    detail, so DDE above 1 gains it past the cap.
    """
    t_k = np.random.default_rng(0).normal(290.0, 0.05, (64, 64))
    grey = agc.Agc(setting)(t_k)
    dde = max(setting.dde, 1.0) if setting.information_based else 1.0
    assert abs(grey.mean() - 128) < 5
    noise_14bit_counts = t_k.std() / 0.04
    assert grey.std() < 1.05 * dde * setting.max_gain * noise_14bit_counts


def test_detail_shows_on_a_background_of_one_temperature() -> None:
    """Such a background fills one bin, both ends of the curve."""
    t_k = np.full((64, 64), 290.0)
    t_k[::8, ::8] += 0.05
    assert np.ptp(agc.Agc(Agc())(t_k)) > 0


def test_one_noisy_pixel_leaves_a_smooth_frame_its_greys() -> None:
    t_k = np.linspace(285.0, 290.0, 512)[:, None] * np.ones((1, 640))
    smooth = agc.Agc(Agc(**WEIGHTED))(t_k)
    t_k[256, 320] += 2.0
    noisy = agc.Agc(Agc(**WEIGHTED))(t_k)
    assert np.ptp(noisy[:200]) > 0.8 * np.ptp(smooth[:200])


def test_without_a_linear_share_two_temperatures_take_two_greys() -> None:
    """The counts between them hold no slope, and must not make the curve NaN."""
    t_k = np.repeat([[290.0, 310.0]], 10, axis=0)
    grey = agc.Agc(Agc(information_based=False, linear_fraction=0.0))(t_k)
    assert (grey[:, 0] < grey[:, 1]).all()


@shipped
def test_without_a_step_each_frame_takes_its_own_curve(setting: Agc) -> None:
    tone = agc.Agc(setting)
    tone(column(280.0, 290.0))
    after = column(290.0, 300.0)
    assert tone(after).tolist() == agc.Agc(setting)(after).tolist()


@shipped
def test_the_curve_follows_a_step_change_over_the_time_constant(setting: Agc) -> None:
    """A hot target entering must not flash the background: after one time constant
    the curve has moved 1 - 1/e of the way, and after many it has arrived. The middles
    of the bands hold no detail.
    """
    before, after = (
        np.repeat(column(*t_k), 20, axis=0)
        for t_k in ((280.0, 290.0), (270.0, 280.0, 300.0))
    )
    was, becomes = (
        float(agc.Agc(setting)(t_k)[at, 0]) for t_k, at in ((before, 10), (after, 30))
    )
    assert abs(becomes - was) > 40
    tone = agc.Agc(setting, setting.tau_s / 10)
    tone(before)
    for _ in range(9):
        tone(after)
    moved = 1 - math.exp(-1)
    # By hand: half a grey of rounding on each of the two.
    assert tone(after)[30, 0] == pytest.approx(was + moved * (becomes - was), abs=1.01)
    for _ in range(200):
        tone(after)
    assert tone(after).tolist() == agc.Agc(setting)(after).tolist()


@pytest.mark.parametrize("step_k", [6.0, -6.0])
def test_the_curve_slides_no_faster_than_its_level_rate(step_k: float) -> None:
    """The whole scene warms or cools at once. The curve reaches it at a steady rate,
    so the grey is off by the same amount less after each second.
    """
    setting = Agc(level_rate_k_s=2.0, tau_s=1e-3, information_based=False)
    scene = np.linspace(280.0, 300.0, 200)[:, None] * np.ones((1, 4))
    tone = agc.Agc(setting, 0.1)
    start = tone(scene)[100, 0]
    greys = [tone(scene + step_k)[100, 0] for _ in range(40)]
    off = np.sign(step_k) * (np.array(greys, dtype=float) - start)
    assert off[0] > 50
    # By hand: at 0.2 K a frame, 5.8 of the 6 K are left after the first, 2 after the
    # twentieth and none after the thirtieth. Three greys are the curve's bends.
    assert off[19] == pytest.approx(off[0] * 2.0 / 5.8, abs=3.0)
    assert np.abs(off[30:]).max() <= 1


def test_a_bland_frame_does_not_throw_the_level() -> None:
    """A uniform view, as fog gives, then a scene around the same temperature."""
    setting = Agc(level_rate_k_s=0.6)
    scene = np.linspace(280.0, 300.0, 200)[:, None] * np.ones((1, 4))
    tone = agc.Agc(setting, 1.0)
    tone(np.full_like(scene, 290.0))
    assert tone(scene).mean() == pytest.approx(agc.Agc(setting)(scene).mean(), abs=5)


def test_a_held_level_leaves_the_curve_its_new_shape() -> None:
    """A narrower scene, a little warmer: its middle rows take the contrast of its own
    curve at once.
    """
    setting = Agc(level_rate_k_s=0.1, tau_s=1e-3, information_based=False)
    wide, narrow = (
        290.0 + np.linspace(-half_k, half_k, 200)[:, None] for half_k in (10.0, 2.0)
    )
    tone = agc.Agc(setting, 0.1)
    tone(wide)
    held, own = (
        int(np.ptp(grey[80:120]))
        for grey in (tone(narrow + 0.5), agc.Agc(setting)(narrow))
    )
    # By hand: half a grey of rounding at each end of each.
    assert held == pytest.approx(own, abs=2)


def test_clahe_gives_each_tile_its_own_curve() -> None:
    """290 K is the hottest of the tiles at the bottom left and the coldest of those at
    the top right. One curve over the frame would give it one grey.
    """
    up = np.linspace(0.0, 10.0, 512)[:, None]
    t_k = np.where(np.arange(640) < 320, 280.0 + up, 290.0 + up)
    grey = agc.Agc(Clahe(kind="clahe"))(t_k).astype(int)
    assert (grey.min(), grey.max()) == (0, 255)
    assert grey[-1, 0] > grey[0, -1] + 10


def test_clahe_leaves_noise_on_a_bland_frame_grain() -> None:
    """50 mK of noise and one hot patch: without the contrast limit, each tile spreads
    its noise over all 256 greys.
    """
    t_k = np.random.default_rng(0).normal(290.0, 0.05, (512, 640))
    t_k[:20, :20] = 300.0
    assert agc.Agc(Clahe(kind="clahe"))(t_k)[256:].std() < 10


def test_cameras_toned_together_share_a_curve() -> None:
    warm, cold = column(290.0, 300.0), column(270.0, 290.0)
    a, b = agc.Agc(Agc(information_based=False)).together([warm, cold])
    assert a[0] == b[1]


def test_clahe_tones_each_camera_on_its_own() -> None:
    frames = [column(290.0, 300.0), column(270.0, 290.0)]
    tone = agc.Agc(Clahe(kind="clahe"))
    toned = [t.tolist() for t in tone.together(frames)]
    assert toned == [tone(t_k).tolist() for t_k in frames]


def test_an_eo_camera_takes_no_agc() -> None:
    with pytest.raises(ValueError, match="agc"):
        Camera(
            band="eo",
            hfov_deg=45.0,
            width_px=64,
            height_px=48,
            agc={"information_based": False},
        )


def test_counts_survive_a_png(tmp_path) -> None:
    t_k = column(271.234, 300.987)
    path = tmp_path / "frame.png"
    cv2.imwrite(str(path), agc.counts(t_k))
    assert agc.kelvin(path) == pytest.approx(t_k, abs=0.005)


def test_an_8_bit_image_has_no_temperatures(tmp_path) -> None:
    path = tmp_path / "frame.png"
    cv2.imwrite(str(path), np.zeros((2, 2), np.uint8))
    assert agc.kelvin(path) is None


def test_a_temperature_past_16_bits_raises() -> None:
    with pytest.raises(ValueError, match="overflows"):
        agc.counts(column(700.0))
