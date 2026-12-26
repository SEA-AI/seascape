import math

import numpy as np
import pytest

from seascape.config import Camera, Microbolometer, substream
from seascape.outputs import microbolometer
from seascape.physics import lwir

PITCH_M = 12e-6


def goodman(x: float) -> float:
    """A clear circular pupil's MTF at `x` of its cutoff."""
    return 2 / math.pi * (math.acos(x) - x * math.sqrt(1 - x * x))


def test_the_band_s_mtf_lies_between_its_edges() -> None:
    nyquist = 1 / (2 * PITCH_M)
    band = microbolometer.diffraction_mtf(nyquist, 1.0, 290.0)
    short, long = (goodman(nyquist * lam) for lam in lwir.BAND_M)
    assert long < band < short


def test_nothing_passes_beyond_the_shortest_wavelength_s_cutoff() -> None:
    cutoff = 1 / (lwir.BAND_M[0] * 1.2)
    assert microbolometer.diffraction_mtf([0.0, cutoff], 1.2, 290.0) == pytest.approx(
        [1.0, 0.0]
    )


def test_the_lens_spreads_a_point_and_keeps_its_power() -> None:
    radiance = np.full((64, 64), 3.0)
    radiance[32, 32] = 30.0
    blurred = microbolometer.diffract(radiance, 1.0, PITCH_M, 290.0)
    assert (blurred - 3.0).sum() == pytest.approx(27.0, rel=0.01)
    assert blurred[32, 32] < 30.0
    assert blurred[32, 33] > 3.0


@pytest.mark.parametrize(
    ("spread", "sharp"),
    [
        ((1.4, PITCH_M, 290.0), (1.0, PITCH_M, 290.0)),
        ((1.0, PITCH_M, 290.0), (1.0, 17e-6, 290.0)),
        ((1.0, PITCH_M, 250.0), (1.0, PITCH_M, 400.0)),
    ],
    ids=["a slower lens", "a finer pixel", "a colder scene"],
)
def test_a_point_spreads_more_through_a_slower_lens_finer_pixels_or_a_colder_scene(
    spread: tuple[float, float, float], sharp: tuple[float, float, float]
) -> None:
    """A colder scene's Planck spectrum weights the longer, more diffracted waves."""
    radiance = np.full((64, 64), 3.0)
    radiance[32, 32] = 30.0

    peaks = [
        microbolometer.diffract(radiance, *lens)[32, 32] for lens in (spread, sharp)
    ]

    assert peaks[0] < peaks[1]


def test_vignetting_falls_as_the_fourth_power_of_the_cosine() -> None:
    hfov = math.radians(32.0)
    shade = microbolometer.falloff((512, 640), hfov)
    focal_px = 320 / math.tan(hfov / 2)
    corner = math.atan(math.hypot(319.5, 255.5) / focal_px)
    assert shade[0, 0] == pytest.approx(math.cos(corner) ** 4)
    assert shade.max() == pytest.approx(1.0, abs=1e-5)


@pytest.mark.parametrize("t_k", [240.0, microbolometer.NETD_BACKGROUND_K])
def test_the_noise_is_the_netd_s_radiance(t_k: float) -> None:
    netd_k = 0.05
    camera = Camera(
        band="ir",
        hfov_deg=32.0,
        width_px=256,
        height_px=256,
        microbolometer=Microbolometer(netd_k=netd_k),
    )
    radiance = np.full((256, 256), lwir.band_radiance(t_k))
    seen = microbolometer.seen(
        radiance,
        camera,
        microbolometer.Noise(camera.microbolometer, substream(0, "test"), 0.1),
    )
    background = microbolometer.NETD_BACKGROUND_K
    sigma = lwir.band_radiance(background + netd_k) - lwir.band_radiance(background)
    slope = lwir.band_radiance(t_k + netd_k) - lwir.band_radiance(t_k)
    assert seen.mean() == pytest.approx(t_k, abs=1e-3)
    assert seen.std() == pytest.approx(netd_k * sigma / slope, rel=0.02)


def frames(count: int, step_s: float, **bolometer: float) -> np.ndarray:
    """`count` frames of a camera's noise, in units of its temporal part's sigma."""
    unit = microbolometer.Noise(
        Microbolometer(netd_k=0.05), substream(0, "test"), step_s
    )
    noise = microbolometer.Noise(
        Microbolometer(netd_k=0.05, **bolometer), substream(1, "test"), step_s
    )
    sigma = unit((256, 256)).std()
    return np.stack([noise((256, 256)) for _ in range(count)]) / sigma


def test_the_noise_fades_by_its_time_constant_and_keeps_its_strength() -> None:
    first, *_, last = frames(6, 0.1, noise_tau_s=0.5)
    assert np.corrcoef(first.ravel(), last.ravel())[0, 1] == pytest.approx(
        math.exp(-1), abs=0.02
    )
    assert (first.std(), last.std()) == pytest.approx((1.0, 1.0), abs=0.02)


def test_a_fixed_pattern_stays_when_the_rest_averages_away() -> None:
    noise = frames(64, 0.1, noise_tau_s=0.05, fixed_pattern=1.5)
    left_of_fading = 1 / math.sqrt(64)
    assert noise.mean(axis=0).std() == pytest.approx(
        math.hypot(1.5, left_of_fading), abs=0.02
    )
    assert noise[0].std() == pytest.approx(math.hypot(1.5, 1.0), abs=0.03)


def lagging(tau_s: float) -> Camera:
    return Camera(
        band="ir",
        hfov_deg=24.0,
        width_px=640,
        height_px=64,
        microbolometer=Microbolometer(lag_tau_s=tau_s),
    )


def port_half() -> np.ndarray:
    """A frame whose left half glows."""
    radiance = np.zeros((64, 640))
    radiance[:, :320] = 1.0
    return radiance


def faced(to_port_deg: float) -> np.ndarray:
    """R_now_then of a camera that faced this far to port of where it does."""
    a = math.radians(to_port_deg)
    return np.array(
        [
            [math.cos(a), 0.0, -math.sin(a)],
            [0.0, 1.0, 0.0],
            [math.sin(a), 0.0, math.cos(a)],
        ]
    )


@pytest.mark.parametrize("step_s", [0.1, 1 / 30], ids=["one step", "several"])
def test_a_turn_to_starboard_smears_an_edge_to_the_right(step_s: float) -> None:
    tau_s, rate_deg_s = 0.02, 30.0
    camera = lagging(tau_s)
    turned = [(i * step_s, faced(rate_deg_s * i * step_s)) for i in range(5)]

    row = microbolometer.lag(port_half(), camera, turned)[32]

    trail_px = camera.focal_px * math.radians(rate_deg_s) * tau_s
    distance_px = np.arange(80) + 0.5
    assert row[:319] == pytest.approx(1.0)
    # Judgement: a pixel's width of a trail of 16 px, and the window's lost 1 %.
    assert row[320:400] == pytest.approx(np.exp(-distance_px / trail_px), abs=0.03)


def test_a_smear_outlasts_the_turn() -> None:
    """One time constant after a jump of 21 deg, exp(-1) of the old view is left."""
    tau_s = 0.02
    turned = [(0.0, np.eye(3)), (tau_s, np.eye(3)), (tau_s + 1e-6, faced(21.0))]
    row = microbolometer.lag(port_half(), lagging(tau_s), turned)[32]
    assert row[400] == pytest.approx(math.exp(-1), abs=0.01)


def test_a_steady_camera_s_lag_leaves_its_frame_alone() -> None:
    radiance = np.random.default_rng(0).uniform(30.0, 40.0, (64, 640))
    steady = [(0.0, np.eye(3)), (0.1, np.eye(3))]
    assert (microbolometer.lag(radiance, lagging(0.02), steady) == radiance).all()


def test_a_turn_out_and_back_between_frames_smears() -> None:
    turned = [(0.0, np.eye(3)), (0.01, faced(1.0)), (0.02, np.eye(3))]
    row = microbolometer.lag(port_half(), lagging(0.02), turned)[32]
    assert 0.0 < row[325] < 1.0


def test_a_camera_reads_the_smeared_frame() -> None:
    camera = lagging(0.02)
    noise = microbolometer.Noise(camera.microbolometer, substream(0, "test"), 0.1)
    turned = [(0.0, np.eye(3)), (0.1, faced(3.0))]
    radiance = 30.0 + port_half()
    seen_k = microbolometer.seen(radiance, camera, noise, turned)
    smeared = microbolometer.lag(radiance, camera, turned)
    assert seen_k == pytest.approx(lwir.brightness_temperature(smeared))
    assert seen_k[32, 325] > seen_k[32, 600]


def test_a_lag_takes_no_fisheye() -> None:
    camera = lagging(0.02).model_dump() | {"lens": {"fisheye": (0.1, 0.0, 0.0, 0.0)}}
    with pytest.raises(ValueError, match="pinhole"):
        Camera.model_validate(camera)
