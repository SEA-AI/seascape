"""The shape of a harbour's cranes."""

import cv2
import numpy as np
import pytest

from seascape.physics import cranes
from seascape.physics.buildings import Faces, Part

SEEDS = range(8)


def _grown(crane: cranes.CraneName, seed: int = 0) -> Faces:
    return cranes.grown(crane, np.random.default_rng(seed))


def _polygons(faces: Faces) -> list[np.ndarray]:
    return np.split(np.array(faces.corners), np.cumsum(faces.sizes)[:-1])


def _hook(faces: Faces) -> np.ndarray:
    """The middle of its hook."""
    drawn = zip(_polygons(faces), faces.colours, strict=True)
    return np.concatenate([p for p, rgb in drawn if rgb == cranes.HOOK]).mean(axis=0)


def _reach_m(faces: Faces) -> tuple[float, float]:
    """How far from the axis it turns about its hook hangs, and how high its boom is."""
    out_m = float(np.hypot(*_hook(faces)[:2]))
    return out_m, float(np.array(faces.corners)[:, 2].max())


@pytest.mark.parametrize("crane", ["mobile", "hoist"])
def test_a_crane_stands_on_the_ground(crane: cranes.CraneName) -> None:
    assert np.array(_grown(crane).corners)[:, 2].min() == pytest.approx(0.0, abs=0.03)


def test_a_mobile_crane_stands_on_four_props_as_far_apart_as_published() -> None:
    grounded = [p for p in _polygons(_grown("mobile")) if (p[:, 2] == 0.0).all()]
    across, along = np.ptp(np.concatenate(grounded)[:, :2], axis=0) - cranes.PAD_M
    assert (across, along) == pytest.approx((12.5, 12.5))


def test_every_wheel_hangs_under_the_frame() -> None:
    faces = _grown("mobile")
    drawn = list(zip(_polygons(faces), faces.colours, strict=True))
    tyres = np.concatenate([p for p, rgb in drawn if rgb == cranes.TYRE])
    # Judgement: the frame is what is dark between the wheels' tops and the props'.
    frame = np.concatenate(
        [p for p, rgb in drawn if rgb == cranes.DARK and p[:, 2].max() < 2.8]
    )
    out_m = np.abs(frame[frame[:, 2] > 2.0][:, 0]).max()
    assert np.abs(tyres[:, 0]).max() - out_m < cranes.WHEEL_M[0] / 2


def test_a_boom_lifts_the_higher_the_nearer_its_hook_hangs() -> None:
    """The maker draws it 30 m out with its tip 58 m up; the wheel there adds 0.65 m."""
    reached = sorted(_reach_m(_grown("mobile", seed)) for seed in SEEDS)
    out_m, up_m = np.array(reached).T
    assert np.ptp(out_m) > 10.0
    assert (np.diff(up_m) <= 0.0).all()
    assert np.interp(30.0, out_m, up_m) == pytest.approx(58.7, abs=2.0)


def test_a_hook_hangs_no_further_out_than_published() -> None:
    out_m = [_reach_m(_grown("mobile", seed))[0] for seed in range(100)]
    assert 10.5 <= min(out_m) < 14.0
    assert 44.0 < max(out_m) <= 48.0


def test_a_boom_turns_over_the_water() -> None:
    hooks = np.array([_hook(_grown("mobile", seed)) for seed in SEEDS])
    assert (hooks[:, 1] > 0.0).all()
    assert np.ptp(np.degrees(np.arctan2(hooks[:, 0], hooks[:, 1]))) > 45.0


def test_a_hoist_is_as_large_as_published() -> None:
    faces = _grown("hoist")
    corners = np.array(faces.corners)
    assert np.ptp(corners[:, 0]) == pytest.approx(6.76, abs=0.2)
    assert corners[:, 2].max() == pytest.approx(6.10)


def test_a_mast_passes_a_hoist_from_the_front() -> None:
    aloft = [
        p
        for p in _polygons(_grown("hoist"))
        if p[:, 2].min() > 5.0 and p[:, 1].max() > 0.0
    ]
    assert not [p for p in aloft if p[:, 0].min() < 2.0 and p[:, 0].max() > -2.0]


def test_a_sling_is_as_long_as_published() -> None:
    faces = _grown("hoist")
    drawn = zip(_polygons(faces), faces.colours, strict=True)
    band = np.concatenate([p for p, rgb in drawn if rgb == cranes.WEBBING])
    edge = np.unique(band[band[:, 1] == band[:, 1].min()].round(6), axis=0)
    long_m = np.hypot(*np.diff(edge[:, [0, 2]], axis=0).T).sum()
    assert long_m == pytest.approx(7.92, abs=0.05)


@pytest.mark.parametrize("crane", ["mobile", "hoist"])
def test_no_two_faces_of_a_crane_share_a_place(crane: cranes.CraneName) -> None:
    """Cycles draws two sheets in one plane black where they overlap."""
    planes: dict[tuple[float, ...], list[np.ndarray]] = {}
    for face in _polygons(_grown(crane)):
        normal = np.cross(face[1] - face[0], face[2] - face[0])
        normal /= np.linalg.norm(normal)
        key = (*np.round(normal, 3) + 0.0, round(float(normal @ face[0]), 3))
        planes.setdefault(key, []).append(face)
    for (*normal, _), faces in planes.items():
        flat = [i for i in range(3) if i != np.argmax(np.abs(normal))]
        plans = [face[:, flat].astype(np.float32) for face in faces]
        for i, plan in enumerate(plans):
            for other in plans[:i]:
                shared_m2, _ = cv2.intersectConvexConvex(plan, other)
                assert shared_m2 < 1e-3, (normal, plan, other)


def test_only_tyres_and_slings_are_not_steel() -> None:
    faces = _grown("hoist")
    soft = {
        rgb
        for rgb, part in zip(faces.colours, faces.parts, strict=True)
        if part is Part.TRIM
    }
    assert soft == {cranes.TYRE, cranes.WEBBING}
