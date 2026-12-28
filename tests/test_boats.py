"""The shape of a harbour's working boats."""

import typing

import numpy as np
import pytest

from seascape.physics import boats
from seascape.physics.buildings import Faces
from tests.shapes import polygons, shared

BOATS = typing.get_args(boats.BoatName.__value__)


def _grown(boat: boats.BoatName, seed: int = 0) -> Faces:
    return boats.grown(boat, np.random.default_rng(seed))


def _split(faces: Faces) -> tuple[list[np.ndarray], np.ndarray]:
    """The hull's four-cornered faces, and the deck drawn after them."""
    drawn = polygons(faces)
    at = next(i for i, face in enumerate(drawn) if len(face) > 4)
    return drawn[:at], drawn[at]


def _hull(faces: Faces) -> np.ndarray:
    return np.concatenate(_split(faces)[0])


@pytest.mark.parametrize(
    ("boat", "long_m", "beam_m"),
    [
        ("ferry", 66.4, 14.2),
        ("tug", 16.76, 5.94),
        ("trawler", 14.95, 6.5),
        ("potter", 7.98, 3.55),
    ],
)
def test_a_boat_is_as_large_as_published(
    boat: boats.BoatName, long_m: float, beam_m: float
) -> None:
    size_m = np.ptp(_hull(_grown(boat)), axis=0)
    assert size_m[:2] == pytest.approx([beam_m, long_m])


@pytest.mark.parametrize("boat", ["tug", "trawler", "potter"])
def test_a_bow_points_ahead_and_stands_highest(boat: boats.BoatName) -> None:
    hull = _hull(_grown(boat))
    assert hull[hull[:, 2].argmax(), 1] > 0.0


@pytest.mark.parametrize("boat", BOATS)
def test_a_hull_faces_outward(boat: boats.BoatName) -> None:
    faces = _grown(boat)
    skin = [face for face in _split(faces)[0] if face[:, 2].min() < 0.0]
    normals = [np.cross(f[1] - f[0], f[2] - f[0])[:2] for f in skin]
    middles = [f.mean(axis=0)[:2] for f in skin]
    assert min(n @ m for n, m in zip(normals, middles, strict=True)) > 0.0


def test_the_ferry_s_windows_lie_on_her_raked_side() -> None:
    """Her sides lean out from the waterline to the rail."""
    faces = _grown("ferry")
    skin, _ = _split(faces)
    edge = np.array([p for f in skin for p in f if f[:, 0].min() > 6.5])
    outer = [f for f in polygons(faces)[len(skin) + 1 :] if f[:, 0].min() > 6.5]
    panes = np.concatenate([f for f in outer if f[:, 2].max() < 7.5])
    up_m = np.unique(edge[:, 2])
    side_m = [edge[edge[:, 2] == z, 0].max() for z in up_m]
    off_m = panes[:, 0] - np.interp(panes[:, 2], up_m, side_m)
    # By hand: 7.5 m is under all that stands on her deck, and no pane is 0.1 m off.
    assert 0.0 < off_m.min() < off_m.max() < 0.1


@pytest.mark.parametrize("boat", BOATS)
def test_a_hull_goes_on_under_the_waves(boat: boats.BoatName) -> None:
    assert np.array(_grown(boat).corners)[:, 2].min() == pytest.approx(-boats.UNDER_M)


@pytest.mark.parametrize("boat", BOATS)
def test_a_deck_lies_inside_the_hull(boat: boats.BoatName) -> None:
    """The bow rakes back under the rail, so a deck cut to the rail's plan pokes out."""
    faces = _grown(boat)
    deck, skin = _split(faces)[1], _hull(faces)
    skin = skin[skin[:, 2] != deck[0, 2]]
    half_m = np.abs(skin[skin[:, 1].argmax(), 0])
    stem = skin[(np.abs(skin[:, 0]) <= half_m) & (skin[:, 1] > 0.0)]
    up_m = np.unique(stem[:, 2])
    ahead_m = [stem[stem[:, 2] == z, 1].max() for z in up_m]
    assert deck[:, 1].max() < np.interp(deck[0, 2], up_m, ahead_m)


@pytest.mark.parametrize("boat", BOATS)
def test_no_two_faces_of_a_boat_share_a_place(boat: boats.BoatName) -> None:
    assert not shared(_grown(boat))


@pytest.mark.parametrize("boat", BOATS)
def test_a_boat_s_paint_and_wear_vary_with_the_seed(boat: boats.BoatName) -> None:
    fleet = [_grown(boat, seed) for seed in range(8)]
    assert len({frozenset(faces.colours) for faces in fleet}) > 1
    assert min(max(faces.wear) for faces in fleet) > 0.1
    assert len({max(faces.wear) for faces in fleet}) == len(fleet)
