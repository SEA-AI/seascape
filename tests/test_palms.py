"""The shape of a palm."""

import numpy as np
import pytest

from seascape.physics import palms, trees

KINDS = pytest.mark.parametrize("kind", palms.PALMS)


def _grown(kind: palms.PalmName, seed: int = 0) -> trees.Tree:
    return palms.grow(palms.PALMS[kind], np.random.default_rng(seed))


def _crown(tree: trees.Tree) -> np.ndarray:
    return tree.points[np.unique(tree.faces[tree.leafy])]


@KINDS
def test_a_palm_is_a_bare_trunk_under_one_crown(kind: palms.PalmName) -> None:
    palm, tree = palms.PALMS[kind], _grown(kind)
    crown = _crown(tree)
    assert tree.points[:, 2].min() == 0.0
    assert crown[:, 2].min() > 0.4 * palm.trunk_m[0]
    middle = np.median(crown[:, :2], axis=0)
    reach_m = np.linalg.norm(crown[:, :2] - middle, axis=1).max()
    # Judgement: arched fronds reach less than their length, and more than half of it.
    assert 0.5 * palm.frond_m < reach_m < 1.3 * palm.frond_m


@KINDS
def test_no_two_palms_are_alike(kind: palms.PalmName) -> None:
    assert _grown(kind, 0).points[:, 2].max() != _grown(kind, 1).points[:, 2].max()


@KINDS
def test_a_frond_faces_the_way_it_is_lit(kind: palms.PalmName) -> None:
    tree = _grown(kind)
    a, b, c = np.moveaxis(tree.points[tree.faces], 1, 0)
    facing = np.cross(b - a, c - a)
    agree = (facing * tree.normals[tree.faces[:, 0]]).sum(axis=1) > 0.0
    # By hand: the crown bends a leaf's lighting off its own side, past it on a few.
    assert agree.mean() > 0.9


def test_a_fan_palm_is_taller_and_its_crown_narrower() -> None:
    fan, date = _crown(_grown("fan")), _crown(_grown("date"))
    assert np.median(fan[:, 2]) > np.median(date[:, 2])
    assert np.ptp(fan[:, 0]) < 0.7 * np.ptp(date[:, 0])
