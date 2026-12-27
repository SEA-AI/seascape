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
def test_a_row_s_trunks_differ_in_height(kind: palms.PalmName) -> None:
    low_m, high_m = palms.PALMS[kind].trunk_m
    middles_m = [np.median(_crown(_grown(kind, seed))[:, 2]) for seed in range(12)]
    # By hand: twelve even draws span less than half their range once in 300.
    assert np.ptp(middles_m) > 0.5 * (high_m - low_m)


@KINDS
def test_dead_fronds_count_as_bark(kind: palms.PalmName) -> None:
    palm, tree = palms.PALMS[kind], _grown(kind)
    tidy = palm._replace(fronds=(palm.fronds[0], 0))
    pruned = palms.grow(tidy, np.random.default_rng(0))
    assert tree.leafy.sum() == pruned.leafy.sum()
    assert (~tree.leafy).sum() > (~pruned.leafy).sum()


@KINDS
def test_a_frond_faces_the_way_it_is_lit(kind: palms.PalmName) -> None:
    tree = _grown(kind)
    leaves = tree.faces[tree.leafy]
    a, b, c = np.moveaxis(tree.points[leaves], 1, 0)
    facing = np.cross(b - a, c - a)
    assert ((facing * tree.normals[leaves[:, 0]]).sum(axis=1) > 0.0).all()


def test_a_fan_palm_is_taller_and_its_crown_narrower() -> None:
    fan, date = _crown(_grown("fan")), _crown(_grown("date"))
    assert np.median(fan[:, 2]) > np.median(date[:, 2])
    assert np.ptp(fan[:, 0]) < 0.7 * np.ptp(date[:, 0])
