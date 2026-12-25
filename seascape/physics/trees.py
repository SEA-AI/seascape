"""The shape of a conifer: a trunk, and a crown of sprays of needles."""

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np

# Judgement: a crown a fifth as wide as its tree is tall, as boreal pine and spruce
# grow, and a trunk's width at its foot, over the same.
CROWN_RATIO = 0.2
TRUNK_RATIO = 0.02
TRUNK_SIDES = 5
# Judgement: a spray's length over its tree's height, and enough of them to hide the
# trunk.
SPRAY_LENGTH, SPRAYS = 0.025, 5000
# Judgement: how far a spray's needles stray from facing out of the crown.
NEEDLES = 0.2
# Judgement: a crown's whorls, a whorl's branches, and how far past its outline or short
# of it each ends.
WHORLS, BRANCHES, BRANCH_REACH = 12, 6, (0.5, 1.3)
# A crown's outline, height and radius over its tree's height and crown's radius: a
# spruce's spire, and a pine's round crown on a bare trunk.
SPECIES = {
    "spruce": ((0.02, 0.0), (0.06, 1.0), (0.4, 0.75), (0.7, 0.4), (1.0, 0.0)),
    "pine": ((0.3, 0.0), (0.4, 0.7), (0.7, 1.1), (0.9, 0.75), (1.0, 0.0)),
}


class Tree(NamedTuple):
    """Triangles 1 m tall, their foot at the origin, and the way each corner is lit."""

    points: np.ndarray  # (N, 3)
    faces: np.ndarray  # (M, 3)
    normals: np.ndarray  # (N, 3), unit


def conifer(outline: Sequence[tuple[float, float]], rng: np.random.Generator) -> Tree:
    """A tree of that `outline`, one of `SPECIES`."""
    turn = np.linspace(0.0, 2.0 * np.pi, TRUNK_SIDES, endpoint=False)
    side = np.column_stack([np.cos(turn), np.sin(turn), np.zeros(TRUNK_SIDES)])
    ring = np.arange(TRUNK_SIDES)
    bark = np.column_stack([ring, np.roll(ring, -1), np.full(TRUNK_SIDES, TRUNK_SIDES)])

    z = np.linspace(0.0, 1.0, 101)
    wide = CROWN_RATIO / 2 * np.interp(z, *np.transpose(outline))
    up = rng.choice(z, SPRAYS, p=wide / wide.sum())
    around = rng.uniform(0.0, 2.0 * np.pi, SPRAYS)
    whorl = (up * (WHORLS - 1)).astype(int)
    branch = (around / (2.0 * np.pi) * BRANCHES).astype(int)
    reach = rng.uniform(*BRANCH_REACH, (WHORLS, BRANCHES))[whorl, branch]
    # Even over the crown's cross-section, so most hang in its outer half.
    out = np.interp(up, z, wide) * reach * np.sqrt(rng.uniform(size=SPRAYS))
    middle = np.column_stack([out * np.cos(around), out * np.sin(around), up])
    corner = rng.standard_normal((SPRAYS, 3, 3))
    corner *= SPRAY_LENGTH / 2 / np.linalg.norm(corner, axis=2, keepdims=True)
    sprays = TRUNK_SIDES + 1 + np.arange(3 * SPRAYS).reshape(-1, 3)

    # A spray's needles face every way, so it is lit as its side of the crown is, not as
    # a flat plate.
    lit = np.column_stack([np.cos(around), np.sin(around), up])
    lit += rng.normal(scale=NEEDLES, size=lit.shape)
    normals = np.vstack([side, [0.0, 0.0, 1.0], np.repeat(lit, 3, axis=0)])
    return Tree(
        np.vstack(
            [
                side * TRUNK_RATIO / 2,
                [0.0, 0.0, up.max()],
                (middle[:, None] + corner).reshape(-1, 3),
            ]
        ),
        np.vstack([bark, sprays]),
        normals / np.linalg.norm(normals, axis=1)[:, None],
    )
