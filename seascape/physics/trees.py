"""The shape of a conifer: rings of a ragged crown on a trunk."""

from collections.abc import Sequence

import numpy as np

# Judgement: crown width over tree height, as in boreal pine and spruce.
CROWN_RATIO = 0.2
# Judgement: the closest stems, 1.5 crowns apart, over their mean height.
SPACING = 1.5 * CROWN_RATIO
# Judgement: a mixed-age stand's shortest and tallest over its mean.
SPREAD = (0.6, 1.4)
SPECIES = {
    "spruce": ((0.0, 0.1), (0.06, 0.1), (0.1, 1.0), (0.4, 0.75), (0.7, 0.4), (1.0, 0)),
    "pine": ((0.0, 0.1), (0.45, 0.1), (0.5, 0.7), (0.7, 1.1), (0.9, 0.75), (1.0, 0)),
}
# Judgement: whorls and sides of a crown, and how far each strays from its outline.
WHORLS, SIDES, RAGGED = 12, 9, 0.35
# Visible reflectance, linear RGB, darkest and lightest. Judgement: a conifer stand's
# few percent.
FOLIAGE_RGB = ((0.012, 0.022, 0.008, 1.0), (0.035, 0.05, 0.016, 1.0))


def conifer(
    outline: Sequence[tuple[float, float]], rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """A tree 1 m tall, its foot at the origin and +Z up its trunk: points (N, 3) and
    quads (M, 4). `outline`, one of `SPECIES`, runs from root to tip, each height over
    the tree's with the radius over the crown's.
    """
    up, wide = np.transpose(outline)
    z = np.union1d(up, np.linspace(0.0, 1.0, WHORLS))
    ragged = 1.0 + RAGGED * rng.uniform(-1.0, 1.0, (len(z), SIDES))
    r = CROWN_RATIO / 2 * np.interp(z, up, wide)[:, None] * ragged
    turn = np.linspace(0.0, 2.0 * np.pi, SIDES, endpoint=False)
    points = np.stack(
        [r * np.cos(turn), r * np.sin(turn), np.broadcast_to(z[:, None], r.shape)],
        axis=-1,
    )
    ring = np.arange(SIDES)
    beside = (ring + 1) % SIDES
    side = np.column_stack([ring, beside, beside + SIDES, ring + SIDES])
    faces = side + SIDES * np.arange(len(z) - 1)[:, None, None]
    return points.reshape(-1, 3), faces.reshape(-1, 4)
