"""The shape of a tree: a trunk, its branches, and the clumps of foliage they carry.

A crown reads as a tree by its clumps, each lit on its own sunny side and dark below,
after Weber & Penn, Creation and Rendering of Realistic Trees, SIGGRAPH 1995: branches
leave a trunk by a species' own angle and length, and carry the leaves.
"""

from collections.abc import Mapping
from typing import Literal, NamedTuple

import numpy as np

type SpeciesName = Literal["pine", "spruce", "birch", "bare"]
type Rgba = tuple[float, float, float, float]

# Judgement: the closest stems, over their mean height.
SPACING = 0.27
# Judgement: a mixed-age stand's shortest and tallest over its mean.
SPREAD = (0.55, 1.45)
# Judgement: undergrowth's heights and closest stems, over the trees' mean height.
BUSH_SPREAD = (0.08, 0.45)
BUSH_SPACING = 0.16
# Judgement: undergrowth's places on an island. More of them than this take more memory
# than the trees do.
BUSHES_MAX = 1e6
# Judgement: how much of its density undergrowth keeps past the wood of an island all
# forest.
BUSH_STRAY = 0.12
# Judgement: how many different trees of each species a wood repeats. It is spring, so
# some are bare.
STAND: Mapping[SpeciesName, int] = {"pine": 6, "spruce": 3, "birch": 2, "bare": 1}
BUSHES: Mapping[SpeciesName, int] = {"spruce": 1, "birch": 2, "bare": 1, "pine": 1}

GOLDEN_RAD = np.pi * (3.0 - np.sqrt(5.0))
SIDES = 5
# Judgement: how far a leaf strays from facing out of its clump.
SCATTER = 0.25
# Judgement: how much of a clump's lighting is its crown's side, not its own.
CROWN_SHARE = 0.4


class Species(NamedTuple):
    """A tree 1 m tall. Judgement throughout, by eye on Nordic shores."""

    # Height and radius over the crown's height and radius, up its outline.
    outline: tuple[tuple[float, float], ...]
    crown: float  # the crown's radius
    branches: int
    rise: float  # a branch's climb over its length, at the foot and at the top
    rise_top: float
    clump: float  # a clump's radius
    flat: float  # its height over its width
    along: tuple[float, float]  # where on its branch clumps sit
    clumps: int  # per branch
    leaves: int
    leaf: float  # a leaf's or a spray's length
    # Visible reflectance, linear RGB, of the darkest and the lightest tree.
    leaf_rgb: tuple[Rgba, Rgba]
    bark_rgb: tuple[Rgba, Rgba]
    passed: float  # a leaf's transmittance over all it does not absorb


_BIRCH = Species(
    outline=((0.1, 0.2), (0.22, 0.7), (0.5, 1.0), (0.75, 0.75), (0.92, 0.35), (1, 0)),
    crown=0.22,
    branches=34,
    rise=0.7,
    rise_top=1.6,
    clump=0.06,
    flat=0.9,
    along=(0.35, 1.0),
    clumps=4,
    leaves=26_000,
    leaf=0.013,
    leaf_rgb=((0.1, 0.12, 0.02, 1.0), (0.24, 0.25, 0.04, 1.0)),
    bark_rgb=((0.1, 0.1, 0.09, 1.0), (0.3, 0.3, 0.28, 1.0)),
    passed=0.45,
)
SPECIES: Mapping[SpeciesName, Species] = {
    "pine": Species(
        outline=(
            (0.15, 0.2),
            (0.3, 0.75),
            (0.5, 1.0),
            (0.7, 0.85),
            (0.88, 0.5),
            (1.0, 0.05),
        ),
        crown=0.24,
        branches=30,
        rise=0.2,
        rise_top=0.9,
        clump=0.06,
        flat=0.65,
        along=(0.4, 1.0),
        clumps=3,
        leaves=34_000,
        leaf=0.013,
        leaf_rgb=((0.028, 0.045, 0.022, 1.0), (0.07, 0.09, 0.04, 1.0)),
        bark_rgb=((0.1, 0.06, 0.04, 1.0), (0.22, 0.12, 0.07, 1.0)),
        passed=0.15,
    ),
    "spruce": Species(
        outline=(
            (0.04, 0.7),
            (0.12, 1.0),
            (0.4, 0.75),
            (0.7, 0.42),
            (0.9, 0.15),
            (1, 0),
        ),
        crown=0.16,
        branches=70,
        rise=-0.35,
        rise_top=0.3,
        clump=0.026,
        flat=0.5,
        along=(0.25, 1.0),
        clumps=4,
        leaves=26_000,
        leaf=0.013,
        leaf_rgb=((0.018, 0.034, 0.016, 1.0), (0.04, 0.062, 0.026, 1.0)),
        bark_rgb=((0.06, 0.05, 0.04, 1.0), (0.12, 0.1, 0.08, 1.0)),
        passed=0.1,
    ),
    "birch": _BIRCH,
    # Not yet in leaf: its leaves are twigs.
    "bare": _BIRCH._replace(
        crown=0.2,
        branches=40,
        flat=1.0,
        leaves=16_000,
        leaf=0.012,
        leaf_rgb=((0.08, 0.075, 0.06, 1.0), (0.15, 0.14, 0.115, 1.0)),
        bark_rgb=((0.12, 0.11, 0.1, 1.0), (0.25, 0.23, 0.2, 1.0)),
        passed=0.0,
    ),
}


class Tree(NamedTuple):
    """Triangles 1 m tall, foot at the origin, +Z up the trunk, and the way each corner
    is lit.
    """

    points: np.ndarray  # (N, 3)
    faces: np.ndarray  # (M, 3)
    normals: np.ndarray  # (N, 3), unit
    leafy: np.ndarray  # (M,) whether a face is foliage, not bark


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def _limbs(
    start: np.ndarray, end: np.ndarray, radius: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Spikes from `start` (N, 3), `radius` (N,) wide there, to a point at `end`."""
    along = _unit(end - start)
    side = _unit(np.cross(along, [0.31, 0.95, 0.05]))
    other = np.cross(along, side)
    turn = np.linspace(0.0, 2.0 * np.pi, SIDES, endpoint=False)
    around = (
        np.cos(turn)[None, :, None] * side[:, None]
        + np.sin(turn)[None, :, None] * other[:, None]
    )
    ring = start[:, None] + radius[:, None, None] * around
    points = np.concatenate([ring, end[:, None]], axis=1).reshape(-1, 3)
    normals = np.concatenate([around, along[:, None]], axis=1).reshape(-1, 3)
    i = np.arange(SIDES)
    one = np.column_stack([i, np.roll(i, -1), np.full(SIDES, SIDES)])
    faces = one + (SIDES + 1) * np.arange(len(start))[:, None, None]
    return points, faces.reshape(-1, 3), normals


def grow(species: Species, rng: np.random.Generator) -> Tree:
    """One tree of `species`, no two alike.

    Judgement: every number here, by eye, as `Species`.
    """
    n = species.branches
    outline = np.transpose(species.outline)
    low = outline[0, 0]
    # More branches where the crown is wide.
    z = np.linspace(low, 0.97, 200)
    share = np.cumsum(np.interp(z, *outline) + 0.15)
    up = np.interp((np.arange(n) + rng.uniform(size=n)) / n * share[-1], share, z)
    turn = GOLDEN_RAD * np.arange(n) + rng.normal(scale=0.4, size=n)
    reach = species.crown * np.interp(up, *outline) * rng.uniform(0.4, 1.25, n)
    # Each tree grows to the light on one side.
    lean = rng.uniform(0.0, 2.0 * np.pi)
    reach *= 1.0 + 0.25 * np.cos(turn - lean)
    share_up = (up - low) / (1.0 - low)
    rise = species.rise + (species.rise_top - species.rise) * share_up
    out = np.column_stack([np.cos(turn), np.sin(turn), np.zeros(n)])
    tip = out * reach[:, None]
    tip[:, 2] = up
    foot = np.column_stack([np.zeros((n, 2)), np.maximum(up - rise * reach, 0.05)])

    limbs = _limbs(
        np.vstack([[0.0, 0.0, 0.0], foot]),
        np.vstack([[0.0, 0.0, 1.0], tip]),
        np.append(0.007, 0.0008 + 0.008 * reach),
    )

    at = rng.uniform(*species.along, (n, species.clumps))
    at[:, 0] = species.along[1]
    middle = (foot[:, None] + at[..., None] * (tip - foot)[:, None]).reshape(-1, 3)
    size = species.clump * rng.uniform(0.6, 1.4, len(middle))
    middle += rng.normal(scale=0.45, size=middle.shape) * size[:, None]
    # The leader's own.
    middle = np.vstack([middle, [0.0, 0.0, 0.985]])
    size = np.append(size, 0.9 * species.clump * min(species.flat * 2, 1.0))

    pick = rng.choice(len(size), species.leaves, p=size**2 / (size**2).sum())
    own = _unit(rng.standard_normal((species.leaves, 3)))
    # Most leaves near a clump's surface, few under it.
    depth = rng.uniform(size=species.leaves) ** 0.33
    own[:, 2] = np.where(own[:, 2] < -0.3, -own[:, 2], own[:, 2])
    offset = own * (depth * size[pick])[:, None] * [1.0, 1.0, species.flat]
    where = middle[pick] + offset
    corner = _unit(rng.standard_normal((species.leaves, 3, 3))) * species.leaf / 2
    leaves = (where[:, None] + corner).reshape(-1, 3)

    axis = where * [1.0, 1.0, 0.0]
    axis[:, 2] = 0.5 * species.crown * (where[:, 2] - low)
    faced = _unit(own / [1.0, 1.0, species.flat])
    lit = (1.0 - CROWN_SHARE) * faced + CROWN_SHARE * _unit(axis)
    lit = _unit(lit + rng.normal(scale=SCATTER, size=lit.shape))

    first = len(limbs[0])
    points = np.vstack([limbs[0], leaves])
    # The top clump's leaves stand past the leader.
    points /= points[:, 2].max()
    faces = np.vstack([limbs[1], first + np.arange(len(leaves)).reshape(-1, 3)])
    normals = np.vstack([limbs[2], np.repeat(lit, 3, axis=0)])
    return Tree(points, faces, normals, np.arange(len(faces)) >= len(limbs[1]))
