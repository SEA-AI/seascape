"""The shape of a tree: a trunk, its branches, and the clumps of foliage they carry.

A crown reads as a tree by its clumps, each lit on its own sunny side and dark below,
after Weber & Penn, Creation and Rendering of Realistic Trees, SIGGRAPH 1995: branches
leave a trunk by a species' own angle and length, and carry the leaves.
"""

from typing import NamedTuple

import numpy as np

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


SPECIES = {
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
    ),
    "spruce": Species(
        outline=(
            (0.04, 0.7),
            (0.12, 1.0),
            (0.4, 0.75),
            (0.7, 0.42),
            (0.9, 0.15),
            (1.0, 0.0),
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
    ),
    "birch": Species(
        outline=(
            (0.1, 0.2),
            (0.22, 0.7),
            (0.5, 1.0),
            (0.75, 0.75),
            (0.92, 0.35),
            (1.0, 0.0),
        ),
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
    ),
    # Not yet in leaf: all twigs.
    "bare": Species(
        outline=(
            (0.1, 0.2),
            (0.22, 0.7),
            (0.5, 1.0),
            (0.75, 0.75),
            (0.92, 0.35),
            (1.0, 0.0),
        ),
        crown=0.2,
        branches=40,
        rise=0.7,
        rise_top=1.6,
        clump=0.06,
        flat=1.0,
        along=(0.35, 1.0),
        clumps=4,
        leaves=16_000,
        leaf=0.012,
    ),
}


class Tree(NamedTuple):
    """Triangles 1 m tall, their foot at the origin, and the way each corner is lit."""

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
    """One tree of `species`, no two alike."""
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
    # Mostly the clump's skin; its underside is bare.
    depth = rng.uniform(size=species.leaves) ** 0.33
    own[:, 2] = np.where(own[:, 2] < -0.3, -own[:, 2], own[:, 2])
    offset = own * (depth * size[pick])[:, None] * [1.0, 1.0, species.flat]
    where = middle[pick] + offset
    corner = _unit(rng.standard_normal((species.leaves, 3, 3))) * species.leaf / 2
    leaves = (where[:, None] + corner).reshape(-1, 3)

    axis = where * [1.0, 1.0, 0.0]
    axis[:, 2] = 0.5 * species.crown * (where[:, 2] - low)
    lit = (1.0 - CROWN_SHARE) * own + CROWN_SHARE * _unit(axis)
    lit = _unit(lit + rng.normal(scale=SCATTER, size=lit.shape))

    first = len(limbs[0])
    points = np.vstack([limbs[0], leaves])
    # The top clump's leaves stand past the leader.
    points /= points[:, 2].max()
    faces = np.vstack([limbs[1], first + np.arange(len(leaves)).reshape(-1, 3)])
    normals = np.vstack([limbs[2], np.repeat(lit, 3, axis=0)])
    return Tree(points, faces, normals, np.arange(len(faces)) >= len(limbs[1]))
