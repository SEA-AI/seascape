"""The shape of a tree: a trunk, its branches, and the clumps of foliage they carry.

A crown reads as a tree by its clumps, each lit on its own sunny side and dark below,
after Weber & Penn, Creation and Rendering of Realistic Trees, SIGGRAPH 1995: branches
leave a trunk by a species' own angle and length, and carry the leaves.
"""

from collections.abc import Mapping
from typing import Literal, NamedTuple

import numpy as np

type SpeciesName = Literal["pine", "spruce", "birch", "bare", "oak", "ash", "hawthorn"]
type WoodsName = Literal["nordic", "broadleaf"]
type Rgba = tuple[float, float, float, float]

# Judgement: the closest stems, over their mean height.
SPACING = 0.27
# Judgement: a mixed-age stand's shortest and tallest over its mean.
SPREAD = (0.55, 1.45)
# Judgement: undergrowth's heights and closest stems, over the trees' mean height.
BUSH_SPREAD = (0.08, 0.45)
BUSH_SPACING = 0.16
# Judgement: undergrowth's places over a scenario's land. More of them than this take
# more memory than the trees do.
BUSHES_MAX = 1e6
# Judgement: places for trees around a real coast's chart. Fewer leave gaps in its
# woods, more take more memory.
FAR_MAX = 2e6
# Judgement: places Blender tries there, sea and thin fields included; 1 GB of memory.
FAR_TRIED = 2e7
# Judgement: hedgerow and garden trees' share of the places a wood would fill.
FIELD_TREES = 0.06

GOLDEN_RAD = np.pi * (3.0 - np.sqrt(5.0))
SIDES = 5
# Judgement: how far a leaf strays from facing out of its clump.
SCATTER = 0.25
# Judgement: how much of a clump's lighting is its crown's side, not its own.
CROWN_SHARE = 0.4


class Species(NamedTuple):
    """A tree 1 m tall. Judgement throughout, by eye on Nordic and English shores.

    Attributes:
        outline: Up the crown, its height over the tree's and radius over the crown's.
        crown: The crown's radius.
        branches: On the whole tree.
        rise: A branch's climb over its length, at the crown's foot.
        rise_top: And at its top.
        clump: A clump of foliage's radius.
        flat: Its height over its width.
        along: Where on its branch clumps sit.
        clumps: On each branch.
        leaves: On the whole tree.
        leaf: A leaf's or a spray's length.
        leaf_rgb: Visible reflectance, linear RGB, of the darkest and the lightest tree.
        bark_rgb: The same.
        passed: A leaf's transmittance over all it does not absorb.
    """

    outline: tuple[tuple[float, float], ...]
    crown: float
    branches: int
    rise: float
    rise_top: float
    clump: float
    flat: float
    along: tuple[float, float]
    clumps: int
    leaves: int
    leaf: float
    leaf_rgb: tuple[Rgba, Rgba]
    bark_rgb: tuple[Rgba, Rgba]
    passed: float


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
    # Judgement: not yet in leaf, so its leaves are twigs.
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
    "oak": Species(
        outline=(
            (0.1, 0.45),
            (0.2, 0.85),
            (0.42, 1.0),
            (0.68, 0.88),
            (0.88, 0.55),
            (1.0, 0.1),
        ),
        crown=0.4,
        branches=90,
        rise=0.35,
        rise_top=1.3,
        clump=0.095,
        flat=0.75,
        along=(0.35, 1.0),
        clumps=4,
        leaves=60_000,
        leaf=0.021,
        leaf_rgb=((0.03, 0.052, 0.014, 1.0), (0.085, 0.12, 0.03, 1.0)),
        bark_rgb=((0.06, 0.05, 0.04, 1.0), (0.15, 0.13, 0.1, 1.0)),
        passed=0.3,
    ),
    "ash": Species(
        outline=(
            (0.14, 0.35),
            (0.28, 0.8),
            (0.52, 1.0),
            (0.75, 0.8),
            (0.92, 0.4),
            (1.0, 0.05),
        ),
        crown=0.3,
        branches=75,
        rise=0.8,
        rise_top=1.8,
        clump=0.075,
        flat=0.9,
        along=(0.35, 1.0),
        clumps=4,
        leaves=44_000,
        leaf=0.0195,
        leaf_rgb=((0.045, 0.075, 0.02, 1.0), (0.11, 0.15, 0.04, 1.0)),
        bark_rgb=((0.1, 0.09, 0.08, 1.0), (0.22, 0.2, 0.17, 1.0)),
        passed=0.35,
    ),
    "hawthorn": Species(
        outline=((0.02, 0.75), (0.2, 1.0), (0.5, 0.95), (0.8, 0.6), (1.0, 0.1)),
        crown=0.6,
        branches=70,
        rise=0.5,
        rise_top=1.4,
        clump=0.13,
        flat=0.8,
        along=(0.3, 1.0),
        clumps=4,
        leaves=30_000,
        leaf=0.032,
        leaf_rgb=((0.035, 0.055, 0.016, 1.0), (0.09, 0.115, 0.035, 1.0)),
        bark_rgb=((0.06, 0.05, 0.04, 1.0), (0.13, 0.11, 0.09, 1.0)),
        passed=0.25,
    ),
}


class Woods(NamedTuple):
    """What a wood is made of.

    Attributes:
        stand: How many different trees of each species it repeats.
        bushes: The same, of its undergrowth.
        stray: The share of its density undergrowth keeps on a made-up island's open
            ground; the island's `tree_cover` scales it.
    """

    stand: Mapping[SpeciesName, int]
    bushes: Mapping[SpeciesName, int]
    stray: float

    @property
    def canopy_rgb(self) -> tuple[Rgba, Rgba]:
        """The leaves of its commonest species."""
        return SPECIES[max(self.stand, key=self.stand.__getitem__)].leaf_rgb


# Judgement: the mixes, by eye. The nordic one is in spring, so some of it is bare.
WOODS: Mapping[WoodsName, Woods] = {
    "nordic": Woods(
        stand={"pine": 6, "spruce": 3, "birch": 2, "bare": 1},
        bushes={"spruce": 1, "birch": 2, "bare": 1, "pine": 1},
        stray=0.4,
    ),
    "broadleaf": Woods(
        stand={"oak": 4, "ash": 3},
        bushes={"hawthorn": 3, "ash": 1},
        stray=0.08,
    ),
}


class Tree(NamedTuple):
    """Triangles, 1 m tall from `grow` here and in metres from `palms.grow`, foot at the
    origin, +Z up the trunk: `points` (N, 3), `faces`
    (M, 3), the unit normal each point is lit by (N, 3), and which faces are foliage and
    not bark (M,).
    """

    points: np.ndarray
    faces: np.ndarray
    normals: np.ndarray
    leafy: np.ndarray


def spacing_m(area_m2: float, most: float) -> float:
    """How far apart to keep things for `area_m2` to hold no more than `most`."""
    return float(np.sqrt(area_m2 / most))


def unit(v: np.ndarray) -> np.ndarray:
    """`v` (..., 3) at length 1."""
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def _limbs(
    start: np.ndarray, end: np.ndarray, radius: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Spikes from `start` (N, 3), `radius` (N,) wide there, to a point at `end`."""
    along = unit(end - start)
    side = unit(np.cross(along, [0.31, 0.95, 0.05]))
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

    Branches crowd where the crown is wide, and reach further on the side the tree grows
    to the light. Leaves crowd near a clump's surface, few under it, and the leader
    carries a clump too, whose top is the tree's.

    Judgement: every number here, by eye, as `Species`.
    """
    n = species.branches
    outline = np.transpose(species.outline)
    low = outline[0, 0]
    z = np.linspace(low, 0.97, 200)
    share = np.cumsum(np.interp(z, *outline) + 0.15)
    up = np.interp((np.arange(n) + rng.uniform(size=n)) / n * share[-1], share, z)
    turn = GOLDEN_RAD * np.arange(n) + rng.normal(scale=0.4, size=n)
    reach = species.crown * np.interp(up, *outline) * rng.uniform(0.4, 1.25, n)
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
    middle = np.vstack([middle, [0.0, 0.0, 0.985]])
    size = np.append(size, 0.9 * species.clump * min(species.flat * 2, 1.0))

    pick = rng.choice(len(size), species.leaves, p=size**2 / (size**2).sum())
    own = unit(rng.standard_normal((species.leaves, 3)))
    depth = rng.uniform(size=species.leaves) ** 0.33
    own[:, 2] = np.where(own[:, 2] < -0.3, -own[:, 2], own[:, 2])
    offset = own * (depth * size[pick])[:, None] * [1.0, 1.0, species.flat]
    where = middle[pick] + offset
    corner = unit(rng.standard_normal((species.leaves, 3, 3))) * species.leaf / 2
    leaves = (where[:, None] + corner).reshape(-1, 3)

    axis = where * [1.0, 1.0, 0.0]
    axis[:, 2] = 0.5 * species.crown * (where[:, 2] - low)
    faced = unit(own / [1.0, 1.0, species.flat])
    lit = (1.0 - CROWN_SHARE) * faced + CROWN_SHARE * unit(axis)
    lit = unit(lit + rng.normal(scale=SCATTER, size=lit.shape))

    first = len(limbs[0])
    points = np.vstack([limbs[0], leaves])
    points /= points[:, 2].max()
    faces = np.vstack([limbs[1], first + np.arange(len(leaves)).reshape(-1, 3)])
    normals = np.vstack([limbs[2], np.repeat(lit, 3, axis=0)])
    return Tree(points, faces, normals, np.arange(len(faces)) >= len(limbs[1]))
