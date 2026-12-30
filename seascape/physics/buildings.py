"""The shape of a town's buildings, grown from their outlines on a map.

A map gives an outline and sometimes a height. The rest, its roof, its windows and what
clutters them, is drawn from the building's own stream.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from enum import IntEnum
from itertools import pairwise
from typing import Literal, NamedTuple

import cv2
import numpy as np

type Kind = Literal["house", "block", "shed", "church", "tower", "pier", "boat", "fort"]
type Style = Literal["nordic", "norwegian", "british", "breton", "portuguese"]
type Roof = Literal["flat", "gabled", "hipped", "mansard"]
type Rgb = tuple[float, float, float]

# Judgement: a storey's height.
STOREY_M = 3.1
# Judgement: taller than this, a town's roofs are flat.
PITCHED_LEVELS = 6
# Judgement: a corner that turns less, or an edge that is shorter, is mapping noise.
TURN_SIN, EDGE_M = 0.04, 0.4
# Judgement: a wall has windows from this length up.
WINDOWED_M = 1.7
# Judgement: the range a pitched roof's rise is capped in, and its eaves' overhang and
# depth.
RISE_M, EAVES_M, EAVES_DEEP_M = (3.8, 5.5), 0.45, 0.22
# Judgement: how far a mansard climbs inward, the widest that fits.
MANSARD_M = (6.0, 4.5, 3.2, 2.2, 1.4)
# Judgement: a balcony's slab, and its rail's top over the floor.
SLAB_M, RAIL_M = 0.2, 1.0
# Judgement: an iron rail's bars, their scrolls as a little more width, and its foot and
# handrail.
BAR_M, BAR_EVERY_M, HANDRAIL_M = 0.03, 0.12, 0.04
# Judgement: a church tower's widest.
TOWER_M = 8.0
# Judgement: a church narrower than this is a chapel.
CHAPEL_M = 9.0
# Judgement: a mapped tower narrower than this is a point on the map, not a plan.
POINT_M = 4.0
# Judgement: a tower's bare cornerstones' width, in its sides.
CORNERSTONE = 0.18
# Judgement: a dome and the knob on it, as (share of its width, of its height).
DOME = ((1.0, 0.0), (0.88, 0.35), (0.6, 0.65), (0.25, 0.82), (0.08, 0.86), (0.08, 1.0))
# Judgement: the most storeys under an old town's iron balconies.
IRON_LEVELS = 6
# Judgement: the most storeys of a front with bay windows, how far those stand out, and
# how far apart they are in bays.
BAY_LEVELS, BAY_OUT_M, BAY_EVERY = 4, 0.8, 2
# Judgement: the most storeys of a wooden house.
WOODEN_LEVELS = 4
# Judgement: a corner board's width, and how far what is on a wall stands off it, which
# keeps the two from sharing a plane.
BOARD_M, PROUD_M = 0.18, 0.04
# Judgement: the biggest boathouse; what is bigger is a hall in sheets.
BOATHOUSE_M2 = 200.0
# Judgement: enough sides that a bar shades round.
SPAR_SIDES = 12

# Judgement: how thick a town wall is, its parapet's size, how long that runs between
# its gun openings, and how wide those are.
RAMPART_M, PARAPET_M = 3.5, (0.7, 1.3)
MERLON_M, EMBRASURE_M = 3.2, 0.9
# Judgement: the course that stands out under a parapet: how far, how tall, how deep.
CORDON_OUT_M, CORDON_M, CORDON_UNDER_M = 0.18, 0.35, 0.5
# Judgement: a sentry turret's radius and height, and the least a sharp corner turns.
TURRET_M, SHARP_SIN = (0.75, 2.6), 0.5
# Judgement: a fort's block of stone, and how much darker than the rest one can be.
ASHLAR_M, ASHLAR_SHADE = (0.7, 0.35), 0.22


class BellTower(NamedTuple):
    """A church's tower on a map: its outline (N, 2), and its height, spire included,
    None where nobody mapped it.
    """

    outline_m: np.ndarray
    height_m: float | None


class Look(NamedTuple):
    """What a map says of a building's walls and roof, None where it says nothing."""

    wall: Rgb | None = None
    tile: Rgb | None = None
    roof: Roof | None = None


UNSAID = Look()


class Footprint(NamedTuple):
    """Where a structure stands, and how tall.

    `outline_m` is its corners (N, 2) in world, anticlockwise from above. Its walls rise
    `height_m` from `ground_m`, its floor's height in world, and run down to `foot_m`.
    `towers` are a church's own, and `look` how a building does, where a map has them.
    """

    outline_m: np.ndarray
    ground_m: float
    foot_m: float
    height_m: float
    kind: Kind
    towers: tuple[BellTower, ...] = ()
    look: Look = UNSAID


class Part(IntEnum):
    """What a face is of. Only a `WALL` has windows, only a `QUAY` a tide line, a
    `RAIL` is open between its bars, and only a `ROOF` has tiles: a `DECK` is roofing
    in sheets, or paving. `IRON` is painted plate, and `MASONRY` a fort's blocks.
    """

    WALL = 0
    TRIM = 1
    ROOF = 2
    DECK = 3
    QUAY = 4
    RAIL = 5
    IRON = 6
    MASONRY = 7


class Facade(NamedTuple):
    """How a wall's windows look: the share of a bay and of a storey each spans, whether
    shops line the street, and `seed`, 0 to 1, for the rest.
    """

    width: float = 0.0
    height: float = 0.0
    shops: bool = False
    seed: float = 0.0


BLANK = Facade()


@dataclass
class Faces:
    """Faces side by side, each with corners of its own, anticlockwise from outside.

    `bays` holds each corner's place on its wall, in windows along and storeys up from
    the floor, or on a `QUAY` metres over high water, and how many metres under the
    face's top it is. `wear` holds how shabby each face is, from 0 to 1: `worn` as it
    was added.
    """

    corners: list[Sequence[float]] = field(default_factory=list)
    bays: list[tuple[float, float, float]] = field(default_factory=list)
    sizes: list[int] = field(default_factory=list)
    parts: list[Part] = field(default_factory=list)
    colours: list[Rgb] = field(default_factory=list)
    facades: list[Facade] = field(default_factory=list)
    wear: list[float] = field(default_factory=list)
    worn: float = 0.0

    def add(
        self,
        corners: Sequence[Sequence[float]],
        part: Part,
        rgb: Rgb,
        bays: Sequence[tuple[float, float]] | None = None,
        facade: Facade = BLANK,
    ) -> None:
        """One face, `rgb` its linear visible reflectance."""
        self.corners.extend(corners)
        top_m = max(corner[2] for corner in corners)
        for (u, v), corner in zip(
            bays or [(0.0, 0.0)] * len(corners), corners, strict=True
        ):
            self.bays.append((u, v, top_m - corner[2]))
        self.wear.append(self.worn)
        self.sizes.append(len(corners))
        self.parts.append(part)
        self.colours.append(rgb)
        self.facades.append(facade)

    def band(
        self,
        low: tuple[np.ndarray, float],
        high: tuple[np.ndarray, float],
        part: Part,
        rgb: Rgb,
    ) -> None:
        """A strip from one ring, (N, 2) at its height, up to another."""
        (a, za), (b, zb) = low, high
        after = np.roll(a, -1, 0), np.roll(b, -1, 0)
        for p, q, s, t in zip(a, after[0], after[1], b, strict=True):
            self.add([(*p, za), (*q, za), (*s, zb), (*t, zb)], part, rgb)

    def box(
        self,
        plan: np.ndarray,
        z0: float,
        z1: float,
        rgb: Rgb,
        top: Rgb | None = None,
        cap: Part = Part.TRIM,
    ) -> None:
        """A closed box on `plan`, (N, 2)."""
        self.band((plan, z0), (plan, z1), Part.TRIM, rgb)
        self.add([(*p, z1) for p in plan], cap, top or rgb)


class Steeple(NamedTuple):
    """A church's tower, its heights in widths of its side. Its walls end `belfry` over
    the nave's, under a `cap` that rises by `rise`, of masonry or in `sheet` metal or
    slate: a spire on `sides` sides, or a dome. `pinnacles` are its corners' spikes, and
    `stones` its bare cornerstones. A `pair` flanks the church's front.
    """

    cap: Rgb
    rise: float
    belfry: float = 2.0
    sides: Literal[4, 8] = 4
    sheet: bool = True
    domed: bool = False
    pinnacles: float = 0.0
    stones: Rgb | None = None
    pair: bool = False


class Manner(NamedTuple):
    """How a region builds.

    `pitched` to `dormers` are chances, and so is `iron`: of a shallow balcony with an
    iron rail at every tall window, in place of deep ones. Its churches have walls in
    `churches` and a tower of its `steeples`. `surround` is the frame round the windows
    of most houses, and `boards` cover a wooden one's corners. With `gable_chimneys` a
    house has one on each gable, of its walls' colour. `bays` is the chance of canted
    bay windows up a front, in `STUCCO`. `sheds` are the walls of its small ones, wooden
    boathouses as steep as its houses, where the rest are halls in `CLADDING`.
    Forts are of `stone`, some with sentry `turrets` on their corners.
    """

    walls: tuple[Rgb, ...]
    roofs: tuple[Rgb, ...]
    pitched: float
    hipped: float
    balconies: float
    dormers: float
    pitch_rad: tuple[float, float]
    chimney_every_m: float
    churches: tuple[Rgb, ...]
    steeples: tuple[Steeple, ...]
    iron: float = 0.0
    surround: Rgb | None = None
    gable_chimneys: bool = False
    boards: Rgb | None = None
    bays: float = 0.0
    sheds: tuple[Rgb, ...] = ()
    stone: Rgb = (0.27, 0.25, 0.2)
    turrets: bool = False


# Judgement: grey stone, and copper gone green.
STONE: Rgb = (0.3, 0.29, 0.27)
COPPER: Rgb = (0.06, 0.12, 0.1)
# Judgement: knapped flint between stone, copper before it turns green, pale stones and
# renders, and iron painted dark green.
FLINT: Rgb = (0.24, 0.23, 0.21)
BROWNED: Rgb = (0.11, 0.065, 0.05)
SANDSTONE: Rgb = (0.4, 0.36, 0.28)
LIMESTONE: Rgb = (0.5, 0.47, 0.41)
STUCCO: Rgb = (0.6, 0.58, 0.52)
WHITE: Rgb = (0.66, 0.65, 0.62)
IRON: Rgb = (0.02, 0.03, 0.025)
# Judgement: slats in the shade, drawn as a dark window: as a wall they would soak up
# the sun and glow in LWIR. The seed frames them dark, without stone.
LOUVRE: Rgb = (0.03, 0.03, 0.03)
OPENING = Facade(width=0.96, height=0.96, seed=0.9)
# Judgement: a pane that fills its frame, dark by the same seed.
GLAZED = OPENING._replace(width=0.9, height=0.9)
LEAD: Rgb = (0.14, 0.145, 0.15)
# Judgement: Falun red, the paint of Swedish wooden houses.
FALUN: Rgb = (0.24, 0.05, 0.035)
# Judgement: other paints of timber houses, and a slate roof.
CREAM: Rgb = (0.52, 0.47, 0.38)
OCHRE: Rgb = (0.5, 0.42, 0.27)
GREY: Rgb = (0.3, 0.31, 0.32)
SLATE: Rgb = (0.07, 0.075, 0.085)
# Judgement: brick, stucco and slate; painted timber; the same in Bergen's white, ochre
# and red under clay tile; white render under slate; and white, ochre and tiled fronts
# under clay tile.
MANNERS: dict[Style, Manner] = {
    "british": Manner(
        walls=(
            (0.23, 0.095, 0.065),
            (0.2, 0.08, 0.055),
            (0.26, 0.13, 0.09),
            (0.28, 0.2, 0.14),
            (0.42, 0.39, 0.34),
            (0.5, 0.48, 0.44),
            STUCCO,
            (0.3, 0.28, 0.25),
        ),
        roofs=((0.09, 0.085, 0.09), (0.12, 0.07, 0.05), (0.2, 0.085, 0.055)),
        pitched=0.85,
        hipped=0.2,
        balconies=0.3,
        dormers=0.4,
        pitch_rad=(0.6, 0.8),
        chimney_every_m=6.0,
        churches=(FLINT, FLINT, STONE, (0.23, 0.095, 0.065)),
        steeples=(
            *(Steeple(LEAD, 0.15, pinnacles=0.5),) * 2,
            Steeple(STONE, 2.0, sides=8, sheet=False),
        ),
        bays=0.5,
    ),
    "nordic": Manner(
        walls=(
            (0.58, 0.56, 0.52),
            (0.56, 0.55, 0.52),
            (0.6, 0.59, 0.56),
            CREAM,
            OCHRE,
            (0.3, 0.1, 0.07),
            *(FALUN,) * 3,
            GREY,
            (0.36, 0.4, 0.4),
            (0.16, 0.15, 0.14),
        ),
        roofs=((0.26, 0.1, 0.06), (0.22, 0.085, 0.055), (0.06, 0.06, 0.065)),
        pitched=0.95,
        hipped=0.2,
        balconies=0.4,
        dormers=0.5,
        pitch_rad=(0.55, 0.85),
        chimney_every_m=12.0,
        churches=(WHITE, WHITE, (0.4, 0.26, 0.13), STONE),
        steeples=(Steeple(BROWNED, 1.8), Steeple(COPPER, 1.8)),
        surround=WHITE,
        boards=WHITE,
        sheds=(*(FALUN,) * 5, OCHRE, WHITE),
    ),
    "norwegian": Manner(
        walls=(
            *(WHITE,) * 5,
            CREAM,
            (0.5, 0.36, 0.14),
            (0.44, 0.27, 0.1),
            (0.3, 0.09, 0.06),
            (0.36, 0.4, 0.4),
        ),
        roofs=((0.26, 0.1, 0.06), (0.22, 0.085, 0.055), (0.06, 0.06, 0.065)),
        pitched=0.95,
        hipped=0.1,
        balconies=0.4,
        dormers=0.6,
        pitch_rad=(0.7, 0.9),
        chimney_every_m=9.0,
        churches=(WHITE, WHITE, (0.3, 0.09, 0.06), STONE),
        steeples=(Steeple(COPPER, 2.4), Steeple(COPPER, 2.0, sides=8)),
        surround=WHITE,
        boards=WHITE,
        sheds=(*(FALUN,) * 2, (0.5, 0.36, 0.14), *(WHITE,) * 2),
    ),
    "breton": Manner(
        walls=(
            (0.68, 0.67, 0.64),
            (0.66, 0.65, 0.61),
            (0.7, 0.69, 0.66),
            (0.6, 0.56, 0.48),
            (0.3, 0.28, 0.25),
        ),
        roofs=(SLATE, (0.09, 0.09, 0.1)),
        pitched=0.95,
        hipped=0.1,
        balconies=0.15,
        dormers=0.6,
        pitch_rad=(0.75, 0.9),
        chimney_every_m=9.0,
        churches=(STONE,),
        steeples=(Steeple(STONE, 2.5, sides=8, sheet=False, pinnacles=0.7),),
        surround=STONE,
        gable_chimneys=True,
    ),
    "portuguese": Manner(
        walls=(
            (0.62, 0.54, 0.42),
            (0.66, 0.62, 0.53),
            (0.58, 0.44, 0.31),
            *((0.68, 0.66, 0.6),) * 4,
            (0.64, 0.57, 0.47),
            (0.56, 0.38, 0.26),
            (0.7, 0.68, 0.64),
            (0.6, 0.42, 0.14),
            (0.3, 0.37, 0.46),
            (0.3, 0.4, 0.33),
        ),
        roofs=((0.34, 0.16, 0.1), (0.3, 0.14, 0.085), (0.36, 0.2, 0.13)),
        pitched=0.55,
        hipped=0.75,
        balconies=0.85,
        dormers=0.2,
        pitch_rad=(0.3, 0.42),
        chimney_every_m=12.0,
        churches=(WHITE,),
        steeples=(
            Steeple(
                LIMESTONE,
                0.35,
                belfry=1.4,
                sheet=False,
                domed=True,
                pinnacles=0.3,
                stones=SANDSTONE,
                pair=True,
            ),
        ),
        iron=0.7,
        surround=LIMESTONE,
        stone=(0.42, 0.36, 0.26),
        turrets=True,
    ),
}
# The most a spire of any region stands over its church's walls: the tallest thing on
# any of them, which test_nothing_stands_higher_over_its_walls_than_spires_may pins.
SPIRE_M = TOWER_M * (
    max(
        steeple.belfry + max(steeple.rise, steeple.pinnacles)
        for manner in MANNERS.values()
        for steeple in manner.steeples
    )
)
# Judgement: sheet cladding, bitumen and gravel, brick, render, planks.
CLADDING: tuple[Rgb, ...] = (
    (0.35, 0.36, 0.36),
    (0.24, 0.28, 0.32),
    (0.42, 0.4, 0.34),
    (0.28, 0.1, 0.07),
    (0.48, 0.48, 0.46),
)
FELT: Rgb = (0.17, 0.165, 0.16)
BRICK: Rgb = (0.2, 0.09, 0.065)
PLASTER: Rgb = (0.55, 0.54, 0.51)
PLANK: Rgb = (0.17, 0.16, 0.14)
RAILS: tuple[Rgb, ...] = ((0.55, 0.54, 0.52), (0.2, 0.24, 0.26), (0.3, 0.32, 0.33))

# Judgement: by the look of most marinas: white hulls and some blue, red and grey; blue,
# green, red and pale sail covers; and three sailing boats to a motor boat.
HULLS: tuple[Rgb, ...] = (
    *((0.72, 0.72, 0.7),) * 6,
    (0.02, 0.04, 0.12),
    (0.3, 0.04, 0.03),
    (0.3, 0.32, 0.34),
)
COVERS: tuple[Rgb, ...] = (
    (0.02, 0.05, 0.18),
    (0.03, 0.12, 0.08),
    (0.25, 0.04, 0.04),
    (0.5, 0.48, 0.42),
)
ALLOY: Rgb = (0.55, 0.56, 0.57)
SAILING = 0.75


class Box(NamedTuple):
    """The smallest rectangle about an outline: its middle, the unit vectors along and
    across it, and its size that way, the longer first.
    """

    middle: np.ndarray
    along: np.ndarray
    across: np.ndarray
    long_m: float
    short_m: float

    def plan(self) -> np.ndarray:
        """Its corners, (4, 2), anticlockwise from the back left."""
        u, v = self.along * self.long_m / 2, self.across * self.short_m / 2
        return self.middle + np.array([-u - v, u - v, u + v, -u + v])


@dataclass(frozen=True)
class _Design:
    """What a building's parts agree on."""

    outline: np.ndarray
    box: Box
    floor_m: float
    foot_m: float
    top_m: float
    levels: int
    bay_m: float
    kind: Kind
    manner: Manner
    wall: Rgb
    trim: Rgb
    tile: Rgb
    facade: Facade
    iron: bool
    boathouse: bool
    roof: Roof | None
    tile_said: bool

    @property
    def hall(self) -> bool:
        return self.kind == "shed" and not self.boathouse

    @property
    def storey_m(self) -> float:
        return (self.top_m - self.floor_m) / self.levels

    @property
    def oblong(self) -> bool:
        """Whether one ridge can span it: its box, near full, hardly leaves it."""
        # Judgement: from four fifths full.
        if area_m2(self.outline) < 0.8 * self.box.long_m * self.box.short_m:
            return False
        return keeps_to(self.outline, self.box.plan())


def area_m2(outline: np.ndarray) -> float:
    """Of a ring, (N, 2); negative where it runs clockwise."""
    x, y = (outline - outline[0]).T
    return float(x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2


def tidied(outline: np.ndarray) -> np.ndarray:
    """`outline` without the corners that hardly turn or crowd each other."""
    outline = outline[np.hypot(*(np.roll(outline, -1, 0) - outline).T) > 0.0]
    while len(outline) > 4:
        before = outline - np.roll(outline, 1, 0)
        after = np.roll(outline, -1, 0) - outline
        long = np.hypot(*before.T), np.hypot(*after.T)
        cross = np.abs(before[:, 0] * after[:, 1] - before[:, 1] * after[:, 0])
        turn = cross / np.maximum(long[0] * long[1], 1e-9)
        turn[np.minimum(*long) < EDGE_M] = 0.0
        least = int(np.argmin(turn))
        if turn[least] > TURN_SIN:
            break
        outline = np.delete(outline, least, 0)
    return outline


def boxed(outline: np.ndarray) -> Box:
    """The smallest rectangle about `outline`, found near the origin as OpenCV takes
    single precision.
    """
    near = (outline - outline[0]).astype(np.float32)
    middle, (long_m, short_m), turn_deg = cv2.minAreaRect(near)
    turn = math.radians(turn_deg)
    along = np.array([math.cos(turn), math.sin(turn)])
    across = np.array([-along[1], along[0]])
    if long_m < short_m:
        along, across, long_m, short_m = across, -along, short_m, long_m
    return Box(outline[0] + middle, along, across, long_m, short_m)


def inset(outline: np.ndarray, by_m: float) -> np.ndarray | None:
    """`outline` with each edge moved in by `by_m`, out where negative, corner for
    corner; None where it would fold over itself.
    """
    edges = np.roll(outline, -1, 0) - outline
    long = np.hypot(*edges.T)
    inward = np.c_[-edges[:, 1], edges[:, 0]] / long[:, None]
    before = np.roll(inward, 1, 0)
    miter = 1.0 + (before * inward).sum(1)
    if (miter < 0.15).any():  # Judgement: a spike's corner would fly off.
        return None
    moved = outline + by_m * (before + inward) / miter[:, None]
    if by_m <= 0.0:
        return moved
    kept = ((np.roll(moved, -1, 0) - moved) * edges).sum(1)
    offset = moved[:, None] - outline[None]
    at = np.clip((offset * edges[None]).sum(2) / long**2, 0.0, 1.0)
    clear = np.hypot(*np.moveaxis(offset - at[..., None] * edges[None], 2, 0)).min(1)
    # Judgement: an edge that keeps a third of itself still reads as the same edge.
    folded = (kept < 0.3 * long**2).any() or (clear < 0.97 * by_m).any()
    return None if folded else moved


def within(outline: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Which of `points`, (M, 2), lie inside `outline`, (M,)."""
    ring = (outline - outline[0]).astype(np.float32)
    near = (points - outline[0]).tolist()
    return np.array([cv2.pointPolygonTest(ring, at, False) > 0 for at in near])


def keeps_to(outline: np.ndarray, plan: np.ndarray) -> bool:
    """Whether the sides of `plan`, (N, 2), hardly leave `outline`."""
    ring = (outline - outline[0]).astype(np.float32)
    corners = plan - outline[0]
    along = np.linspace(corners, np.roll(corners, -1, 0), 9).reshape(-1, 2)
    # Judgement: a boat that keeps clear of the outline still clears this.
    return all(cv2.pointPolygonTest(ring, at, True) > -2.0 for at in along.tolist())


def beside(footprints: Sequence[Footprint], asked: np.ndarray) -> list[np.ndarray]:
    """The indices of the other houses each could touch, by the boxes about them, and
    none for one that is not `asked` for, (N,).
    """
    if not footprints:
        return []
    low = np.array([f.outline_m.min(0) for f in footprints]) - BAY_OUT_M
    high = np.array([f.outline_m.max(0) for f in footprints]) + BAY_OUT_M
    houses = np.array([f.kind not in ("pier", "boat") for f in footprints])
    order = np.argsort(low[:, 0])
    west = low[order, 0]
    first = np.searchsorted(west, low[:, 0] - np.ptp([low, high], axis=0)[:, 0].max())
    last = np.searchsorted(west, high[:, 0], side="right")
    near = []
    for i, (start, stop) in enumerate(zip(first, last * asked, strict=True)):
        k = order[start:stop]
        meets = (low[k] <= high[i]).all(1) & (high[k] >= low[i]).all(1)
        near.append(np.sort(k[meets & houses[k] & (k != i)]))
    return near


def shade(rgb: Rgb, by: float) -> Rgb:
    """`rgb`, `by` times as bright."""
    r, g, b = (min(channel * by, 0.8) for channel in rgb)
    return (r, g, b)


def _pick(rng: np.random.Generator, choices: Sequence[Rgb]) -> Rgb:
    return shade(choices[int(rng.integers(len(choices)))], rng.uniform(0.85, 1.12))


def block(faces: Faces, footprint: Footprint) -> None:
    """Adds a building as its walls and a flat top, enough to cast a shadow and a
    reflection.
    """
    faces.worn = 0.0
    top = footprint.ground_m + footprint.height_m
    faces.box(footprint.outline_m, footprint.foot_m, top, STONE)
    for tower in footprint.towers:
        # Judgement: a tower is twice as tall as its church's walls.
        high_m = tower.height_m or 2.0 * footprint.height_m
        faces.box(tower.outline_m, footprint.foot_m, footprint.ground_m + high_m, STONE)


def grow(
    faces: Faces,
    footprint: Footprint,
    style: Style,
    rng: np.random.Generator,
    beside: Sequence[np.ndarray] = (),
) -> None:
    """Adds a building to `faces`, whole, and as shabby as it happens to be. `beside`
    are the outlines (N, 2) it may touch.
    """
    # Judgement: no building by the sea looks new.
    faces.worn = rng.spawn(1)[0].uniform(0.2, 1.0)
    outline = tidied(np.asarray(footprint.outline_m, dtype=float))
    if len(outline) < 3 or abs(area_m2(outline)) < 1.0:
        return
    if area_m2(outline) < 0.0:
        outline = outline[::-1]
    foot = footprint.foot_m
    top = footprint.ground_m + footprint.height_m
    if footprint.kind == "boat":
        _boat(faces, outline, foot, top, rng)
        return
    if footprint.kind in ("tower", "pier", "fort"):
        _works(faces, footprint.kind, outline, (foot, top), MANNERS[style], rng)
        return
    design = _design(footprint, outline, foot, top, MANNERS[style], rng)
    if footprint.kind == "church":
        _church(faces, design, footprint.towers, rng)
        return
    roof = _roof(design, rng)
    if roof in ("gabled", "hipped"):
        design = _squared(design, rng)
        _walls(faces, design, design.outline, design.floor_m, design.top_m)
        _pitched(faces, design, roof == "hipped", rng)
    else:
        _walls(faces, design, outline, design.floor_m, design.top_m)
        if roof == "flat" or not _mansard(faces, design, rng):
            _flat(faces, design, rng)
    if design.kind in ("house", "block") or design.boathouse:
        _hang(faces, design, rng, beside)


def _works(
    faces: Faces,
    kind: Kind,
    outline: np.ndarray,
    z_m: tuple[float, float],
    manner: Manner,
    rng: np.random.Generator,
) -> None:
    """What nobody lives in, from its foot to its top."""
    foot, top = z_m
    if kind == "fort":
        _fort(faces, outline, foot, top, manner)
        return
    pier = kind == "pier"
    rgb = _pick(rng, (PLANK if pier else STONE,))
    faces.box(outline, foot, top, rgb, cap=Part.DECK if pier else Part.TRIM)
    if pier:
        _piles(faces, outline, foot, rgb)


def _hang(
    faces: Faces,
    design: _Design,
    rng: np.random.Generator,
    beside: Sequence[np.ndarray],
) -> None:
    """What its region puts on a house's walls: boards, bays and balconies."""
    manner = design.manner
    if manner.boards and design.levels <= WOODEN_LEVELS:
        _boards(faces, design, manner.boards)
    if design.boathouse:
        return
    lived_in = 2 <= design.levels <= BAY_LEVELS and not design.facade.shops
    fronted = manner.bays > 0.0 and lived_in
    if fronted and rng.random() < manner.bays:
        _bay_windows(faces, design, beside)
        return
    _balconies(faces, design, rng)


def _piles(faces: Faces, outline: np.ndarray, deck_m: float, rgb: Rgb) -> None:
    """What a pier's deck stands on: posts along its sides, down into the water."""
    # Judgement: a post's spacing, its width, and its length.
    every_m, half, long_m = 4.0, np.array([0.15, 0.15]), 3.0
    for a, b in zip(outline, np.roll(outline, -1, 0), strict=True):
        n = max(1, round(math.dist(a, b) / every_m))
        for at in np.linspace(a, b, n, endpoint=False):
            corners = at + half * [(-1, -1), (1, -1), (1, 1), (-1, 1)]
            post = np.array(corners), deck_m
            faces.band((post[0], deck_m - long_m), post, Part.TRIM, shade(rgb, 0.5))


def _levels(height_m: float) -> int:
    return max(1, round(height_m / STOREY_M))


def _design(
    footprint: Footprint,
    outline: np.ndarray,
    foot_m: float,
    top_m: float,
    manner: Manner,
    rng: np.random.Generator,
) -> _Design:
    look = footprint.look
    shed = footprint.kind == "shed"
    boathouse = shed and bool(manner.sheds) and area_m2(outline) < BOATHOUSE_M2
    levels = _levels(footprint.height_m)
    width = rng.uniform(0.3, 0.5)
    # Judgement: three in ten bigger blocks have glass most of the way along.
    if footprint.kind == "block" and levels >= 4 and rng.random() < 0.3:
        width = rng.uniform(0.6, 0.85)
    facade = Facade(
        width=width,
        height=rng.uniform(0.42, 0.58),
        shops=footprint.kind == "block" and rng.random() < 0.5,
        seed=rng.random(),
    )
    church = footprint.kind == "church"
    walls = manner.walls
    if shed:
        walls = manner.sheds if boathouse else CLADDING
    if church:
        walls = manner.churches
        levels = 1
        # Judgement: tall and narrow.
        facade = Facade(width=0.25, height=0.7, seed=facade.seed)
    railed = footprint.kind in ("house", "block") and 2 <= levels <= IRON_LEVELS
    iron = railed and manner.iron > 0.0 and rng.random() < manner.iron
    if iron:
        # Judgement: a door to each balcony, nearly as tall as its storey.
        facade = facade._replace(width=rng.uniform(0.32, 0.42), height=0.74)
    for_wall, for_trim, for_tile = rng.spawn(3)
    return _Design(
        outline=outline,
        box=boxed(outline),
        floor_m=footprint.ground_m,
        foot_m=foot_m,
        top_m=top_m,
        levels=levels,
        bay_m=rng.uniform(2.4, 3.6),  # Judgement: a room's width.
        kind=footprint.kind,
        manner=manner,
        wall=_pick(for_wall, (look.wall,) if look.wall else walls),
        trim=_pick(for_trim, (PLASTER,)),
        tile=_pick(for_tile, (look.tile,) if look.tile else manner.roofs),
        facade=BLANK if shed else facade,
        iron=iron,
        boathouse=boathouse,
        roof=look.roof,
        tile_said=look.tile is not None,
    )


def _roof(design: _Design, rng: np.random.Generator) -> Roof:
    """What the map says, or its region builds, where the outline can carry it."""
    manner, box = design.manner, design.box
    # Judgement: halls are low and wide, and most have a slight gable.
    chance = 0.75 if design.hall else manner.pitched
    if design.levels > PITCHED_LEVELS:
        chance = 0.0
    hipped = design.kind != "shed" and rng.random() < manner.hipped
    flat = rng.random() >= chance
    if design.roof:
        flat, hipped = design.roof == "flat", design.roof == "hipped"
    if flat:
        return "flat"
    if design.roof == "mansard":
        return "mansard"
    # Judgement: no ridge spans more than a barn's depth.
    deepest_m = 24.0 if design.kind == "shed" else 15.0
    if not (design.oblong and box.short_m < deepest_m):
        return "flat" if design.kind == "shed" and not design.roof else "mansard"
    return "hipped" if hipped else "gabled"


def _squared(design: _Design, rng: np.random.Generator) -> _Design:
    """`design` on its box, a house's eaves lower by some of its roof."""
    top_m = design.top_m
    if design.kind == "house":
        sunk = 0.15 * design.box.short_m * rng.uniform(0.5, 1.0)
        top_m = max(top_m - sunk, min(top_m, design.floor_m + 2.3))
    levels = _levels(top_m - design.floor_m)
    return replace(design, outline=design.box.plan(), top_m=top_m, levels=levels)


def _walls(
    faces: Faces,
    design: _Design,
    outline: np.ndarray,
    low_m: float,
    high_m: float,
    facade: Facade | None = None,
) -> None:
    """Walls in whole bays. From the floor they run on down to the foot, storey by
    storey, as a slope can bare a side of them. Each wall starts at a bay of its own, so
    no two draw the same blinds.
    """
    facade = facade or design.facade
    below = design.foot_m if low_m == design.floor_m else low_m
    levels = max(1, round((high_m - low_m) / design.storey_m))
    storey_m = (high_m - low_m) / levels
    v = (below - low_m) / storey_m
    first_storey = 0 if low_m == design.floor_m else design.levels
    for i, (a, b) in enumerate(zip(outline, np.roll(outline, -1, 0), strict=True)):
        long_m = math.dist(a, b)
        n = max(1, round(long_m / design.bay_m)) if long_m > WINDOWED_M else 0
        first = 64.0 * i
        corners = [(*a, below), (*b, below), (*b, high_m), (*a, high_m)]
        low, high = first_storey + v, first_storey + levels
        bays = [(first, low), (first + n, low), (first + n, high), (first, high)]
        faces.add(corners, Part.WALL, design.wall, bays, facade)


def _pitched(
    faces: Faces, design: _Design, hipped: bool, rng: np.random.Generator
) -> None:
    """A ridge along the box, between gables or hips, on eaves that stand out."""
    box, manner, top_m = design.box, design.manner, design.top_m
    shed = design.kind == "shed"
    half = box.short_m / 2
    pitch = rng.uniform(0.15, 0.35) if design.hall else rng.uniform(*manner.pitch_rad)
    slope = min(math.tan(pitch), rng.uniform(*RISE_M) / half)
    out = min(EAVES_M, 0.06 * box.short_m)
    ridge_m, eaves_m = top_m + half * slope, top_m - out * slope
    under_m = eaves_m - EAVES_DEEP_M
    back = min(half, 0.4 * box.long_m) if hipped else -out
    ends = [box.middle + s * box.along * (box.long_m / 2 - back) for s in (-1, 1)]
    eaves = inset(design.outline, -out)
    assert eaves is not None, "a rectangle grows without folding"
    for a, b, start, stop in ((0, 1, *ends), (2, 3, *ends[::-1])):
        slope_corners = [(*eaves[a], eaves_m), (*eaves[b], eaves_m)]
        slope_corners += [(*stop, ridge_m), (*start, ridge_m)]
        faces.add(slope_corners, Part.ROOF, design.tile)
        if not shed and half * slope > 1.8 and rng.random() < manner.dormers:
            along = (eaves[b] - eaves[a]) / math.dist(eaves[a], eaves[b])
            row = eaves[a] + along * max(back, 0.0), eaves[b] - along * max(back, 0.0)
            _dormers(faces, design, row, eaves_m, slope, half, rng)
    faces.band((eaves, under_m), (eaves, eaves_m), Part.TRIM, design.trim)
    faces.band((design.outline, under_m), (eaves, under_m), Part.TRIM, design.trim)
    for a, b, end in ((1, 2, ends[1]), (3, 0, ends[0])):
        if hipped:
            hip = [(*eaves[a], eaves_m), (*eaves[b], eaves_m), (*end, ridge_m)]
            faces.add(hip, Part.ROOF, design.tile)
        else:
            _gable(faces, design, design.outline[[a, b]], ridge_m)
    if manner.gable_chimneys and not (shed or hipped):
        for end in (-1, 1):
            at = box.middle + end * box.along * (box.long_m / 2 - 0.6)
            _chimney(faces, design, at, ridge_m, rng, design.wall)
    elif not shed:
        for _ in range(max(1, int(box.long_m // manner.chimney_every_m))):
            along = rng.uniform(-0.5, 0.5) * (box.long_m - 2 * max(back, 0.0) - 1.0)
            _chimney(faces, design, box.middle + box.along * along, ridge_m, rng)


def _gable(faces: Faces, design: _Design, wall: np.ndarray, ridge_m: float) -> None:
    """The triangle over an end `wall`, (2, 2), with a window or more in the loft."""
    a, b = wall
    top_m, middle = design.top_m, (a + b) / 2
    corners = [(*a, top_m), (*b, top_m), (*middle, ridge_m)]
    faces.add(corners, Part.TRIM, design.wall)
    rise, wide = ridge_m - top_m, math.dist(a, b)
    # Judgement: a loft window's bay is 2.4 m, and its head 1.9 m up.
    n = int(wide * (1.0 - 1.9 / rise) / 2.4)
    if design.kind in ("shed", "church") or n < 1:
        return
    along = (b - a) / wide
    at = middle + np.array([along[1], -along[0]]) * PROUD_M
    left, right = at - along * 1.15 * n, at + along * 1.15 * n
    low, high = top_m + 0.1, top_m + 1.9
    corners = [(*left, low), (*right, low), (*right, high), (*left, high)]
    loft = Facade(width=0.42, height=0.72, seed=design.facade.seed)
    low, high = design.levels, design.levels + 1
    bays = [(0.0, low), (n, low), (n, high), (0.0, high)]
    faces.add(corners, Part.WALL, design.wall, bays, loft)


def _dormers(
    faces: Faces,
    design: _Design,
    row: tuple[np.ndarray, np.ndarray],
    eaves_m: float,
    slope: float,
    run_m: float,
    rng: np.random.Generator,
) -> None:
    """Windows that stand out of a roof along the eaves `row`, which climbs by `slope`
    over `run_m`.
    """
    a, b = row
    long_m = math.dist(a, b)
    n = int(long_m // rng.uniform(3.4, 5.0))
    if n < 1:
        return
    along = (b - a) / long_m
    inward = np.array([-along[1], along[0]])
    # Judgement: a dormer's place up the roof, height and half width.
    set_m, tall_m, half = 0.7, 1.45, 0.7 * along
    low = eaves_m + set_m * slope
    deep = min(tall_m / slope, run_m - set_m)
    pane = Facade(width=0.7, height=0.75, seed=design.facade.seed)
    for k in range(n):
        front = a + along * (k + 0.5) * long_m / n + inward * set_m
        back = front + inward * deep
        plan = [front - half, front + half, back + half, back - half]
        top = low + tall_m
        corners = [(*plan[0], low), (*plan[1], low), (*plan[1], top), (*plan[0], top)]
        up, over = design.levels, design.levels + 1
        bays = [(0.0, up), (1.0, up), (1.0, over), (0.0, over)]
        faces.add(corners, Part.WALL, design.wall, bays, pane)
        right = [(*plan[1], low), (*plan[2], top), (*plan[1], top)]
        left = [(*plan[0], low), (*plan[0], top), (*plan[3], top)]
        faces.add(right, Part.TRIM, design.tile)
        faces.add(left, Part.TRIM, design.tile)
        faces.add([(*p, top + 0.05) for p in plan], Part.ROOF, design.tile)


def _chimney(
    faces: Faces,
    design: _Design,
    at: np.ndarray,
    roof_m: float,
    rng: np.random.Generator,
    rgb: Rgb | None = None,
) -> None:
    half = rng.uniform(0.3, 0.55)
    box = design.box._replace(middle=at, long_m=2 * half, short_m=0.8)
    rgb = rgb or shade(BRICK if rng.random() < 0.7 else STONE, rng.uniform(0.7, 1.3))
    top_m = roof_m + rng.uniform(0.8, 1.5)
    faces.box(box.plan(), roof_m - 1.6, top_m, rgb, top=shade(rgb, 0.3))


def _mansard(faces: Faces, design: _Design, rng: np.random.Generator) -> bool:
    """Slopes up from every wall to a flat crown, if the outline is wide enough for one.
    From the water it reads as a hipped roof of any shape.
    """
    outline, top_m = design.outline, design.top_m
    fits = ((by_m, inset(outline, by_m)) for by_m in MANSARD_M)
    run_m, crown = next(((r, c) for r, c in fits if c is not None), (0.0, None))
    eaves = inset(outline, -EAVES_M)
    if crown is None or eaves is None:
        return False
    slope = math.tan(rng.uniform(*design.manner.pitch_rad))
    crown_m, eaves_m = top_m + run_m * slope, top_m - EAVES_M * slope
    under_m = eaves_m - EAVES_DEEP_M
    faces.band((eaves, eaves_m), (crown, crown_m), Part.ROOF, design.tile)
    faces.band((eaves, under_m), (eaves, eaves_m), Part.TRIM, design.trim)
    faces.band((outline, under_m), (eaves, under_m), Part.TRIM, design.trim)
    faces.add([(*p, crown_m) for p in crown], Part.DECK, _pick(rng, (FELT,)))
    if design.kind == "shed":
        return True
    if run_m * slope > 1.8 and rng.random() < design.manner.dormers:
        for row in zip(eaves, np.roll(eaves, -1, 0), strict=True):
            _dormers(faces, design, row, eaves_m, slope, run_m, rng)
    for _ in range(1 + int(area_m2(outline) // 150)):
        at = 0.6 * crown[rng.integers(len(crown))] + 0.4 * crown.mean(0)
        if within(crown, at[None])[0]:
            _chimney(faces, design, at, crown_m, rng)
    return True


def _flat(faces: Faces, design: _Design, rng: np.random.Generator) -> None:
    """A deck behind a cornice, at times under a penthouse, and what stands on it."""
    top_m, felt = design.top_m, shade(FELT, rng.uniform(0.6, 1.5))
    if design.tile_said:
        felt = design.tile
    _cornice(faces, design, design.outline, top_m, rng)
    deck = design.outline
    faces.add([(*p, top_m) for p in deck], Part.DECK, felt)
    if design.kind == "block" and design.levels >= 5 and rng.random() < 0.55:
        upper = inset(deck, rng.uniform(1.8, 3.2))
        if upper is not None and area_m2(upper) > 40.0:
            glazed = Facade(width=0.7, height=0.7, seed=design.facade.seed)
            _walls(faces, design, upper, top_m, top_m + STOREY_M, glazed)
            deck, top_m = upper, top_m + STOREY_M
            _cornice(faces, design, deck, top_m, rng)
            faces.add([(*p, top_m) for p in deck], Part.DECK, felt)
    area = area_m2(deck)
    if area > 60.0:
        _clutter(faces, design, deck, top_m, min(int(area / 120.0), 12), rng)


def _cornice(
    faces: Faces,
    design: _Design,
    ring: np.ndarray,
    top_m: float,
    rng: np.random.Generator,
) -> None:
    """The lip round a flat roof, which shades the wall under it."""
    lip = inset(ring, -rng.uniform(0.12, 0.45))
    if lip is None:
        return
    rgb = design.trim if rng.random() < 0.6 else design.wall
    low, high = top_m - 0.1, top_m + rng.uniform(0.25, 0.7)
    faces.band((ring, low), (lip, low), Part.TRIM, rgb)
    faces.band((lip, low), (lip, high), Part.TRIM, rgb)
    faces.band((lip, high), (ring, high), Part.TRIM, rgb)


def _clutter(
    faces: Faces,
    design: _Design,
    deck: np.ndarray,
    top_m: float,
    count: int,
    rng: np.random.Generator,
) -> None:
    """A stair head, a mast, and `count` vents and plant boxes on a flat roof."""
    # Judgement: each one's half sizes and height.
    things = [((0.3, 0.8), (0.3, 0.7), (0.6, 1.9))] * count
    if design.levels >= 3:
        things.append(((1.3, 2.6), (1.2, 2.0), (2.2, 3.6)))
        things.append(((0.06, 0.06), (0.06, 0.06), (3.0, 7.0)))
    low, high = deck.min(0), deck.max(0)
    for along, across, tall in things:
        grey = rng.uniform(0.25, 0.55)
        at = rng.uniform(low, high)
        box = Box(
            at,
            design.box.along,
            design.box.across,
            2 * rng.uniform(*along),
            2 * rng.uniform(*across),
        )
        if within(deck, box.plan()).all():
            faces.box(box.plan(), top_m, top_m + rng.uniform(*tall), (grey, grey, grey))


def _boards(faces: Faces, design: _Design, rgb: Rgb) -> None:
    """Boards up both sides of every sharp corner of a wooden house, to its eaves."""
    eaves_m = design.top_m - EAVES_DEEP_M
    _corners(faces, design.outline, design.foot_m, eaves_m, BOARD_M, rgb)


def _corners(
    faces: Faces,
    outline: np.ndarray,
    low_m: float,
    high_m: float,
    wide_m: float,
    rgb: Rgb,
) -> None:
    """A strip `wide_m` wide up both sides of every sharp corner."""
    edges = np.roll(outline, -1, 0) - outline
    long_m = np.hypot(*edges.T)
    along = edges / long_m[:, None]
    before, wide = np.roll(along, 1, 0), long_m > WINDOWED_M
    # Judgement: from 30 degrees, a turn that is no part of a round wall.
    sharp = np.abs(before[:, 0] * along[:, 1] - before[:, 1] * along[:, 0]) > 0.5
    held = sharp & wide & np.roll(wide, 1)
    for at, back, ahead in zip(outline[held], before[held], along[held], strict=True):
        for start, stop, way in (
            (at - back * wide_m, at, back),
            (at, at + ahead * wide_m, ahead),
        ):
            off = np.array([way[1], -way[0]]) * PROUD_M
            p, q = start + off, stop + off
            corners = [(*p, low_m), (*q, low_m), (*q, high_m), (*p, high_m)]
            faces.add(corners, Part.TRIM, rgb)


def _bay_windows(faces: Faces, design: _Design, beside: Sequence[np.ndarray]) -> None:
    """Canted bays from the ground up, as on Southsea's terraces: along a house's long
    sides, or across its short ones where a long side touches the next house.
    """
    box, outline = design.box, design.outline
    sides = list(zip(outline, np.roll(outline, -1, 0), strict=True))
    for way, side_m in ((box.along, box.long_m), (box.across, box.short_m)):
        # Judgement: a side, not a wing's end.
        fronts = [
            (a, b)
            for a, b in sides
            if math.dist(a, b) >= 0.8 * side_m
            and abs((b - a) @ way) > 0.9 * math.dist(a, b)
        ]
        plans = [p for a, b in fronts for p in _bay_plans(a, b, design.bay_m)]
        rings = [*beside, outline]
        free = [p for p in plans if not any(_crosses(r, p) for r in rings)]
        # Judgement: a front is open for more than half its length.
        if len(free) > len(plans) / 2:
            for k, plan in enumerate(free, 1):
                _bay_window(faces, design, plan, 64.0 * k)
            return


def _crosses(ring: np.ndarray, plan: np.ndarray) -> bool:
    """Whether a bay's three walls, `plan` (4, 2), run through `ring`."""
    # Judgement: a point every 15 cm or so finds any house.
    walls = np.linspace(plan[:-1], plan[1:], 9)[1:]
    return bool(within(ring, walls.reshape(-1, 2)[:-1]).any())


def _bay_plans(a: np.ndarray, b: np.ndarray, bay_m: float) -> list[np.ndarray]:
    """Where bays stand out of the wall from `a` to `b`, each (4, 2)."""
    long_m = math.dist(a, b)
    n = max(1, round(long_m / bay_m))
    along = (b - a) / long_m
    out = np.array([along[1], -along[0]]) * BAY_OUT_M
    half = 0.42 * long_m / n * along
    face = 0.55 * half
    middles = [a + along * (k + 0.5) * long_m / n for k in range(0, n, BAY_EVERY)]
    return [
        np.array([at - half, at - face + out, at + face + out, at + half])
        for at in middles
    ]


def _bay_window(faces: Faces, design: _Design, plan: np.ndarray, first: float) -> None:
    """One, its windows drawn from the bay `first` on."""
    low_m = design.foot_m
    # Judgement: under the deepest eaves.
    top_m = min(design.floor_m + 3 * design.storey_m, design.top_m - 0.7)
    # Whole storeys, so that the roof cuts through no window:
    # test_a_bay_window_ends_over_whole_storeys.
    high = float(min(3, design.levels))
    low = (low_m - design.floor_m) / (top_m - design.floor_m) * high
    pane = Facade(width=0.78, height=0.62, seed=design.facade.seed)
    for i, (p, q) in enumerate(pairwise(plan)):
        u = first + 2 * i
        corners = [(*p, low_m), (*q, low_m), (*q, top_m), (*p, top_m)]
        bays = [(u, low), (u + 1, low), (u + 1, high), (u, high)]
        faces.add(corners, Part.WALL, STUCCO, bays, pane)
    faces.add([(*p, top_m) for p in plan], Part.DECK, LEAD)


def _balconies(faces: Faces, design: _Design, rng: np.random.Generator) -> None:
    """The kind its design carries, if any."""
    many = design.kind == "block" and design.levels >= 3
    if design.iron:
        _iron_balconies(faces, design, rng)
    elif many and rng.random() < design.manner.balconies:
        _deep_balconies(faces, design, rng)


def _deep_balconies(faces: Faces, design: _Design, rng: np.random.Generator) -> None:
    """Balconies on most long walls, one to a flat or in runs along each floor, but
    for the lowest over the ground.
    """
    outline = design.outline
    deep = rng.uniform(1.0, 1.7)
    runs = rng.random() < 0.45
    rail = _pick(rng, (*RAILS, design.wall))
    every = int(rng.integers(2, 4))
    wide = 1 if every == 2 else int(rng.integers(1, 3))
    clear = (design.foot_m - design.floor_m) / design.storey_m
    lowest = min(1, math.floor(clear) + 2)
    floors = design.floor_m + design.storey_m * np.arange(lowest, design.levels)
    for a, b in zip(outline, np.roll(outline, -1, 0), strict=True):
        long_m = math.dist(a, b)
        if long_m < 6.5 or rng.random() < 0.25:
            continue
        along = (b - a) / long_m
        out = np.array([along[1], -along[0]]) * deep
        n = max(1, round(long_m / design.bay_m))
        bay = long_m / n
        spans = [(0.6, long_m - 0.6)]
        if not runs:
            firsts = range(int(rng.integers(0, 2)), n, every)
            spans = [(k * bay + 0.15, min(k + wide, n) * bay - 0.15) for k in firsts]
        for start, stop in spans:
            left, right = a + along * start, a + along * stop
            plan = np.array([left, left + out, right + out, right])
            for floor in floors:
                _balcony(faces, plan, float(floor), design.trim, rail)


def _iron_balconies(faces: Faces, design: _Design, rng: np.random.Generator) -> None:
    """A shallow balcony at each window over the ground floor, and at times one along
    the whole first floor, as on the old houses of Lisbon.
    """
    slab = design.manner.surround or design.trim
    # Judgement: by the look of Lisbon's, less than a step deep.
    deep = rng.uniform(0.35, 0.6)
    joined = rng.random() < 0.3
    for a, b in zip(design.outline, np.roll(design.outline, -1, 0), strict=True):
        long_m = math.dist(a, b)
        if long_m <= WINDOWED_M:
            continue
        along = (b - a) / long_m
        out = np.array([along[1], -along[0]]) * deep
        n = max(1, round(long_m / design.bay_m))
        bay = long_m / n
        half = min(0.5 * design.facade.width + 0.12, 0.45) * bay
        for level in range(1, design.levels):
            spans = [((k + 0.5) * bay - half, (k + 0.5) * bay + half) for k in range(n)]
            if joined and level == 1:
                spans = [(spans[0][0], spans[-1][1])]
            floor_m = design.floor_m + level * design.storey_m
            for start, stop in spans:
                left, right = a + along * start, a + along * stop
                plan = np.array([left, left + out, right + out, right])
                _open_balcony(faces, plan, floor_m, slab)


def _open_balcony(faces: Faces, plan: np.ndarray, floor_m: float, slab: Rgb) -> None:
    """A stone slab under rails."""
    under_m = floor_m - 0.5 * SLAB_M
    faces.add([(*p, floor_m) for p in plan], Part.TRIM, slab)
    faces.add([(*p, under_m) for p in plan[::-1]], Part.TRIM, slab)
    for a, b in pairwise(plan):
        edge = [(*a, under_m), (*b, under_m), (*b, floor_m), (*a, floor_m)]
        faces.add(edge, Part.TRIM, slab)
        railing(faces, a, b, floor_m)


def railing(faces: Faces, a: np.ndarray, b: np.ndarray, floor_m: float) -> None:
    """An iron rail from `a` to `b`, its `bays` in metres along and up."""
    wide, low, high = math.dist(a, b), floor_m, floor_m + RAIL_M
    corners = [(*a, low), (*b, low), (*b, high), (*a, high)]
    metres = [(0.0, 0.0), (wide, 0.0), (wide, RAIL_M), (0.0, RAIL_M)]
    faces.add(corners, Part.RAIL, IRON, metres)


def _balcony(
    faces: Faces, plan: np.ndarray, floor_m: float, slab: Rgb, rail: Rgb
) -> None:
    low = floor_m - SLAB_M
    faces.add([(*p, low) for p in plan[::-1]], Part.TRIM, slab)
    for a, b in pairwise(plan):
        for z0, z1, rgb in ((low, floor_m, slab), (floor_m, floor_m + RAIL_M, rail)):
            faces.add([(*a, z0), (*b, z0), (*b, z1), (*a, z1)], Part.TRIM, rgb)


def _boat(
    faces: Faces,
    outline: np.ndarray,
    foot: float,
    deck: float,
    rng: np.random.Generator,
) -> None:
    """A boat at its berth, plain enough to stand by the hundred: a hull, a cabin, and
    on a sailing boat a mast and the sail stowed along its boom.

    `outline` is (5, 2) floats in world metres, from the stern, its middle corner the
    bow; see `coasts.moored`.
    """
    stern, bow = outline[[0, -1]].mean(0), outline[len(outline) // 2]
    long_m = float(np.hypot(*(bow - stern)))
    ahead = (bow - stern) / long_m
    left = np.array([-ahead[1], ahead[0]])
    wide_m = float(np.ptp(outline @ left))
    faces.worn = 0.3 * faces.worn  # Judgement: a boat is painted more than a house.

    def along_keel(at: float, to: float, wide: float) -> np.ndarray:
        """Its plan along the keel, both ends as shares of the hull from the stern."""
        a, b = stern + ahead * long_m * at, stern + ahead * long_m * to
        side = left * wide / 2
        return np.array([a - side, b - side, b + side, a + side])

    faces.box(outline, foot, deck, _pick(rng, HULLS))
    sails = rng.random() < SAILING
    # Judgement: a sailing boat's low cabin and a motor boat's wheelhouse.
    cabin = (0.3, 0.7, 0.55, 0.45) if sails else (0.3, 0.65, 0.7, 1.5)
    low, high, share, up_m = cabin
    faces.box(along_keel(low, high, share * wide_m), deck, deck + up_m, PLASTER)
    if not sails:
        return
    # Judgement: a mast 1.2 to 1.4 hulls high, stepped over half way to the bow.
    thick_m, step = 0.015 * long_m, 0.58
    mast = along_keel(step, step + thick_m / long_m, thick_m)
    faces.box(mast, deck, deck + rng.uniform(1.2, 1.4) * long_m, ALLOY)
    boom_m = deck + up_m + 0.6
    cover = _pick(rng, COVERS)
    faces.box(along_keel(0.15, step, 0.25), boom_m, boom_m + 0.35, cover)


def _fort(
    faces: Faces, outline: np.ndarray, foot_m: float, top_m: float, manner: Manner
) -> None:
    """A blank stone wall, or a keep, under a parapet with openings for guns."""
    # Judgement: old everywhere, and the same along all the lengths of one wall.
    faces.worn = 0.8
    rgb = manner.stone
    ahead = np.roll(outline, -1, 0) - outline
    long_m = np.linalg.norm(ahead, axis=1)
    along = ahead / long_m[:, None]
    before = np.roll(along, 1, 0)
    turns = before[:, 0] * along[:, 1] - before[:, 1] * along[:, 0]
    # test_the_ends_of_a_length_of_town_wall_stay_open_to_the_next
    square = np.minimum(turns, np.roll(turns, -1)) > 0.99
    wide = np.abs(long_m - RAMPART_M) < 0.1
    fronts = ~(square & wide) | wide.all()
    _masonry(faces, outline, foot_m, top_m, rgb)
    out = np.stack([along[:, 1], -along[:, 0]], axis=1)
    by_m = CORDON_OUT_M * fronts
    sides = np.stack([np.roll(out, 1, 0), out], axis=1)
    moved = np.stack([np.roll(by_m, 1), by_m], axis=1)[..., None]
    # `test_a_fort_stands_where_two_of_its_sides_are_in_line`: `solve` would raise.
    cordon = outline + (np.linalg.pinv(sides) @ moved)[..., 0]
    low_m = top_m - CORDON_UNDER_M
    _masonry(faces, cordon, low_m - CORDON_M, low_m, rgb, under=True)
    acute_cos = np.maximum(-(before * along).sum(axis=1), 0.0)
    for k in np.flatnonzero(fronts):
        sharp = turns[k] > SHARP_SIN or (turns[k] > 0.0 and acute_cos[k] > 0.0)
        # `test_no_two_merlons_of_a_fort_share_room`: past the parapet round the corner.
        reach_m = PARAPET_M[0] * (1.0 + acute_cos[k]) / max(turns[k], 1e-3)
        clear_m = reach_m if sharp and fronts[k - 1] else 0.0
        clear_m = min(clear_m, 0.3 * long_m[k])
        _merlons(faces, (outline[k], along[k]), (clear_m, long_m[k]), top_m, rgb)
    if manner.turrets:
        for at in outline[(turns > SHARP_SIN) & fronts & np.roll(fronts, 1)]:
            _turret(faces, at, top_m, rgb)


def _merlons(
    faces: Faces,
    side: tuple[np.ndarray, np.ndarray],
    span_m: tuple[float, float],
    top_m: float,
    rgb: Rgb,
) -> None:
    """A parapet over `span_m` of a side from a corner along a way, with openings."""
    start, way = side
    deep_m, high_m = PARAPET_M
    inward = np.array([-way[1], way[0]]) * deep_m
    count = max(1, round((span_m[1] - span_m[0]) / (MERLON_M + EMBRASURE_M)))
    step_m = (span_m[1] - span_m[0]) / count
    gap_m = min(EMBRASURE_M, 0.3 * step_m)
    for i in range(count):
        a = start + way * (span_m[0] + i * step_m + gap_m / 2)
        b = a + way * (step_m - gap_m)
        plan = np.array([a, b, b + inward, a + inward])
        _masonry(faces, plan, top_m, top_m + high_m, rgb)


def _turret(faces: Faces, at: np.ndarray, top_m: float, rgb: Rgb) -> None:
    """A round sentry box on a corbel over the corner `at`, under a dome."""
    radius_m, high_m = TURRET_M
    angles = np.linspace(0.0, 2 * math.pi, 10, endpoint=False)
    ring = np.stack([np.cos(angles), np.sin(angles)], axis=1) * radius_m
    # Judgement: a corbel under, a waist, a lip and a dome, as shares of the radius.
    profile = (
        (0.15, -1.6),
        (1.0, -0.4),
        (1.0, high_m - 0.2),
        (1.2, high_m - 0.1),
        (1.2, high_m),
        (0.85, high_m + 0.45),
        (0.4, high_m + 0.75),
        (0.05, high_m + 0.95),
    )
    for (inner, low_m), (outer, up_m) in pairwise(profile):
        low = (at + inner * ring, top_m + low_m)
        faces.band(low, (at + outer * ring, top_m + up_m), Part.MASONRY, rgb)


def _masonry(
    faces: Faces,
    plan: np.ndarray,
    low_m: float,
    high_m: float,
    rgb: Rgb,
    under: bool = False,
) -> None:
    """A closed box of stone, its `under`side too where it shows."""
    faces.band((plan, low_m), (plan, high_m), Part.MASONRY, rgb)
    faces.add([(*p, high_m) for p in plan], Part.MASONRY, rgb)
    if under:
        faces.add([(*p, low_m) for p in plan[::-1]], Part.MASONRY, rgb)


def _church(
    faces: Faces,
    design: _Design,
    mapped: Sequence[BellTower],
    rng: np.random.Generator,
) -> None:
    """A steep nave, or a mansard on a cross or another plan that no one ridge spans.

    Its towers stand where they are `mapped`. Otherwise one stands inside an end of the
    nave, a pair at that end's corners, and one over the middle of another plan where
    there is room. An oblong chapel has a bell turret on its gable.
    """
    box, steeples = design.box, design.manner.steeples
    steeple = steeples[int(rng.integers(len(steeples)))]
    foot_m, top_m = design.foot_m, design.top_m
    chapel = box.short_m < CHAPEL_M and not mapped
    # Judgement: a tower's width of its nave's.
    side_m = min((0.25 if steeple.pair else 0.45) * box.short_m, TOWER_M)
    if design.oblong:
        design = replace(design, outline=box.plan())
        ridge_m = _nave(faces, design)
        # Judgement: 30 cm proud of the walls.
        end = box.middle - box.along * ((box.long_m - side_m) / 2 + 0.3)
        aside = box.across * ((box.short_m - side_m) / 2 + 0.3)
        stands = [end - aside, end + aside] if steeple.pair else [end]
        if chapel:
            # Judgement: a turret's width of the chapel's.
            side_m = 0.16 * box.short_m
            stands = [box.middle - box.along * (box.long_m - side_m) / 2]
            foot_m, top_m = top_m, ridge_m - 0.5 * side_m
    else:
        _walls(faces, design, design.outline, design.floor_m, design.top_m)
        if not _mansard(faces, design, rng):
            _flat(faces, design, rng)
        room = keeps_to(design.outline, _square(box, box.middle, side_m))
        stands = [box.middle] if room and not chapel else []
    head_m = top_m + steeple.belfry * side_m
    if not mapped:
        for at in stands:
            _tower(faces, design, steeple, _square(box, at, side_m), foot_m, head_m)
    for outline, height_m in mapped:
        known = boxed(outline)
        wide_m = min(known.short_m, TOWER_M) if known.short_m > POINT_M else side_m
        head_m, cap = top_m + steeple.belfry * wide_m, steeple
        if height_m is not None:
            # Judgement: a tower stands a metre over its church's walls at least.
            over_m = max(design.floor_m + height_m - top_m, 1.0)
            tip_m = max(steeple.rise, steeple.pinnacles) * wide_m
            low = min(over_m / tip_m, 1.0)
            cap = steeple._replace(
                rise=low * steeple.rise, pinnacles=low * steeple.pinnacles
            )
            head_m = top_m + over_m - low * tip_m
        plan = _square(box, known.middle, wide_m)
        _tower(faces, design, cap, plan, foot_m, head_m)


def _square(box: Box, at: np.ndarray, side_m: float) -> np.ndarray:
    return box._replace(middle=at, long_m=side_m, short_m=side_m).plan()


def _tower(
    faces: Faces,
    design: _Design,
    steeple: Steeple,
    plan: np.ndarray,
    foot_m: float,
    head_m: float,
) -> None:
    """Its walls on `plan`, a square, up to `head_m`, and its cap on them."""
    box, part = design.box, Part.DECK if steeple.sheet else Part.TRIM
    at, side_m = plan.mean(0), math.dist(plan[0], plan[1])
    faces.box(plan, foot_m, head_m, design.wall)
    if steeple.stones:
        wide_m = CORNERSTONE * side_m
        _corners(faces, plan, foot_m, head_m, wide_m, steeple.stones)
    _louvres(faces, plan, head_m)
    # Judgement: a pinnacle's width of its tower's side.
    slim_m = 0.16 * side_m
    if steeple.pinnacles > 0.0:
        for corner in _square(box, at, side_m - slim_m):
            foot = _square(box, corner, slim_m)
            tip_m = head_m + steeple.pinnacles * side_m
            faces.band(
                (foot, head_m),
                (corner + 0.1 * (foot - corner), tip_m),
                Part.TRIM,
                design.wall,
            )
    eaves = plan
    if steeple.sides == 8:
        eaves = at + ring(8, side_m) @ np.array([box.along, box.across])
    shape = DOME if steeple.domed else ((1.0, 0.0), (0.03, 1.0))
    capped(
        faces, eaves, (head_m, head_m + steeple.rise * side_m), shape, part, steeple.cap
    )


def ring(sides: int, width_m: float) -> np.ndarray:
    """(sides, 2), anticlockwise about the origin, its first side toward +Y."""
    turn = math.pi / 2 + math.pi / sides * (2 * np.arange(sides) - 1)
    out_m = width_m / 2 / math.cos(math.pi / sides)
    return out_m * np.c_[np.cos(turn), np.sin(turn)]


def spar(
    faces: Faces,
    a: np.ndarray,
    b: np.ndarray,
    wide_a_m: float,
    wide_b_m: float,
    rgb: Rgb,
    sides: int = SPAR_SIDES,
    part: Part = Part.IRON,
) -> None:
    """A closed round bar between two points, (3,), `wide_a_m` and `wide_b_m` thick."""
    along = (b - a) / math.dist(a, b)
    aside = np.eye(3)[np.argmin(np.abs(along))]
    u = np.cross(along, aside)
    u /= np.linalg.norm(u)
    basis = np.array([u, np.cross(along, u)])
    low: list[list[float]] = (a + ring(sides, wide_a_m) @ basis).tolist()
    high: list[list[float]] = (b + ring(sides, wide_b_m) @ basis).tolist()
    for i in range(sides):
        k = (i + 1) % sides
        faces.add([low[i], low[k], high[k], high[i]], part, rgb)
    faces.add(low[::-1], part, rgb)
    faces.add(high, part, rgb)


def capped(
    faces: Faces,
    eaves: np.ndarray,
    span_m: tuple[float, float],
    shape: Sequence[tuple[float, float]],
    part: Part,
    rgb: Rgb,
) -> None:
    """A roof on `eaves`, (N, 2), between the two heights of `span_m`, through `shape`'s
    (share of its width, of its height).
    """
    (low_m, high_m), middle = span_m, eaves.mean(0)
    rings = [
        (middle + wide * (eaves - middle), low_m + up * (high_m - low_m))
        for wide, up in shape
    ]
    for low, high in pairwise(rings):
        faces.band(low, high, part, rgb)
    faces.add([(*p, high_m) for p in rings[-1][0]], part, rgb)


def _louvres(faces: Faces, plan: np.ndarray, head_m: float) -> None:
    """The openings its bells sound through, one high on each side."""
    for a, b in zip(plan, np.roll(plan, -1, 0), strict=True):
        side_m = math.dist(a, b)
        along = (b - a) / side_m
        middle = (a + b) / 2 + PROUD_M * np.array([along[1], -along[0]])
        # Judgement: their half width, foot, springing and tip, in sides.
        half, low, spring, tip = np.array([0.17, 0.85, 0.35, 0.15]) * side_m
        corners = [
            (*(middle - half * along), head_m - low),
            (*(middle + half * along), head_m - low),
            (*(middle + half * along), head_m - spring),
            (*middle, head_m - tip),
            (*(middle - half * along), head_m - spring),
        ]
        arch = [(0.0, 0.0), (1.0, 0.0), (1.0, 0.7), (0.5, 1.0), (0.0, 0.7)]
        faces.add(corners, Part.WALL, LOUVRE, arch, OPENING)


def _nave(faces: Faces, design: _Design) -> float:
    """Its walls, roof and gables; returns its ridge's height in world."""
    box, top_m, ring = design.box, design.top_m, design.outline
    _walls(faces, design, ring, design.floor_m, top_m)
    ridge_m = top_m + math.tan(design.manner.pitch_rad[1]) * box.short_m / 2
    ends = [box.middle + s * box.along * box.long_m / 2 for s in (-1, 1)]
    for a, b, start, stop in ((0, 1, *ends), (2, 3, *ends[::-1])):
        corners = [(*ring[a], top_m), (*ring[b], top_m), (*stop, ridge_m)]
        faces.add([*corners, (*start, ridge_m)], Part.ROOF, design.tile)
    for a, b in ((1, 2), (3, 0)):
        _gable(faces, design, ring[[a, b]], ridge_m)
    return ridge_m
