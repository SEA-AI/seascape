"""A real coast: its ground, what stands on it, and a spot on its water to look from.

A chart's own frame, `chart`: +X east, +Y north and +Z up, about its middle. Its grids
are (X, Y), each value at its cell's middle.
"""

from collections.abc import Sequence
from copy import deepcopy
from typing import NamedTuple

import cv2
import numpy as np

from seascape.physics import earth, terrain
from seascape.physics.buildings import (
    CHAPEL_M,
    UNSAID,
    BellTower,
    Footprint,
    Kind,
    Look,
    area_m2,
    boxed,
    within,
)

# Judgement: a town's quay and streets show at this, as a boulder's width does.
CELL_M = 8.0
# ESA WorldCover's classes: Product User Manual v2.0, 2022, table 3,
# https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/docs/WorldCover_PUM_V2.0.pdf.
TREES, GRASS, CROPS, BUILT, WATER, NONE = 10, 30, 40, 50, 80, 0
FIELDS = (GRASS, CROPS)
# Judgement: how steeply a shore rises from the sea and falls under it, the height that
# takes it to, how far inland the satellite's height takes over, in the open and in a
# town, and a town's quay over the sea.
SHORE_SLOPE, SEABED_SLOPE, SHORE_M = 0.28, 0.35, 2.2
INLAND_M, TOWN_INLAND_M = 45.0, 20.0
QUAY_M = 2.6
# Judgement: how wide a beach lies before the grass.
BEACH_M = 22.0
# Judgement: the relief no satellite sees, its spread and its longest.
RELIEF_M, RELIEF_REACH_M = 0.9, 150.0
# Judgement: a town is where this share of the ground this many cells about is built on.
TOWN, TOWN_CELLS = 0.3, 9
# Judgement: walls where the map gives none: a house's two storeys, a small
# shed's, a large one's, a block's two to four, a church's, a tower's,
# a pier's and a fort's, whose lengths have to meet, and how high a boat's deck floats.
WALLS_M: dict[Kind, tuple[float, float]] = {
    "house": (4.5, 6.5),
    "block": (5.5, 11.0),
    "shed": (4.0, 9.0),
    "church": (7.0, 11.0),
    "tower": (12.0, 25.0),
    "pier": (0.6, 0.6),
    "fort": (6.0, 6.0),
    "boat": (0.9, 1.4),
}
SMALL_SHED_M2, SMALL_SHED_M = 60.0, 3.0
# Judgement: a pier under this carries a slab this high on piles; a larger is a quay.
PIER_M2, DECK_M = 1500.0, 0.7
# Judgement: a pontoon is narrower than a quay and longer than a landing stage. Its
# berths are this long, a boat takes this share of its length across, with this between
# them, and this many lie empty.
PONTOON_WIDE_M, PONTOON_LONG_M = 4.0, 14.0
BERTH_M, BEAM, FENDER_M, EMPTY = (7.0, 12.5), 0.32, 0.7, 0.15
# Judgement: how far a hull floats under the water.
DRAFT_M = 0.5
# Judgement: how far walls run on into the ground, past the bottom of a quay's:
# test_a_building_by_the_wall_stands_on_the_quay.
FOOTING_M = 5.0
# Judgement: half the views face any shore, half one built up this far about it.
BUILT_VIEWS = 0.5
BUILT_REACH_M = 250.0
# Judgement: no boat's camera comes nearer a shore, nor its aim nearer the chart's edge.
OFFING_M, MARGIN_M = 60.0, 400.0
# Judgement: enough that a harbour full of boats still finds a spot.
SPOTS = 4096


class Structure(NamedTuple):
    """A building or pier: its outline (N, 2) in `chart`, anticlockwise, and its walls'
    height, None where nobody mapped it. `towers` are a church's own, and `look` what
    the map says of its walls and roof. Parts of one `building` share its number.
    """

    outline_m: np.ndarray
    kind: Kind
    height_m: float | None
    towers: tuple[BellTower, ...] = ()
    look: Look = UNSAID
    building: int | None = None

    @property
    def area_m2(self) -> float:
        """The area of its plan."""
        return area_m2(self.outline_m)

    @property
    def quay(self) -> bool:
        """Whether it is a pier too wide for piles."""
        return self.kind == "pier" and self.area_m2 > PIER_M2


class Relief(NamedTuple):
    """A square's ground over the sea, NaN where it is all sea, and its WorldCover."""

    half_m: float
    ground_m: np.ndarray
    cover: np.ndarray

    @property
    def cell_m(self) -> float:
        """The grid's step."""
        return 2 * self.half_m / len(self.cover)

    @property
    def middles_m(self) -> np.ndarray:
        """Its cells' middles, along either axis."""
        return -self.half_m + (np.arange(len(self.cover)) + 0.5) * self.cell_m

    @property
    def sea(self) -> np.ndarray:
        """Which cells are water."""
        return np.isin(self.cover, (WATER, NONE)) | np.isnan(self.ground_m)


class Chart(NamedTuple):
    """A coast as mapped: which cells of its square are land, the ground there and
    around it, and what stands on it.
    """

    half_m: float
    land: np.ndarray
    near: Relief
    far: Relief
    structures: Sequence[Structure]

    @property
    def cell_m(self) -> float:
        """The step of `land`."""
        return 2 * self.half_m / len(self.land)


class Ground(NamedTuple):
    """A chart's ground on an even grid of points."""

    x_m: np.ndarray
    """(N,), and the same along +Y."""
    up_m: np.ndarray
    """(N, N), over the sea."""
    wooded: np.ndarray
    built: np.ndarray
    town: np.ndarray
    """Where a town stands; its shore there is a quay."""
    beach: np.ndarray
    """The share of each point that is beach, a half where the grass starts."""

    def at(self, p_chart: np.ndarray) -> np.ndarray:
        """Its height at each of `p_chart` (M, 2)."""
        half_m = float(self.x_m[-1]) + CELL_M / 2
        return sampled(self.up_m, half_m, p_chart[:, None])[:, 0]


class Hills(NamedTuple):
    """The ground around a chart's square, on an even grid of points."""

    x_m: np.ndarray
    """(N,), and the same along +Y."""
    up_m: np.ndarray
    """(N, N), over the sea; the seabed at sea and inside the square."""
    wooded: np.ndarray
    fields: np.ndarray
    built: np.ndarray


class Spot(NamedTuple):
    """The chart's pose in world."""

    p_world_chart: tuple[float, float]
    R_world_chart: np.ndarray

    def world(self, p_chart: np.ndarray) -> np.ndarray:
        """`p_chart` (..., 2) in world."""
        return self.p_world_chart + p_chart @ self.R_world_chart.T


def sampled(
    grid: np.ndarray, half_m: float, p_chart: np.ndarray, how: int = cv2.INTER_LINEAR
) -> np.ndarray:
    """`grid` over a square at `p_chart` (N, M, 2), held at its edge outside."""
    at = (p_chart + half_m) * len(grid) / (2 * half_m) - 0.5
    x, y = np.moveaxis(at.astype(np.float32), -1, 0)
    return cv2.remap(grid, y, x, how, borderMode=cv2.BORDER_REPLICATE)


def inland_m(land: np.ndarray, cell_m: float) -> np.ndarray:
    """How far each cell of `land` lies from the shore, negative at sea."""
    land = land.astype(np.uint8)
    dry, wet = (
        cv2.distanceTransform(side, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        for side in (land, 1 - land)
    )
    return (dry - wet) * cell_m


def built_on(
    structures: Sequence[Structure], n: int, corner_m: float, cell_m: float
) -> np.ndarray:
    """The cells they and their towers stand on, of an (n, n) grid whose first's middle
    is `corner_m`.
    """
    plots = np.zeros((n, n), np.uint8)
    outlines = [
        outline_m
        for structure in structures
        for outline_m in (structure.outline_m, *(t.outline_m for t in structure.towers))
    ]
    for outline_m in outlines:
        corners = (outline_m[:, ::-1] - corner_m) / cell_m
        cv2.fillPoly(plots, [np.round(corners * 16).astype(np.int32)], 1, shift=4)
    return plots


def _piers(chart: Chart) -> np.ndarray:
    """Which of `chart.land`'s cells a pier wide enough to be a quay covers."""
    n, corner_m = len(chart.land), chart.cell_m / 2 - chart.half_m
    piers = [structure for structure in chart.structures if structure.quay]
    return built_on(piers, n, corner_m, chart.cell_m) > 0


def quayed(chart: Chart) -> np.ndarray:
    """Which of `chart.land`'s cells are land or a quay reaching out from it."""
    return chart.land | _piers(chart)


def ground(
    chart: Chart, rng: np.random.Generator, shore: terrain.Shore = "rock"
) -> Ground:
    """The satellite's ground, met at the mapped shore by `shore` or a quay."""
    land = quayed(chart)
    half_m = chart.half_m
    n = round(2 * half_m / CELL_M) + 1
    x_m = np.linspace(-half_m, half_m, n)
    p_chart = np.stack(np.meshgrid(x_m, x_m, indexing="ij"), axis=-1)
    inland = sampled(inland_m(land, chart.cell_m), half_m, p_chart)
    near = chart.near
    cover = sampled(near.cover, near.half_m, p_chart, cv2.INTER_NEAREST)
    seen_m = sampled(np.nan_to_num(near.ground_m), near.half_m, p_chart)
    streets = (cover == BUILT).astype(np.float32)
    town = cv2.blur(streets, (TOWN_CELLS, TOWN_CELLS)) > TOWN
    off_m = -inland_m(_piers(chart), chart.cell_m)
    town |= sampled(off_m, half_m, p_chart) < CELL_M
    rough_m = 1.0 + RELIEF_M * terrain.fractal((n, n), CELL_M, RELIEF_REACH_M, rng)
    shore_m = np.clip(inland * SHORE_SLOPE, 0.0, SHORE_M)
    shore_m += np.clip(inland / INLAND_M, 0.0, 1.0) * rough_m
    quay = np.clip(inland, 0.0, 1.0) * QUAY_M
    reach_m = np.where(town, TOWN_INLAND_M, INLAND_M)
    seen_m *= np.clip(inland / reach_m, 0.0, 1.0)
    dry = np.maximum(seen_m, np.where(town, quay, shore_m))
    seabed = np.maximum(inland * SEABED_SLOPE, -terrain.SEABED_M)
    up_m = np.where(inland > 0.0, dry, seabed)
    plots = built_on(chart.structures, n, -half_m, CELL_M)
    built = cv2.dilate(plots, np.ones((3, 3), np.uint8)) > 0
    beach = np.zeros_like(up_m)
    if shore == "shingle":
        beach = np.clip(1.0 - inland / (2 * BEACH_M), 0.0, 1.0) * ~town
    wooded = (cover == TREES) & (up_m > terrain.SPRAY_M) & ~built & (beach < 1 / 2)
    built |= town & (cover != TREES) & (cover != GRASS)
    return Ground(x_m, up_m, wooded, built, town, beach)


def hills(chart: Chart) -> Hills:
    """The satellite's ground from the square's edge out."""
    far = chart.far
    x_m = far.middles_m
    from_middle_m = np.maximum(*np.abs(np.meshgrid(x_m, x_m, indexing="ij")))
    # A cell further in, or its slope up from the seabed shows as a strip of water:
    # test_no_water_parts_the_square_from_the_land_around_it.
    dry = ~far.sea & (from_middle_m > chart.half_m - far.cell_m)
    up_m = np.where(dry, np.maximum(far.ground_m, SHORE_M), -terrain.SEABED_M)
    covers = (TREES, FIELDS, BUILT)
    return Hills(x_m, up_m, *(dry & np.isin(far.cover, cover) for cover in covers))


def _walls_m(structure: Structure) -> tuple[float, float]:
    """Its walls' lowest and highest: as mapped, or else its kind's."""
    if structure.height_m is not None:
        return structure.height_m, structure.height_m
    if structure.kind == "shed" and structure.area_m2 < SMALL_SHED_M2:
        return SMALL_SHED_M, SMALL_SHED_M
    if structure.kind == "church":
        wide_m = boxed(structure.outline_m).short_m
        if wide_m < CHAPEL_M and not structure.towers:
            # Judgement: half as high as wide, and over a door.
            low_m = max(0.55 * wide_m, 2.6)
            return low_m, low_m
    return WALLS_M[structure.kind]


def _hull(stern: np.ndarray, ahead: np.ndarray, long_m: float) -> np.ndarray:
    """A boat's deck (5, 2), anticlockwise from its stern's right corner."""
    right = np.array([ahead[1], -ahead[0]]) * long_m * BEAM / 2
    # Judgement: a stern four fifths as wide as the middle.
    middle = stern + 0.55 * long_m * ahead
    return np.array(
        [
            stern + 0.8 * right,
            middle + right,
            stern + long_m * ahead,
            middle - right,
            stern - 0.8 * right,
        ]
    )


def _free(
    taken: np.ndarray, outline: np.ndarray, corner_m: float, cell_m: float
) -> bool:
    """Whether an outline lies whole on the grid, over none of its `taken` cells."""
    cells = (outline - corner_m) / cell_m
    low = np.floor(cells.min(axis=0)).astype(int)
    n = int(np.ceil(np.ptp(cells, axis=0).max())) + 2
    if low.min() < 0 or low.max() + n > len(taken):
        return False
    window = taken[low[0] : low[0] + n, low[1] : low[1] + n]
    placed = Structure(outline - low * cell_m, "boat", None)
    return not window[built_on([placed], n, corner_m, cell_m) > 0].any()


def moored(
    chart: Chart, rng: np.random.Generator, kept: Sequence[Structure]
) -> list[tuple[Structure, np.random.Generator]]:
    """Boats along both sides of the chart's pontoons, where they lie clear of land, of
    piers, of what is `kept` clear, and of each other. The map has the
    pontoons, not the boats. Each comes with its berth's own stream, so a berth lost
    changes no other boat's look.
    """
    n = round(2 * chart.half_m)
    cell_m = 2 * chart.half_m / n
    corner_m = cell_m / 2 - chart.half_m
    piers = [s for s in chart.structures if s.kind == "pier"]
    middles_m = np.linspace(corner_m, -corner_m, n)
    cells = ((middles_m + chart.half_m) / chart.cell_m).astype(int)
    shut = chart.land[np.ix_(cells, cells)] | (built_on(kept, n, corner_m, cell_m) > 0)
    taken = shut | (built_on(piers, n, corner_m, cell_m) > 0)
    boats: list[tuple[Structure, np.random.Generator]] = []
    for pier, own in zip(piers, rng.spawn(len(piers)), strict=True):
        box = boxed(pier.outline_m)
        if box.short_m > PONTOON_WIDE_M or box.long_m < PONTOON_LONG_M:
            continue
        berthed = []
        for side in (box.across, -box.across):
            edge = box.middle + side * (box.short_m / 2 + FENDER_M)
            along_m = -box.long_m / 2
            while True:
                long_m = own.uniform(*BERTH_M)
                step_m = long_m * BEAM + FENDER_M
                if along_m + step_m > box.long_m / 2:
                    break
                stern = edge + (along_m + step_m / 2) * box.along
                along_m += step_m
                boat = Structure(_hull(stern, side, long_m), "boat", None)
                # Judgement: 1.5 cells clear its stern of its own pontoon's.
                past_m = 1.5 * cell_m
                ahead = _hull(stern + past_m * side, side, long_m - past_m)
                afloat = _free(shut, boat.outline_m, corner_m, cell_m)
                clear = _free(taken, ahead, corner_m, cell_m)
                [look] = own.spawn(1)
                if own.random() > EMPTY and afloat and clear:
                    berthed.append((boat, look))
        taken |= built_on([boat for boat, _ in berthed], n, corner_m, cell_m) > 0
        boats += berthed
    return boats


def standing(
    chart: Chart, rng: np.random.Generator, plots: Sequence[np.ndarray]
) -> list[tuple[Structure, np.random.Generator]]:
    """The chart's structures but its quays and the buildings whose middle a landmark's
    plot, (4, 2), covers. Each comes with its own stream, so one cleared changes no
    other's look; parts of one building draw alike.
    """
    streams = rng.spawn(len(chart.structures))
    first: dict[int, int] = {}
    owners = [
        i if s.building is None else first.setdefault(s.building, i)
        for i, s in enumerate(chart.structures)
    ]
    return [
        (structure, deepcopy(streams[owner]))
        for structure, owner in zip(chart.structures, owners, strict=True)
        if not structure.quay
        and (structure.kind == "pier" or not _covered(structure, plots))
    ]


def _covered(structure: Structure, plots: Sequence[np.ndarray]) -> bool:
    middle = boxed(structure.outline_m).middle[None]
    return any(within(plan, middle)[0] for plan in plots)


def steepled(structures: Sequence[Structure]) -> list[Structure]:
    """`structures` with each tower that stands in a church made that church's own. One
    of half its church's plan or more is the church mapped twice, and goes.
    """
    churches = [i for i, s in enumerate(structures) if s.kind == "church"]
    own: dict[int, list[BellTower]] = {i: [] for i in churches}
    rest = dict(enumerate(structures))
    for i, tower in enumerate(structures):
        if tower.kind != "tower":
            continue
        middle = boxed(tower.outline_m).middle[None]
        for k in churches:
            if within(structures[k].outline_m, middle)[0]:
                del rest[i]
                # Judgement: no bell tower takes half its church's plan.
                if tower.area_m2 < 0.5 * structures[k].area_m2:
                    own[k].append(BellTower(tower.outline_m, tower.height_m))
                break
    return [s._replace(towers=tuple(own.get(i, ()))) for i, s in rest.items()]


def founded(
    structure: Structure,
    land: Ground,
    spot: Spot,
    radius_m: float,
    rng: np.random.Generator,
) -> Footprint:
    """A structure in world, on the ground under its corners; a pier's or a boat's deck
    over the sea.
    """
    outline = spot.world(structure.outline_m)
    height_m = float(rng.uniform(*_walls_m(structure)))
    if structure.kind == "boat":
        floor_m, foot_m = 0.0, -DRAFT_M
    elif structure.kind == "pier":
        floor_m = foot_m = DECK_M
    else:
        under_m = land.at(structure.outline_m)
        floor_m = max(float(np.median(under_m)), DECK_M)
        foot_m = min(float(under_m.min()), floor_m) - FOOTING_M
    sea_m = float(earth.sea_z_m(*outline.mean(axis=0), radius_m))
    return Footprint(
        outline,
        sea_m + floor_m,
        sea_m + foot_m,
        height_m,
        structure.kind,
        tuple(t._replace(outline_m=spot.world(t.outline_m)) for t in structure.towers),
        structure.look,
    )


def spaced(line_m: np.ndarray, apart_m: float) -> np.ndarray:
    """(M, 2): places along the line through `line_m` (N, 2), from its first corner to
    its last, evenly and as near `apart_m` apart as that leaves.
    """
    along_m = np.append(0.0, np.cumsum(np.linalg.norm(np.diff(line_m, axis=0), axis=1)))
    gaps = max(round(along_m[-1] / apart_m), 1)
    at_m = np.linspace(0.0, along_m[-1], gaps + 1)
    return np.column_stack([np.interp(at_m, along_m, axis) for axis in line_m.T])


def plot(
    p_chart: tuple[float, float], facing_rad: float, base_m: np.ndarray
) -> np.ndarray:
    """(4, 2): the smallest rectangle under a body that `stood` stands there."""
    return boxed(np.array(p_chart) + base_m @ _facing(facing_rad).T).plan()


def stood(
    p_chart: tuple[float, float],
    facing_rad: float,
    base_m: np.ndarray,
    land: Ground | None,
    spot: Spot,
    radius_m: float,
) -> np.ndarray:
    """(4, 4) pose in world of a body on the lowest ground under it, or on the sea.

    Args:
        p_chart: Where its origin goes.
        facing_rad: Where its +Y goes, clockwise from the chart's north.
        base_m: (N, 2) in its own frame, the points it stands on.
        land: The ground; None where it floats, as a quay's is dug out past its wall.
        spot: The chart's pose.
        radius_m: Earth's effective radius.
    """
    R_chart_body = _facing(facing_rad)
    foot_m = 0.0
    if land is not None:
        under_m = land.at(np.array(p_chart) + base_m @ R_chart_body.T)
        foot_m = max(under_m.min(), 0.0)
    east_m, north_m = spot.world(np.array(p_chart))
    up_m = earth.sea_z_m(east_m, north_m, radius_m) + foot_m
    T_world_body = np.eye(4)
    T_world_body[:2, :2] = spot.R_world_chart @ R_chart_body
    T_world_body[:3, 3] = east_m, north_m, up_m
    return T_world_body


def _built_up(chart: Chart, cells: np.ndarray) -> np.ndarray:
    """How much is built about each of the land's `cells` (N, 2), as the square root of
    its volume, so one large block does not take every view.
    """
    n = len(chart.land)
    volume = np.zeros((n, n), np.float32)
    for structure in chart.structures:
        if structure.kind in ("pier", "boat"):
            continue
        middle_m = structure.outline_m.mean(axis=0)
        x, y = np.floor((middle_m + chart.half_m) * n / (2 * chart.half_m)).astype(int)
        volume[x, y] += structure.area_m2 * np.mean(_walls_m(structure))
    reach = round(BUILT_REACH_M * n / (2 * chart.half_m)) | 1
    return np.sqrt(np.maximum(cv2.blur(volume, (reach, reach)), 0.0))[tuple(cells.T)]


def _facing(bearing_rad: float) -> np.ndarray:
    """(2, 2), a level body's right and ahead when it faces that way."""
    sin, cos = np.sin(bearing_rad), np.cos(bearing_rad)
    return np.array([[cos, sin], [-sin, cos]])


def spot(
    chart: Chart,
    range_m: float,
    bearing_rad: float,
    hulls: Sequence[tuple[float, np.ndarray]],
    rng: np.random.Generator,
) -> Spot | None:
    """A spot on the water, `range_m` off a drawn piece of shore with no other land
    before it, where every hull stays clear of land and piers; None where no draw finds
    one. A pier may cross the view, `OFFING_M` off or more.

    Args:
        chart: The coast.
        range_m: From the world's origin to the shore it faces.
        bearing_rad: Of that shore, clockwise from world +Y.
        hulls: Each one's radius, and its (east, north) in world in every frame, (F, 2).
        rng: Its draws.
    """
    cell_m = chart.cell_m
    inland = inland_m(chart.land, cell_m)
    corner_m = cell_m / 2 - chart.half_m
    blocks = built_on(chart.structures, len(inland), corner_m, cell_m) > 0
    blocked = inland_m(chart.land | blocks, cell_m)
    shore = np.argwhere(chart.land & (inland < 2 * cell_m))
    at_m = (shore + 0.5) * cell_m - chart.half_m
    clear = np.abs(at_m).max(axis=1) < chart.half_m - MARGIN_M
    shore, at_m = shore[clear], at_m[clear]
    built = _built_up(chart, shore)
    weight = np.full(len(shore), 1.0 / len(shore))
    if built.any():
        weight += BUILT_VIEWS / (1.0 - BUILT_VIEWS) * built / built.sum()
    aims = at_m[rng.choice(len(shore), SPOTS, p=weight / weight.sum())]
    ways = rng.uniform(0.0, 2 * np.pi, SPOTS)

    dry = ~chart.far.sea
    # A far cell is wider than a hull, so water counts from its cell's nearest corner:
    # test_no_hull_reaches_land_past_the_square.
    beyond = inland_m(dry, chart.far.cell_m)
    beyond[~dry] += np.sqrt(2) * chart.far.cell_m

    def off(inside: np.ndarray, p_chart: np.ndarray) -> np.ndarray:
        """How far inland (..., 2) lies: well inside the square by `inside`, near its
        edge and past it by whichever of that and the far cover puts land nearer.
        """
        past_m = np.abs(p_chart).max(axis=-1) - chart.half_m
        cell = np.floor((p_chart + chart.half_m) / cell_m).astype(int)
        near = inside[tuple(np.moveaxis(np.clip(cell, 0, len(inside) - 1), -1, 0))]
        near = np.where(past_m < 0.0, near, np.minimum(near, -past_m))
        far = np.floor((p_chart + chart.far.half_m) / chart.far.cell_m).astype(int)
        far = np.clip(far, 0, len(dry) - 1)
        nearer = np.maximum(near, beyond[far[..., 0], far[..., 1]])
        return np.where(past_m < -MARGIN_M, near, nearer)

    along_m = np.arange(0.0, range_m - 3 * cell_m, cell_m)
    for aim, way in zip(aims, ways.tolist(), strict=True):
        ahead = _facing(way)[:, 1]
        eye = aim - range_m * ahead
        if np.abs(eye).max() > chart.half_m or off(blocked, eye[None])[0] > -OFFING_M:
            continue
        if off(inland, eye + along_m[:, None] * ahead).max() > 0.0:
            continue
        R_chart_world = _facing(way - bearing_rad)
        if all(
            off(blocked, eye + p_world @ R_chart_world.T).max() < -radius_m
            for radius_m, p_world in hulls
        ):
            east, north = -eye @ R_chart_world
            return Spot((float(east), float(north)), R_chart_world.T)
    return None
