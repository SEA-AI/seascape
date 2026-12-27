"""Where a town meets the water: its quay walls, and what stands along them.

Everything here is in a chart's own frame, `chart`, its height over the sea.
"""

import math
from collections.abc import Callable, Sequence
from itertools import pairwise
from typing import Literal, NamedTuple

import cv2
import numpy as np

from seascape.physics.buildings import Faces, Part, Rgb, tidied
from seascape.physics.coasts import (
    CELL_M,
    PIER_M2,
    QUAY_M,
    Chart,
    Ground,
    Structure,
    built_on,
    inland_m,
)

type Build = Literal["stone", "concrete", "piling"]
type Free = Callable[[np.ndarray], bool]

# Judgement: how far a wall's line may leave the mapped shore's steps.
STRAIGHT_M = 3.0
# Judgement: the longest piece of a wall, the shortest run worth one, and the longest
# gap in a town that its wall runs on past.
PIECE_M, RUN_M, GAP_M = 8.0, 30.0, 60.0
# Judgement: how far down a wall goes under the sea, past any trough.
UNDER_M = 2.0
# Judgement: half a metre past a cell's diagonal, how near a wall the ground is dug, and
# paving to cover all of that: test_no_ground_shows_before_a_wall_or_through_its_paving.
DUG_M = math.sqrt(2) * CELL_M + 0.5
PAVED_M = 2 * DUG_M + 1.0
# Judgement: a wall is built anew where it turns this much, and at least this often.
TURN_RAD, STRETCH_M = 0.35, 160.0
# Judgement: a line that turns less holds a straight railing.
STRAIGHT_RAD = 0.02
# Judgement: old harbours are mostly stone. Granite, concrete and rusty steel.
BUILDS: dict[Build, tuple[float, Rgb]] = {
    "stone": (0.5, (0.33, 0.31, 0.27)),
    "concrete": (0.3, (0.38, 0.37, 0.34)),
    "piling": (0.2, (0.15, 0.085, 0.055)),
}
# Judgement: a block of stone, a concrete pour, and a sheet pile's width and depth.
BLOCK_M, POUR_M, PILE_M = (1.6, 0.55), (6.0, 1.4), (1.3, 0.4)
# Judgement: how much one block's shade differs from the next's.
MOTTLED: dict[Build, float] = {"stone": 0.22, "concrete": 0.08, "piling": 0.15}
# Judgement: the coping's height, and how far it stands out.
COPING_M, LIP_M = 0.35, 0.12
PAVING: Rgb = (0.21, 0.205, 0.19)
IRON: Rgb = (0.05, 0.045, 0.04)
TIMBER: Rgb = (0.075, 0.06, 0.045)
GALVANISED: Rgb = (0.3, 0.31, 0.31)
GLASS: Rgb = (0.03, 0.035, 0.04)
# Judgement: what cars and containers are painted.
CARS: tuple[Rgb, ...] = (
    (0.55, 0.55, 0.55),
    (0.3, 0.31, 0.32),
    (0.03, 0.03, 0.035),
    (0.05, 0.08, 0.2),
    (0.3, 0.03, 0.025),
)
CONTAINERS: tuple[Rgb, ...] = (
    (0.035, 0.065, 0.12),
    (0.16, 0.05, 0.03),
    (0.13, 0.05, 0.04),
    (0.24, 0.23, 0.21),
    (0.045, 0.085, 0.065),
)


class Run(NamedTuple):
    """A walled piece of shore.

    `edge_m` (N, 2) is its wall's line, with land on its left, and `back_m` (N, 2) where
    the paving behind each of its points ends.
    """

    edge_m: np.ndarray
    back_m: np.ndarray

    @property
    def long_m(self) -> float:
        """How long its wall is."""
        return float(np.hypot(*np.diff(self.edge_m, axis=0).T).sum())


def runs(chart: Chart, land: Ground) -> list[Run]:
    """Every shore a town has walled, and every pier wide enough to be a quay."""
    corner_m = chart.cell_m / 2 - chart.half_m
    inland = inland_m(chart.land, chart.cell_m)
    rings, _ = cv2.findContours(
        chart.land.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE
    )
    found = []
    for ring in rings:
        corners = cv2.approxPolyDP(ring, STRAIGHT_M / chart.cell_m, closed=True)[:, 0]
        if len(corners) < 3:
            continue
        # OpenCV keeps an outer ring's inside on one hand and a hole's on the other, so
        # one order serves both: test_land_lies_left_of_every_quay.
        line = _pieces(corners[:, ::-1] * chart.cell_m + corner_m)
        cells = np.round((line - land.x_m[0]) / CELL_M).astype(int)
        inner = np.abs(line).max(axis=1) < chart.half_m - 2 * CELL_M
        walled = land.town[tuple(cells.T)] & inner
        back = _back(line, inland, chart)
        found += [Run(line[at], back[at]) for at in _stretches(walled)]
    for structure in chart.structures:
        if is_quay(structure):
            ring = _pieces(tidied(structure.outline_m))
            ring = np.concatenate([ring, ring[:1]])
            found.append(Run(ring, np.broadcast_to(ring.mean(axis=0), ring.shape)))
    return [run for run in found if run.long_m > RUN_M]


def is_quay(structure: Structure) -> bool:
    """Whether a pier is wide enough to be walled and paved."""
    return structure.kind == "pier" and structure.area_m2 > PIER_M2


def _pieces(ring: np.ndarray) -> np.ndarray:
    """`ring`, (N, 2), with no side longer than `PIECE_M`."""
    sides = zip(ring, np.roll(ring, -1, 0), strict=True)
    return np.concatenate(
        [
            np.linspace(a, b, math.ceil(math.dist(a, b) / PIECE_M), endpoint=False)
            for a, b in sides
        ]
    )


def _stretches(walled: np.ndarray) -> list[np.ndarray]:
    """The runs of True round a ring, as indices, over gaps of `GAP_M` or less."""
    n = len(walled)
    if not walled.any():
        return []
    at = np.flatnonzero(walled)
    after = np.diff(np.append(at, at[0] + n))
    breaks = np.flatnonzero(after > max(1.0, GAP_M / PIECE_M))
    if not len(breaks):
        return [np.arange(n + 1) % n]
    found = []
    for i, first in enumerate(breaks):
        start = at[(first + 1) % len(at)]
        stop = at[breaks[(i + 1) % len(breaks)]]
        found.append(np.arange(start, start + (stop - start) % n + 1) % n)
    return found


def _back(line: np.ndarray, inland: np.ndarray, chart: Chart) -> np.ndarray:
    """Where the paving behind each point of a ring ends: `PAVED_M` inland, or the
    middle of land too narrow for that.
    """
    ahead = np.roll(line, -1, 0) - line
    ahead /= np.hypot(*ahead.T)[:, None]
    along = ahead + np.roll(ahead, 1, 0)
    along /= np.maximum(np.hypot(*along.T), 1e-6)[:, None]
    inward = np.c_[-along[:, 1], along[:, 0]]
    steps_m = np.arange(chart.cell_m, PAVED_M + chart.cell_m, chart.cell_m / 2)
    probes = line[:, None] + steps_m[:, None] * inward[:, None]
    cells = np.floor((probes + chart.half_m) / chart.cell_m).astype(int)
    cells = np.clip(cells, 0, len(inland) - 1)
    wet = inland[cells[..., 0], cells[..., 1]] < 0.0
    reach_m = np.where(wet.any(axis=1), steps_m[wet.argmax(axis=1)] / 2, PAVED_M)
    return line + np.minimum(reach_m, PAVED_M)[:, None] * inward


def laid(land: Ground, walls: Sequence[Run]) -> tuple[np.ndarray, Ground]:
    """`land` with quays: its heights dug out from under them, and what a building there
    stands on.
    """
    # Judgement: a quarter of the grid's step is fine enough to measure from.
    fine = 4
    n = len(land.x_m)
    drawn = np.ones(((n - 1) * fine + 1,) * 2, np.uint8)
    paved = np.zeros_like(drawn)
    for run in walls:
        at = np.concatenate([run.edge_m, run.back_m[::-1]])[:, ::-1]
        at = np.round((at - land.x_m[0]) * fine / CELL_M).astype(np.int32)
        cv2.polylines(drawn, [at[: len(run.edge_m)]], False, 0)
        cv2.fillPoly(paved, [at], 1)
    off_m = cv2.distanceTransform(drawn, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    near = off_m[::fine, ::fine] * CELL_M / fine < DUG_M
    dug = np.where(near, np.minimum(land.up_m, -UNDER_M), land.up_m)
    floor = near | (paved[::fine, ::fine] > 0)
    stood = np.where(floor, np.maximum(land.up_m, QUAY_M), land.up_m)
    built = land.built | floor
    return dug, land._replace(up_m=stood, built=built, wooded=land.wooded & ~floor)


def dressed(
    chart: Chart,
    walls: Sequence[Run],
    high_water_m: float,
    seen: Sequence[bool] | np.ndarray,
    rng: np.random.Generator,
) -> Faces:
    """Every wall, its paving, and, where `seen`, what hangs on it and stands by it.

    A wall's `Faces.bays` hold how far along it a corner is, and how far over
    `high_water_m`, where the tide leaves its mark.
    """
    faces = Faces()
    half_m = chart.half_m
    taken = built_on(
        [s for s in chart.structures if not is_quay(s)],
        len(chart.land),
        chart.cell_m / 2 - half_m,
        chart.cell_m,
    )

    def free(plan: np.ndarray) -> bool:
        cells = np.floor((plan + half_m) / chart.cell_m).astype(int)
        cells = np.clip(cells, 0, len(taken) - 1)
        return not taken[tuple(cells.T)].any()

    for run, whole, own in zip(walls, seen, rng.spawn(len(walls)), strict=True):
        # Judgement: no quay is newer than this.
        faces.worn = own.uniform(0.4, 1.0)
        for a, b, c, d in zip(
            run.edge_m, run.edge_m[1:], run.back_m[1:], run.back_m, strict=False
        ):
            paving = [(*p, QUAY_M + 0.05) for p in (a, b, c, d)]
            faces.add(paving, Part.DECK, PAVING)
        for end in ((run.back_m[0], run.edge_m[0]), (run.edge_m[-1], run.back_m[-1])):
            if math.dist(*end) > 1.0:
                _plain(faces, *end, 0.0, high_water_m)
        for stretch in _cut(run.edge_m, TURN_RAD, STRETCH_M):
            if whole:
                _wall(faces, stretch, high_water_m, own)
                _furnish(faces, stretch, free, own)
            else:
                for a, b in pairwise(stretch):
                    _plain(faces, a, b, 0.0, high_water_m)
    return faces


def _cut(edge: np.ndarray, turn_rad: float, long_m: float) -> list[np.ndarray]:
    """`edge` cut where it has turned that far since the last cut, or run that long."""
    ahead = np.diff(edge, axis=0)
    way = np.unwrap(np.arctan2(ahead[:, 1], ahead[:, 0]))
    cuts, run_m = [0], 0.0
    for i in range(1, len(ahead)):
        run_m += math.hypot(*ahead[i - 1])
        if abs(way[i] - way[cuts[-1]]) > turn_rad or run_m > long_m:
            cuts.append(i)
            run_m = 0.0
    return [edge[i : j + 1] for i, j in pairwise([*cuts, len(edge) - 1])]


def _plain(
    faces: Faces,
    a: np.ndarray,
    b: np.ndarray,
    from_m: float,
    high_water_m: float,
    rgb: Rgb = BUILDS["stone"][1],
    span: tuple[float, float] = (-UNDER_M, QUAY_M + 0.05),
) -> None:
    """One face of wall from `a` to `b`, `from_m` along it."""
    low, high = span
    to_m = from_m + math.dist(a, b)
    corners = [(*a, low), (*b, low), (*b, high), (*a, high)]
    up = low - high_water_m, high - high_water_m
    bays = [(from_m, up[0]), (to_m, up[0]), (to_m, up[1]), (from_m, up[1])]
    faces.add(corners, Part.QUAY, rgb, bays)


def _wall(
    faces: Faces, line: np.ndarray, high_water_m: float, rng: np.random.Generator
) -> None:
    """A wall of one build under its coping."""
    builds = list(BUILDS)
    build = builds[rng.choice(len(builds), p=[BUILDS[b][0] for b in builds])]
    rgb = np.array(BUILDS[build][1]) * rng.uniform(0.8, 1.15)
    top_m = QUAY_M - COPING_M
    from_m = 0.0
    for a, b in pairwise(line):
        long_m = math.dist(a, b)
        along = (b - a) / long_m
        out = np.array([along[1], -along[0]])
        lip = [a, b, b + out * LIP_M, a + out * LIP_M]
        lip = np.array([lip[3], lip[2], lip[1], lip[0]])
        coping = tuple(np.array(BUILDS["concrete"][1]) * rng.uniform(0.85, 1.15))
        faces.band((lip, top_m), (lip, QUAY_M + 0.06), Part.TRIM, coping)
        faces.add([(*p, QUAY_M + 0.06) for p in lip], Part.TRIM, coping)
        if build == "piling":
            _piling(faces, a, b, from_m, high_water_m, rgb, rng)
        else:
            wide_m, tall_m = BLOCK_M if build == "stone" else POUR_M
            courses = np.linspace(-0.6, top_m, round((top_m + 0.6) / tall_m) + 1)
            _plain(faces, a, b, from_m, high_water_m, tuple(rgb), (-UNDER_M, -0.6))
            for course, span in enumerate(pairwise(courses.tolist())):
                n = max(1, round(long_m / wide_m))
                cuts = (np.arange(n + 1) + 0.5 * (course % 2)).clip(0, n) / n
                for start, stop in pairwise(np.unique([0.0, *cuts, 1.0]).tolist()):
                    shade = 1.0 + MOTTLED[build] * rng.uniform(-1.0, 1.0)
                    ends = a + (b - a) * start, a + (b - a) * stop
                    at_m = from_m + start * long_m
                    _plain(faces, *ends, at_m, high_water_m, tuple(rgb * shade), span)
        from_m += long_m


def _piling(
    faces: Faces,
    a: np.ndarray,
    b: np.ndarray,
    from_m: float,
    high_water_m: float,
    rgb: np.ndarray,
    rng: np.random.Generator,
) -> None:
    """Sheet piles, which fold in and out along the wall."""
    wide_m, deep_m = PILE_M
    n = max(1, round(math.dist(a, b) / wide_m))
    along = (b - a) / n
    inward = np.array([-along[1], along[0]]) / np.hypot(*along) * deep_m
    span = (-UNDER_M, QUAY_M - COPING_M)
    for i in range(n):
        folds = [(0.0, 0.0), (0.4, 0.0), (0.5, 1.0), (0.9, 1.0), (1.0, 0.0)]
        line = [a + along * (i + u) + inward * v for u, v in folds]
        shade = tuple(rgb * (1.0 + MOTTLED["piling"] * rng.uniform(-1.0, 1.0)))
        for start, stop in pairwise(line):
            _plain(faces, start, stop, from_m + i * wide_m, high_water_m, shade, span)


class _Row(NamedTuple):
    """A straight piece of quay: its start, its unit vectors along it and inland, and
    its length.
    """

    start: np.ndarray
    along: np.ndarray
    inward: np.ndarray
    long_m: float

    def plan(self, at: float, set_m: float, long_m: float, deep_m: float) -> np.ndarray:
        """A rectangle (4, 2) about `at` along the row, from `set_m` inland on."""
        middle = self.start + self.along * at + self.inward * (set_m + deep_m / 2)
        u, v = self.along * long_m / 2, self.inward * deep_m / 2
        return middle + np.array([-u - v, u - v, u + v, -u + v])

    def every(
        self, step_m: float, rng: np.random.Generator, jitter: float = 0.0
    ) -> list[float]:
        """Places `step_m` apart along it."""
        at = np.arange(rng.uniform(0.2, 0.8) * step_m, self.long_m, step_m)
        return (at + rng.uniform(-jitter, jitter, len(at)) * step_m).tolist()


def _furnish(
    faces: Faces, line: np.ndarray, free: Free, rng: np.random.Generator
) -> None:
    """What hangs on a wall and stands along it: a working quay's fenders, bollards and
    containers, or a promenade's railings and cars.

    Judgement: every size and distance here is by hand, to what a harbour front has.
    """
    working, crowded = rng.random() < 0.45, rng.random() < 0.3
    fendered, railed, parked = rng.random(3) < (1.0 if working else 0.3, 0.7, 0.6)
    fender_m, bollard_m, lamp_m = rng.uniform((2.5, 10.0, 28.0), (6.0, 22.0, 50.0))
    tall_m, full = rng.uniform(5.5, 9.0), rng.uniform(0.15, 0.7)
    floor = QUAY_M + 0.05
    for row in map(_row, _cut(line, STRAIGHT_RAD, math.inf)):
        if row.long_m < 4.0:
            continue
        for at in row.every(40.0, rng):
            _ladder(faces, row, at)
        if fendered:
            _fenders(faces, row, fender_m, rng)
        for at in row.every(bollard_m, rng):
            faces.box(row.plan(at, 0.5, 0.4, 0.4), floor, floor + 0.5, IRON)
        lamps = [at for at in row.every(lamp_m, rng) if free(row.plan(at, 2, 1, 3))]
        for at in lamps:
            _lamp(faces, row, at, floor, tall_m)
        if working:
            _stacks(faces, row, floor, free, crowded, rng)
            continue
        if railed:
            _railing(faces, row, floor)
        if parked:
            _cars(faces, row, floor, free, full, rng)


def _row(line: np.ndarray) -> _Row:
    long_m = math.dist(line[0], line[-1])
    along = (line[-1] - line[0]) / max(long_m, 1e-6)
    return _Row(line[0], along, np.array([-along[1], along[0]]), long_m)


def _lamp(faces: Faces, row: _Row, at: float, floor: float, tall_m: float) -> None:
    top_m = floor + tall_m
    faces.box(row.plan(at, 2.9, 0.14, 0.14), floor, top_m, GALVANISED)
    faces.box(row.plan(at, 1.5, 0.3, 1.5), top_m, top_m + 0.14, GALVANISED)


def _fenders(faces: Faces, row: _Row, every_m: float, rng: np.random.Generator) -> None:
    for at in row.every(every_m, rng):
        plan = row.plan(at, -0.42, 0.32, 0.34)
        faces.box(plan, -1.0, QUAY_M - rng.uniform(0.1, 0.5), TIMBER)


def _ladder(faces: Faces, row: _Row, at: float) -> None:
    for side in (-0.24, 0.24):
        faces.box(row.plan(at + side, -0.2, 0.07, 0.1), -1.0, QUAY_M + 0.1, IRON)
    for rung in np.arange(-0.4, QUAY_M, 0.3).tolist():
        faces.box(row.plan(at, -0.17, 0.42, 0.05), rung, rung + 0.05, IRON)


def _railing(faces: Faces, row: _Row, floor: float) -> None:
    for up in (0.55, 1.08):
        plan = row.plan(row.long_m / 2, 0.3, row.long_m, 0.05)
        faces.box(plan, floor + up, floor + up + 0.05, GALVANISED)
    for at in np.linspace(0.05, row.long_m - 0.05, round(row.long_m / 2.0) + 1):
        faces.box(row.plan(at, 0.3, 0.06, 0.06), floor, floor + 1.1, GALVANISED)


def _stacks(
    faces: Faces,
    row: _Row,
    floor: float,
    free: Free,
    crowded: bool,
    rng: np.random.Generator,
) -> None:
    """Pallets of goods, and containers one or two high, many on a `crowded` quay."""
    for at in row.every(13.0, rng, 0.2):
        kind, set_m = rng.random(), rng.uniform(5.0, 9.0)
        if kind < (0.3 if crowded else 0.05) and free(row.plan(at, set_m, 6.1, 2.44)):
            for level in range(int(rng.integers(1, 3))):
                rgb = CONTAINERS[int(rng.integers(len(CONTAINERS)))]
                low = floor + 2.6 * level
                plan = row.plan(at, set_m, 6.1, 2.44)
                faces.box(plan, low, low + 2.55, rgb, cap=Part.ROOF)
        elif kind > 0.8 and free(row.plan(at, set_m, 3.0, 2.0)):
            size = rng.uniform((1.0, 1.0, 0.8), (3.0, 2.0, 2.0))
            plan = row.plan(at, set_m, size[0], size[1])
            grey = tuple(
                (rng.uniform(0.08, 0.4) * np.array([1.0, 0.95, 0.85])).tolist()
            )
            faces.box(plan, floor, floor + size[2], grey)


def _cars(
    faces: Faces,
    row: _Row,
    floor: float,
    free: Free,
    full: float,
    rng: np.random.Generator,
) -> None:
    """Cars in a share `full` of the row's places."""
    for at in row.every(2.9, rng, 0.03):
        if rng.random() < full and free(row.plan(at, 5.0, 2.2, 5.0)):
            _car(faces, row, at, floor, rng)


def _car(
    faces: Faces, row: _Row, at: float, floor: float, rng: np.random.Generator
) -> None:
    """Parked nose to the water: a body, and a dark cabin under its roof; or a van."""
    rgb = CARS[int(rng.integers(len(CARS)))]
    set_m = 5.0 + rng.uniform(0.0, 0.5)
    van = rng.random() < 0.15
    top_m = floor + (2.1 if van else 0.85)
    faces.box(row.plan(at, set_m, 1.75, 4.3), floor + 0.3, top_m, rgb, cap=Part.ROOF)
    faces.box(row.plan(at, set_m + 0.2, 1.7, 3.9), floor, floor + 0.3, IRON)
    if van:
        return
    faces.box(row.plan(at, set_m + 1.1, 1.5, 2.2), floor + 0.85, floor + 1.35, GLASS)
    roof = row.plan(at, set_m + 1.2, 1.45, 1.9)
    faces.box(roof, floor + 1.35, floor + 1.43, rgb, cap=Part.ROOF)
