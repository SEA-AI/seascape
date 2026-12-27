"""Where a town meets the water: its quay walls, and what stands along them.

Everything here is in a chart's own frame, `chart`, its height over the sea.
"""

import math
from collections.abc import Sequence
from itertools import pairwise
from typing import Literal, NamedTuple

import cv2
import numpy as np

from seascape.physics.buildings import Box, Faces, Part, Rgb, shade
from seascape.physics.coasts import (
    CELL_M,
    QUAY_M,
    Chart,
    Ground,
    built_on,
    inland_m,
    quayed,
    sampled,
)

type Build = Literal["stone", "concrete", "piling"]

# Judgement: how far a wall's line may leave the mapped shore's steps.
STRAIGHT_M = 3.0
# Judgement: the longest piece of a wall, the shortest run worth one, and the longest
# gap in a town that its wall runs on past.
PIECE_M, RUN_M, GAP_M = 8.0, 30.0, 60.0
# Judgement: how far down a wall goes under the sea, past any trough, and from where up
# its blocks show.
UNDER_M, LOW_M = 2.0, -0.6
# Judgement: paving clear of the ground under it, and a coping clear of the paving.
FLOOR_M = QUAY_M + 0.05
KERB_M = FLOOR_M + 0.01
# Judgement: half a metre past a cell's diagonal, how near a wall the ground is dug, and
# paving to cover all of that: test_no_ground_shows_before_a_wall_or_through_its_paving.
DUG_M = math.sqrt(2) * CELL_M + 0.5
PAVED_M = 2 * DUG_M + 1.0
# Judgement: the furthest anything standing on a quay reaches from its wall, or up:
# test_nothing_standing_reaches_past_what_a_view_is_checked_for.
REACH_M = 15.0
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
    (0.18, 0.025, 0.02),
)
CONTAINERS: tuple[Rgb, ...] = (
    (0.035, 0.065, 0.12),
    (0.1, 0.035, 0.025),
    (0.13, 0.05, 0.04),
    (0.24, 0.23, 0.21),
    (0.045, 0.085, 0.065),
)


class Make(NamedTuple):
    """A kind of car, along it from its nose: where its windows start and end at their
    foot and at the roof, and how high its body is at nose and tail. A `blind` one has
    a windscreen only. `share` of all cars are of it.
    """

    share: float
    long_m: float
    wide_m: float
    tall_m: float
    belt_m: tuple[float, float]
    windows_m: tuple[tuple[float, float], tuple[float, float]]
    blind: bool = False


# Judgement: a hatchback, a saloon, a tall estate and a van, and how common each is.
MAKES = (
    Make(0.4, 4.0, 1.75, 1.47, (0.74, 0.96), ((0.95, 3.88), (1.75, 3.4))),
    Make(0.2, 4.5, 1.8, 1.43, (0.72, 0.98), ((1.2, 4.05), (2.05, 3.25))),
    Make(0.28, 4.4, 1.84, 1.68, (0.86, 1.08), ((1.1, 4.3), (1.8, 3.95))),
    Make(0.12, 4.5, 1.85, 2.05, (0.92, 1.1), ((0.45, 4.42), (1.2, 4.38)), blind=True),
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

    @property
    def closed(self) -> bool:
        """Whether it goes all round."""
        return bool((self.edge_m[0] == self.edge_m[-1]).all())

    @property
    def paving_m(self) -> np.ndarray:
        """(M, 4, 2), the paving behind each piece of it. Neighbours may overlap."""
        edge, back = self.edge_m, self.back_m
        return np.stack([edge[:-1], edge[1:], back[1:], back[:-1]], axis=1)


def runs(chart: Chart, land: Ground) -> list[Run]:
    """Every shore a town has walled, its wide piers' included."""
    corner_m = chart.cell_m / 2 - chart.half_m
    dry = quayed(chart)
    inland = inland_m(dry, chart.cell_m)
    rings, _ = cv2.findContours(
        dry.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE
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
        found += [Run(line[at], back[at]) for at in _stretches(walled, line)]
    return [run for run in found if run.long_m > RUN_M]


def _pieces(ring: np.ndarray) -> np.ndarray:
    """`ring`, (N, 2), with no side longer than `PIECE_M`."""
    sides = zip(ring, np.roll(ring, -1, 0), strict=True)
    return np.concatenate(
        [
            np.linspace(a, b, math.ceil(math.dist(a, b) / PIECE_M), endpoint=False)
            for a, b in sides
        ]
    )


def _stretches(walled: np.ndarray, line: np.ndarray) -> list[np.ndarray]:
    """The runs of True round the ring `line`, as indices, over gaps of `GAP_M` or
    less.
    """
    n = len(walled)
    if not walled.any():
        return []
    at = np.flatnonzero(walled)
    sides_m = np.hypot(*(np.roll(line, -1, 0) - line).T)
    along_m = np.cumsum(np.r_[0.0, sides_m])
    after_m = np.diff(np.append(along_m[at], along_m[-1] + along_m[at[0]]))
    breaks = np.flatnonzero(after_m > GAP_M)
    if not len(breaks):
        return [np.arange(n + 1) % n]
    found = []
    for i, first in enumerate(breaks):
        start = at[(first + 1) % len(at)]
        stop = at[breaks[(i + 1) % len(breaks)]]
        found.append(np.arange(start, start + (stop - start) % n + 1) % n)
    return found


def _back(line: np.ndarray, inland: np.ndarray, chart: Chart) -> np.ndarray:
    """Where the paving behind each point of a ring ends: `PAVED_M` inland, or just past
    the middle of land too narrow for that.
    """
    ahead = np.roll(line, -1, 0) - line
    ahead /= np.hypot(*ahead.T)[:, None]
    along = ahead + np.roll(ahead, 1, 0)
    along /= np.maximum(np.hypot(*along.T), 1e-6)[:, None]
    inward = np.c_[-along[:, 1], along[:, 0]]
    steps_m = np.arange(chart.cell_m, PAVED_M + chart.cell_m, chart.cell_m / 2)
    probes = line[:, None] + steps_m[:, None] * inward[:, None]
    wet = sampled(inland, chart.half_m, probes, cv2.INTER_NEAREST) < 0.0
    # Judgement: a tenth past the middle meets the paving from the other side.
    middle_m = 0.6 * steps_m[wet.argmax(axis=1)]
    reach_m = np.where(wet.any(axis=1), np.minimum(middle_m, PAVED_M), PAVED_M)
    return line + reach_m[:, None] * inward


def laid(land: Ground, walls: Sequence[Run]) -> tuple[np.ndarray, Ground]:
    """`land` with quays: its heights dug out from under them, and what a building there
    stands on.
    """
    # Judgement: a quarter of the grid's step is fine enough to measure from.
    fine = 4
    n = len(land.x_m)
    walled = np.ones(((n - 1) * fine + 1,) * 2, np.uint8)
    ended, paved = np.ones_like(walled), np.zeros_like(walled)
    for run in walls:
        edge, back = (
            np.round((line[:, ::-1] - land.x_m[0]) * fine / CELL_M).astype(np.int32)
            for line in run
        )
        cv2.polylines(walled, [edge], False, 0)
        cv2.fillPoly(paved, [np.concatenate([edge, back[::-1]])], 1)
        if not run.closed:
            ends = np.stack([edge, back], axis=1)[[0, -1]]
            cv2.polylines(ended, list(ends), False, 0)

    def within(line: np.ndarray, reach_m: float) -> np.ndarray:
        off = cv2.distanceTransform(line, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        return off[::fine, ::fine] * CELL_M / fine < reach_m

    # No paving would hide a hole past a run's end:
    # test_no_hole_shows_beside_a_quay_s_paving.
    near = within(walled, DUG_M) & ~within(ended, DUG_M)
    dug = np.where(near, np.minimum(land.up_m, -UNDER_M), land.up_m)
    floor = near | (paved[::fine, ::fine] > 0)
    stood = np.where(floor, np.maximum(dug, QUAY_M), land.up_m)
    built = land.built | floor
    return dug, land._replace(up_m=stood, built=built, wooded=land.wooded & ~floor)


def _taken(chart: Chart) -> np.ndarray:
    """1 in the chart's cells where nothing can be set down: water and buildings."""
    corner_m = chart.cell_m / 2 - chart.half_m
    built = [structure for structure in chart.structures if not structure.quay]
    taken = built_on(built, len(chart.land), corner_m, chart.cell_m)
    taken[~quayed(chart)] = 1
    return taken


class _Lot(NamedTuple):
    """What a quay has room for: its chart's `taken` cells, and the rectangles, (4, 2),
    `placed` on it.
    """

    taken: np.ndarray
    half_m: float
    placed: list[np.ndarray]

    def claim(self, plan: np.ndarray) -> bool:
        """Take the rectangle `plan`, (4, 2), if nothing stands there yet."""
        a, b, _, d = plan
        u, v = np.meshgrid(np.linspace(0.0, 1.0, 5), np.linspace(0.0, 1.0, 5))
        within = a + u[..., None] * (b - a) + v[..., None] * (d - a)
        if sampled(self.taken, self.half_m, within, cv2.INTER_NEAREST).any():
            return False
        ring = plan.astype(np.float32)
        low, high = ring.min(axis=0), ring.max(axis=0)
        near = [
            p for p in self.placed if (p.min(0) < high).all() and (p.max(0) > low).all()
        ]
        if any(cv2.intersectConvexConvex(ring, other)[0] > 0.0 for other in near):
            return False
        self.placed.append(ring)
        return True


def dressed(
    chart: Chart,
    walls: Sequence[Run],
    high_water_m: float,
    seen: Sequence[bool] | np.ndarray,
    rng: np.random.Generator,
    kept: Sequence[np.ndarray] = (),
) -> Faces:
    """Every wall and, where `seen`, what hangs on it and stands by it, clear of the
    rectangles `kept`, each (4, 2); `Run.paving_m` is still to lay.
    """
    faces = Faces()
    taken = _taken(chart)
    for run, whole, own in zip(walls, seen, rng.spawn(len(walls)), strict=True):
        lot = _Lot(taken, chart.half_m, [plan.astype(np.float32) for plan in kept])
        # Judgement: no quay is newer than this.
        faces.worn = own.uniform(0.4, 1.0)
        if not run.closed:
            _plain(faces, run.back_m[0], run.edge_m[0])
            _plain(faces, run.edge_m[-1], run.back_m[-1])
        for stretch in _cut(run.edge_m, TURN_RAD, STRETCH_M):
            if whole:
                _wall(faces, stretch, own)
                _furnish(faces, stretch, lot, own)
            else:
                for a, b in pairwise(stretch):
                    _plain(faces, a, b)
    faces.bays = [
        (u, corner[2] - high_water_m, under_m)
        for (u, _, under_m), corner in zip(faces.bays, faces.corners, strict=True)
    ]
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
    rgb: Rgb = BUILDS["stone"][1],
    span: tuple[float, float] = (-UNDER_M, FLOOR_M),
) -> None:
    """One face of wall from `a` to `b`."""
    low, high = span
    faces.add([(*a, low), (*b, low), (*b, high), (*a, high)], Part.QUAY, rgb)


def _wall(faces: Faces, line: np.ndarray, rng: np.random.Generator) -> None:
    """A wall of one build under its coping."""
    builds = list(BUILDS)
    build = builds[rng.choice(len(builds), p=[BUILDS[b][0] for b in builds])]
    rgb = shade(BUILDS[build][1], rng.uniform(0.8, 1.15))
    top_m = QUAY_M - COPING_M
    for a, b in pairwise(line):
        long_m = math.dist(a, b)
        along = (b - a) / long_m
        out = np.array([along[1], -along[0]]) * LIP_M
        lip = np.array([a + out, b + out, b, a])
        coping = shade(BUILDS["concrete"][1], rng.uniform(0.85, 1.15))
        faces.box(lip, top_m, KERB_M, coping)
        if build == "piling":
            _piling(faces, a, b, rgb, rng)
            continue
        wide_m, tall_m = BLOCK_M if build == "stone" else POUR_M
        courses = np.linspace(LOW_M, top_m, round((top_m - LOW_M) / tall_m) + 1)
        _plain(faces, a, b, rgb, (-UNDER_M, LOW_M))
        for course, span in enumerate(pairwise(courses.tolist())):
            n = max(1, round(long_m / wide_m))
            cuts = (np.arange(n + 1) + 0.5 * (course % 2)).clip(0, n) / n
            for start, stop in pairwise(np.unique([0.0, *cuts, 1.0]).tolist()):
                ends = a + (b - a) * start, a + (b - a) * stop
                _plain(faces, *ends, _mottled(rgb, build, rng), span)


def _mottled(rgb: Rgb, build: Build, rng: np.random.Generator) -> Rgb:
    return shade(rgb, 1.0 + MOTTLED[build] * rng.uniform(-1.0, 1.0))


def _piling(
    faces: Faces, a: np.ndarray, b: np.ndarray, rgb: Rgb, rng: np.random.Generator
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
        own = _mottled(rgb, "piling", rng)
        for start, stop in pairwise(line):
            _plain(faces, start, stop, own, span)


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
        return Box(middle, self.along, self.inward, long_m, deep_m).plan()

    def every(
        self, step_m: float, rng: np.random.Generator, jitter: float = 0.0
    ) -> list[float]:
        """Places `step_m` apart along it."""
        at = np.arange(rng.uniform(0.2, 0.8) * step_m, self.long_m, step_m)
        return (at + rng.uniform(-jitter, jitter, len(at)) * step_m).tolist()


def _furnish(
    faces: Faces, line: np.ndarray, lot: _Lot, rng: np.random.Generator
) -> None:
    """What hangs on a wall and stands along it: a working quay's fenders, bollards and
    containers, or a promenade's railings and cars.

    Judgement: every size and distance here is by hand, to what a harbour front has.
    """
    working, crowded = rng.random() < 0.45, rng.random() < 0.3
    fendered, railed, parked = rng.random(3) < (1.0 if working else 0.3, 0.7, 0.6)
    fender_m, bollard_m, lamp_m = rng.uniform((2.5, 10.0, 28.0), (6.0, 22.0, 50.0))
    tall_m, full = rng.uniform(5.5, 9.0), rng.uniform(0.15, 0.7)
    for row in map(_row, _cut(line, STRAIGHT_RAD, math.inf)):
        if row.long_m < 4.0:
            continue
        for at in row.every(40.0, rng):
            _ladder(faces, row, at)
        if fendered:
            _fenders(faces, row, fender_m, rng)
        for at in row.every(bollard_m, rng):
            faces.box(row.plan(at, 0.5, 0.4, 0.4), FLOOR_M, FLOOR_M + 0.5, IRON)
        lamps = [
            at for at in row.every(lamp_m, rng) if lot.claim(row.plan(at, 2, 1, 3))
        ]
        for at in lamps:
            _lamp(faces, row, at, tall_m)
        if working:
            _stacks(faces, row, lot, crowded, rng)
            continue
        if railed:
            _railing(faces, row)
        if parked:
            _cars(faces, row, lot, full, rng)


def _row(line: np.ndarray) -> _Row:
    long_m = math.dist(line[0], line[-1])
    along = (line[-1] - line[0]) / max(long_m, 1e-6)
    return _Row(line[0], along, np.array([-along[1], along[0]]), long_m)


def _lamp(faces: Faces, row: _Row, at: float, tall_m: float) -> None:
    top_m = FLOOR_M + tall_m
    faces.box(row.plan(at, 2.9, 0.14, 0.14), FLOOR_M, top_m, GALVANISED)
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


def _railing(faces: Faces, row: _Row) -> None:
    for up in (0.55, 1.08):
        plan = row.plan(row.long_m / 2, 0.3, row.long_m, 0.05)
        faces.box(plan, FLOOR_M + up, FLOOR_M + up + 0.05, GALVANISED)
    for at in np.linspace(0.05, row.long_m - 0.05, round(row.long_m / 2.0) + 1):
        faces.box(row.plan(at, 0.3, 0.06, 0.06), FLOOR_M, FLOOR_M + 1.1, GALVANISED)


def _stacks(
    faces: Faces,
    row: _Row,
    lot: _Lot,
    crowded: bool,
    rng: np.random.Generator,
) -> None:
    """Pallets of goods, and containers one or two high, many on a `crowded` quay."""
    for at in row.every(13.0, rng, 0.2):
        kind, set_m = rng.random(), rng.uniform(5.0, 9.0)
        if kind < (0.3 if crowded else 0.05) and lot.claim(
            row.plan(at, set_m, 6.1, 2.44)
        ):
            for level in range(int(rng.integers(1, 3))):
                rgb = CONTAINERS[int(rng.integers(len(CONTAINERS)))]
                low = FLOOR_M + 2.6 * level
                plan = row.plan(at, set_m, 6.1, 2.44)
                faces.box(plan, low, low + 2.55, rgb, cap=Part.DECK)
        elif kind > 0.8 and lot.claim(row.plan(at, set_m, 3.0, 2.0)):
            size = rng.uniform((1.0, 1.0, 0.8), (3.0, 2.0, 2.0))
            plan = row.plan(at, set_m, size[0], size[1])
            grey = tuple(
                (rng.uniform(0.08, 0.4) * np.array([1.0, 0.95, 0.85])).tolist()
            )
            faces.box(plan, FLOOR_M, FLOOR_M + size[2], grey)


def _cars(
    faces: Faces,
    row: _Row,
    lot: _Lot,
    full: float,
    rng: np.random.Generator,
) -> None:
    """Cars in a share `full` of the row's places."""
    for at in row.every(2.9, rng, 0.03):
        if rng.random() < full and lot.claim(row.plan(at, 5.0, 2.2, 5.0)):
            _car(faces, row, at, rng)


def _car(faces: Faces, row: _Row, at: float, rng: np.random.Generator) -> None:
    """Parked nose or tail to the water: a body that rises to the tail, windows that
    lean in under a roof, and dark wheels.
    """
    shares = [make.share for make in MAKES]
    make = MAKES[int(rng.choice(len(MAKES), p=shares))]
    rgb = CARS[int(rng.integers(len(CARS)))]
    half = 0.5 * make.wide_m
    lot = row.plan(at, 5.0 + rng.uniform(0.0, 0.5), make.wide_m, make.long_m)
    nose, tail = lot[:2].mean(axis=0), lot[2:].mean(axis=0)
    if rng.random() < 0.5:
        nose, tail = tail, nose
    back = (tail - nose) / make.long_m
    side = np.array([back[1], -back[0]])

    def ring(
        ends_m: tuple[float, float], half_m: float, up_m: tuple[float, float]
    ) -> np.ndarray:
        """(4, 3), anticlockwise from the nose, at its heights there and at the tail."""
        spots = ((0, 1), (0, -1), (1, -1), (1, 1))
        return np.array(
            [
                (*(nose + back * ends_m[i] - side * half_m * j), FLOOR_M + up_m[i])
                for i, j in spots
            ]
        )

    # Judgement: a car is washed now and then, however shabby its quay.
    aged, faces.worn = faces.worn, rng.spawn(1)[0].uniform(0.1, 0.6)
    whole = (0.0, make.long_m)
    foot = ring(whole, half, (0.28, 0.28))
    waist = ring(whole, half, (make.belt_m[0] - 0.16, make.belt_m[1] - 0.16))
    belt = ring((0.1, make.long_m - 0.1), half - 0.05, make.belt_m)
    under = ring((0.15, make.long_m - 0.15), half - 0.1, (0.0, 0.0))
    low_m, high_m = make.windows_m
    # Level, as a sloped foot would twist the panes:
    # test_every_face_of_a_car_is_flat_and_looks_outward.
    foot_m = float(np.interp(low_m[0], whole, make.belt_m))
    sill = ring(low_m, half - 0.09, (foot_m, foot_m))
    roof = ring(high_m, half - 0.24, (make.tall_m, make.tall_m))
    panes = (rgb if make.blind else GLASS,) * 3
    for lower, upper, sides in (
        (under, foot, (IRON,) * 4),
        (foot, waist, (rgb,) * 4),
        (waist, belt, (rgb,) * 4),
        (sill, roof, (GLASS, *panes)),
    ):
        for k, colour in enumerate(sides):
            j = (k + 1) % 4
            faces.add([lower[k], lower[j], upper[j], upper[k]], Part.TRIM, colour)
    for top in (belt, roof):
        faces.add(list(top), Part.DECK, rgb)
    turn = np.linspace(0.0, 2 * math.pi, 8, endpoint=False)
    for axle_m in (0.19 * make.long_m, 0.81 * make.long_m):
        for out in (-1, 1):
            hub = nose + back * axle_m + side * out * (half + 0.01)
            rim = [
                (
                    *(hub + back * 0.33 * math.cos(a)),
                    FLOOR_M + 0.33 + 0.33 * math.sin(a),
                )
                for a in turn
            ]
            faces.add(rim[::out], Part.TRIM, IRON)
    faces.worn = aged
