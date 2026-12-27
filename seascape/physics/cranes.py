"""The shape of a harbour's cranes: a mobile harbour crane and a boat hoist."""

import math
from collections.abc import Sequence
from itertools import pairwise
from typing import Literal, NamedTuple, assert_never

import numpy as np

from seascape.physics.buildings import GLAZED, SPAR_SIDES, Faces, Part, Rgb, shade, spar

type CraneName = Literal["mobile", "hoist"]

# Judgement: linear RGB of a crane's paint, steel, ropes, hook and tyres, by the look of
# photographs.
HOUSES: tuple[Rgb, ...] = (
    (0.62, 0.3, 0.02),
    (0.55, 0.13, 0.02),
    (0.6, 0.59, 0.56),
    (0.05, 0.12, 0.3),
)
STEELS: tuple[Rgb, ...] = ((0.3, 0.31, 0.32), (0.42, 0.42, 0.41), (0.09, 0.095, 0.1))
HOISTS: tuple[Rgb, ...] = (
    (0.02, 0.09, 0.3),
    (0.03, 0.13, 0.42),
    (0.015, 0.06, 0.2),
    (0.5, 0.5, 0.48),
)
DARK: Rgb = (0.045, 0.047, 0.05)
ROPE: Rgb = (0.05, 0.048, 0.045)
HOOK: Rgb = (0.4, 0.02, 0.025)
TYRE: Rgb = (0.022, 0.021, 0.02)
WEBBING: Rgb = (0.1, 0.1, 0.09)
# Judgement: how shabby, 0 to 1: salt and work, and new paint now and then.
WORN = (0.4, 0.8)
# Judgement: a rope's thickness, thicker than one as it stands for several.
ROPE_M = 0.06

# The mobile crane is a Liebherr LHM 420. Its props' spacing, its boom's foot, its
# driver's eyes, its tower and its outreach:
# https://assets-cdn.liebherr.com/assets/api/81a4c123-3d63-4141-8acc-ad219b7fab32/Original.
# Its undercarriage, axle sets and pads:
# https://www.manualsdir.com/manuals/520613/liebherr-lhm-420.html?page=7.
PROPS_M, PAD_M = 12.5, (5.5, 1.8)
FULCRUM_M, EYES_M, TOWER_M = 17.8, 24.0, 32.8
OUTREACH_M = (10.5, 48.0)
CHASSIS_M, AXLES = (20.0, 6.0), 14
# Judgement: a wheel's height and width.
WHEEL_M = (1.2, 0.4)
# Judgement: scaled off the brochure's drawing. Pairs are (forward of the axis it turns
# about, up).
BOOM_FOOT_M, BOOM_M = (1.9, FULCRUM_M), 49.0
FRAME_M = (-5.5, 16.3)
TOWER_FOOT_M, TOWER_HEAD_M = (1.5, 5.3), (0.8, 30.5)
SHEAVES_M = (2.0, 32.0)
# Judgement: its deck, its roof and the tower's two platforms, off the same drawing.
DECK_M, ROOF_M = 5.2, 7.9
PLATFORMS_M = (FULCRUM_M - 1.2, 29.6)
# Judgement: how far past the boom's tip its hook hangs, clear of the wheels there.
HOOK_AHEAD_M = 0.6
# Judgement: (share of the boom's length, width, depth) and its lattice's bays, off the
# same drawing.
BOOM_SECTIONS = ((0.0, 2.6, 0.5), (0.17, 2.4, 2.5), (0.78, 2.0, 2.0), (1.0, 1.0, 0.7))
BOOM_BAYS = 18

# The hoist is a Marine Travelift 35 BFMII: its track and base between its wheels'
# middles, how high it is and clears, its tyres, in inches, and its slings:
# https://freecranespecs.com/Marine-Travelift-35-BFMII(1).pdf.
HOIST_TRACK_M, HOIST_BASE_M = 5.79, 5.64
HOIST_CLEAR_M, HOIST_TALL_M = 5.49, 6.10
HOIST_WIDE_M = 6.76
TYRE_M = (44.5 * 0.0254, 16.5 * 0.0254)
SLING_M = 7.92
# Judgement: measured in the drawing, along its top beams from the middle of the axles.
BEAM_ENDS_M = (-3.7, 4.4)


def grown(crane: CraneName, rng: np.random.Generator) -> Faces:
    """`crane` on level ground about the origin, its front to +Y. `rng` draws its paint
    and wear, and a `mobile` one's boom and hook.
    """
    faces = Faces(worn=rng.uniform(*WORN))
    match crane:
        case "mobile":
            _mobile(faces, rng)
        case "hoist":
            _hoist(faces, rng)
        case _:
            assert_never(crane)
    return faces


class _Turned(NamedTuple):
    """Draws what turns with a crane: `R_crane_upper` takes its right, ahead and up to
    the crane's.
    """

    faces: Faces
    R_crane_upper: np.ndarray

    def at(self, right_m: float, ahead_m: float, up_m: float) -> np.ndarray:
        return self.R_crane_upper @ np.array([right_m, ahead_m, up_m])

    def bar(
        self, a: np.ndarray, b: np.ndarray, wide_m: float, rgb: Rgb, sides: int = 6
    ) -> None:
        spar(self.faces, a, b, wide_m, wide_m, rgb, sides)

    def rope(self, a: np.ndarray, b: np.ndarray) -> None:
        """A rope, greased against rust."""
        aged, self.faces.worn = self.faces.worn, 0.0
        self.bar(a, b, ROPE_M, ROPE, 4)
        self.faces.worn = aged

    def box(
        self,
        right_m: tuple[float, float],
        ahead_m: tuple[float, float],
        up_m: tuple[float, float],
        rgb: Rgb,
    ) -> None:
        (x0, x1), (y0, y1) = sorted(right_m), ahead_m
        plan = np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
        plan = plan @ self.R_crane_upper[:2, :2].T
        self.faces.band((plan, up_m[0]), (plan, up_m[1]), Part.IRON, rgb)
        self.faces.add([(*p, up_m[1]) for p in plan], Part.IRON, rgb)
        self.faces.add([(*p, up_m[0]) for p in plan[::-1]], Part.IRON, rgb)

    def pane(self, corners: Sequence[np.ndarray]) -> None:
        """Glass in a dark frame."""
        bays = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
        self.faces.add(
            [p.tolist() for p in corners], Part.WALL, STEELS[1], bays, GLAZED
        )

    def rail(self, ends: list[np.ndarray]) -> None:
        """A hand rail through `ends`, a post at each."""
        for up_m in (0.55, 1.1):
            for a, b in pairwise(ends):
                self.bar(a + _up(up_m), b + _up(up_m), 0.05, STEELS[0], 4)
        for foot in ends:
            self.bar(foot, foot + _up(1.1), 0.05, STEELS[0], 4)


def _up(up_m: float) -> np.ndarray:
    return np.array([0.0, 0.0, up_m])


def _wheel(
    faces: Faces, middle: np.ndarray, axle: np.ndarray, size_m: tuple[float, float]
) -> None:
    """A tyre about `middle`, its (diameter, width) `size_m`, on the unit `axle`."""
    tall_m, wide_m = size_m
    half = axle * wide_m / 2
    spar(
        faces, middle - half, middle + half, tall_m, tall_m, TYRE, SPAR_SIDES, Part.TRIM
    )
    hub = axle * (wide_m / 2 + 0.03)
    spar(
        faces, middle - hub, middle + hub, tall_m / 2, tall_m / 2, STEELS[0], SPAR_SIDES
    )


def _mobile(faces: Faces, rng: np.random.Generator) -> None:
    """After the maker's drawing. Judgement: what no constant above names is by eye."""
    # Judgement: a boom swings no further than this from square to the quay.
    turn_rad = rng.uniform(-1.3, 1.3)
    sin, cos = math.sin(turn_rad), math.cos(turn_rad)
    upper = _Turned(faces, np.array([[cos, -sin, 0], [sin, cos, 0], [0, 0, 1.0]]))
    house = HOUSES[int(rng.integers(len(HOUSES)))]
    steel = STEELS[int(rng.integers(len(STEELS)))]
    _undercarriage(_Turned(faces, np.eye(3)))
    _house(upper, house)
    _tower(upper, steel)
    _boom(upper, steel, rng)


def _undercarriage(rig: _Turned) -> None:
    """Rows of wheels under a frame, and four props on their pads."""
    long_m, wide_m = CHASSIS_M
    rig.box((-long_m / 2 + 0.3, long_m / 2 - 0.3), (-1.3, 1.3), (1.5, 2.7), DARK)
    axles_m = np.linspace(-long_m / 2 + 0.6, long_m / 2 - 0.6, AXLES // 2)
    for x_m in axles_m.tolist():
        beam = (x_m - 0.16, x_m + 0.16)
        for side in (-1.0, 1.0):
            y_m = side * (wide_m / 2 - 0.75)
            rig.box((x_m - 0.2, x_m + 0.2), (y_m - 0.2, y_m + 0.2), (0.6, 1.7), DARK)
            for off_m in (-0.45, 0.45):
                at = np.array([x_m, y_m + off_m, 0.6])
                _wheel(rig.faces, at, np.array([0.0, 1.0, 0.0]), WHEEL_M)
        rig.box(beam, (-wide_m / 2 + 0.7, -1.2), (1.55, 1.8), DARK)
        rig.box(beam, (1.2, wide_m / 2 - 0.7), (1.55, 1.8), DARK)
    pad_x, pad_y = PAD_M
    for x in (-1.0, 1.0):
        for y in (-1.0, 1.0):
            foot = np.array([x, y, 0.0]) * PROPS_M / 2
            _arm(rig.faces, foot)
            rig.bar(foot + _up(0.3), foot + _up(2.9), 0.45, STEELS[0], SPAR_SIDES)
            across = foot[0] - pad_x / 2, foot[0] + pad_x / 2
            along = foot[1] - pad_y / 2, foot[1] + pad_y / 2
            # Judgement: a crane that moves on carries no moss on its pads.
            aged, rig.faces.worn = rig.faces.worn, 0.0
            rig.box(across, along, (0.0, 0.3), STEELS[0])
            rig.faces.worn = aged


def _arm(faces: Faces, foot: np.ndarray) -> None:
    """A box beam from under the crane's middle out to a prop, thinner toward it."""
    out = foot / np.linalg.norm(foot)
    side = np.array([-out[1], out[0], 0.0]) * 0.45
    inner, outer = 1.2 * out, foot + 0.4 * out
    up = np.array([0.0, 0.0, 1.0])
    low = [inner - side + 1.5 * up, outer - side + 2.2 * up]
    low += [outer + side + 2.2 * up, inner + side + 1.5 * up]
    high = [inner - side + 3.3 * up, outer - side + 2.9 * up]
    high += [outer + side + 2.9 * up, inner + side + 3.3 * up]
    for i in range(4):
        k = (i + 1) % 4
        faces.add([low[i], low[k], high[k], high[i]], Part.IRON, DARK)
    faces.add(high, Part.IRON, DARK)
    faces.add(low[::-1], Part.IRON, DARK)


def _house(rig: _Turned, house: Rgb) -> None:
    """The machinery that turns, its counterweight aft and rails round its roof."""
    spar(rig.faces, rig.at(0, 0, 2.7), rig.at(0, 0, 4.0), 3.4, 3.4, DARK, SPAR_SIDES)
    rig.box((-2.6, 2.6), (-6.4, 3.2), (4.0, DECK_M), DARK)
    rig.box((-2.4, 2.4), (-5.4, 0.2), (DECK_M, ROOF_M), house)
    rig.box((-2.45, 2.45), (-5.45, 0.25), (7.5, 7.7), DARK)
    rig.box((-2.65, 2.65), (-6.5, -5.5), (4.4, 9.2), DARK)
    rig.box((-1.9, -0.2), (-4.6, -2.2), (ROOF_M, 9.5), STEELS[1])
    rig.box((0.5, 1.6), (-3.6, -2.4), (ROOF_M, 8.8), STEELS[0])
    spar(rig.faces, rig.at(1.6, -4.4, ROOF_M), rig.at(1.6, -4.4, 10.4), 0.4, 0.4, DARK)
    for side in (-1.0, 1.0):
        for y_m in (-4.6, -3.4, -2.2):
            across = (side * 2.4, side * 2.44)
            rig.box(across, (y_m, y_m + 0.9), (5.6, 7.1), DARK)
    corners = [(-2.4, 0.2), (-2.4, -2.6), (-2.4, -5.4), (2.4, -5.4), (2.4, -2.6)]
    rig.rail([rig.at(x, y, ROOF_M) for x, y in [*corners, (2.4, 0.2)]])
    deck = [(-2.6, 0.4), (-2.6, 3.2), (0.0, 3.2), (2.6, 3.2), (2.6, 0.4)]
    rig.rail([rig.at(x, y, DECK_M) for x, y in deck])


def _sheave(rig: _Turned, side: float) -> np.ndarray:
    """The middle of a wheel the boom's ropes run over, at the tower's head."""
    return rig.at(side * 0.3, *SHEAVES_M)


def _tower(rig: _Turned, steel: Rgb) -> None:
    """The tower, the frame that stays it, its platforms and stair, and the cab."""
    foot, head = rig.at(0, *TOWER_FOOT_M), rig.at(0, *TOWER_HEAD_M)
    spar(rig.faces, foot, head, 2.0, 1.5, steel, SPAR_SIDES)
    for side in (-1.0, 1.0):
        aft, up_m = FRAME_M
        elbow = rig.at(side * 1.7, aft, up_m)
        rig.bar(rig.at(side * 1.7, aft, 9.2), elbow, 0.28, steel, SPAR_SIDES)
        rig.bar(elbow, rig.at(side * 0.6, 0.6, TOWER_HEAD_M[1] - 0.6), 0.3, steel)
        rig.bar(elbow, rig.at(side * 0.7, 1.1, up_m), 0.22, steel)
        cheek = (side * 0.55, side * 0.75)
        rig.box(cheek, (-0.1, 2.6), (30.0, 32.3), steel)
        axis = rig.at(side, 0, 0)
        sheave = _sheave(rig, side)
        half = axis * 0.12
        spar(rig.faces, sheave - half, sheave + half, 1.5, 1.5, STEELS[0], SPAR_SIDES)
    aft, up_m = FRAME_M
    rig.bar(rig.at(-1.7, aft, up_m), rig.at(1.7, aft, up_m), 0.2, steel)
    rig.bar(rig.at(0, 1.6, TOWER_HEAD_M[1]), rig.at(0, 1.6, TOWER_M), 0.12, steel)
    for up_m, reach_m in zip(PLATFORMS_M, (2.0, 1.6), strict=True):
        rig.box((-reach_m, reach_m), (-1.0, 0.2), (up_m - 0.1, up_m), STEELS[0])
        ring = [(-reach_m, 0.2), (-reach_m, -1.0), (reach_m, -1.0), (reach_m, 0.2)]
        rig.rail([rig.at(x, y, up_m) for x, y in ring])
    for side in (-1.0, 1.0):
        lug = (side * 0.9, side * 1.35)
        rig.box(lug, (0.9, 2.3), (FULCRUM_M - 0.7, FULCRUM_M + 0.7), steel)
    _stair(rig)
    _cab(rig)


def _stair(rig: _Turned) -> None:
    """A stair that winds up behind the tower, in zigzag flights."""
    levels = np.linspace(DECK_M, PLATFORMS_M[0], 6)
    levels = np.r_[levels, np.linspace(*PLATFORMS_M, 6)[1:]]
    for i, (low, high) in enumerate(pairwise(levels.tolist())):
        x0, x1 = (-1.4, 1.4) if i % 2 else (1.4, -1.4)
        for y_m in (-0.75, -1.35):
            a, b = rig.at(x0, y_m, low), rig.at(x1, y_m, high)
            rig.bar(a, b, 0.12, STEELS[0], 4)
            rig.bar(a + _up(1.0), b + _up(1.0), 0.05, STEELS[0], 4)
        for share in np.linspace(0.1, 0.9, 7).tolist():
            step = x0 + share * (x1 - x0), low + share * (high - low)
            rig.box(
                (step[0] - 0.14, step[0] + 0.14),
                (-1.35, -0.75),
                (step[1] - 0.03, step[1]),
                STEELS[0],
            )
        rig.box(
            (x1, x1 * 1.6),
            (-1.4, -0.7),
            (high - 0.09, high - 0.03),
            STEELS[0],
        )


def _cab(rig: _Turned) -> None:
    low, high = EYES_M - 1.4, EYES_M + 1.0
    (x0, x1), (y0, y1) = (1.5, 3.5), (1.6, 4.4)
    rig.box((x0, x1), (y0, y1), (low - 0.25, low), DARK)
    rig.box((x0, x1), (y0, y1), (high, high + 0.15), STEELS[1])
    # Judgement: its windscreen leans out this far, to see straight down.
    feet = [(x0, y0), (x1, y0), (x1, y1 - 0.5), (x0, y1 - 0.5)]
    heads = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    foot, head = (
        [rig.at(x, y, z) for x, y in ring] for ring, z in ((feet, low), (heads, high))
    )
    for i in range(4):
        k = (i + 1) % 4
        rig.pane([foot[i], foot[k], head[k], head[i]])
    rig.box((0.4, x1), (1.0, 2.0), (low - 0.5, low - 0.25), DARK)
    rig.rail([rig.at(x1 + 0.6, y, low - 0.25) for y in (y0, y1)])
    rig.box((x1, x1 + 0.6), (y0, y1), (low - 0.31, low - 0.25), STEELS[0])


def _boom(rig: _Turned, steel: Rgb, rng: np.random.Generator) -> None:
    """A lattice boom, the ropes that hold it, and a hook hung from its tip."""
    foot_m = BOOM_FOOT_M[0]
    out_m = rng.uniform(*OUTREACH_M) - HOOK_AHEAD_M - foot_m
    luffed = math.acos(out_m / BOOM_M)
    along = np.array([0.0, math.cos(luffed), math.sin(luffed)])
    over = np.array([0.0, -along[2], along[1]])
    shares, wide_m, deep_m = np.array(BOOM_SECTIONS).T
    foot = np.array([0.0, *BOOM_FOOT_M])

    def chords(share: float) -> list[np.ndarray]:
        """Its four corners there, round the boom."""
        x_m = np.interp(share, shares, wide_m) / 2
        z_m = np.interp(share, shares, deep_m) / 2
        middle = foot + share * BOOM_M * along
        round_ = ((-1, -1), (1, -1), (1, 1), (-1, 1))
        return [
            rig.at(*(middle + z * z_m * over + np.array([x * x_m, 0.0, 0.0])))
            for x, z in round_
        ]

    bays = [chords(share) for share in np.linspace(0.0, 1.0, BOOM_BAYS + 1).tolist()]
    for i, (low, high) in enumerate(pairwise(bays)):
        for side in range(4):
            beside = (side + 1) % 4
            rig.bar(low[side], high[side], 0.2, steel, SPAR_SIDES)
            rig.bar(low[side], low[beside], 0.09, steel)
            a, b = (side, beside) if i % 2 else (beside, side)
            rig.bar(low[a], high[b], 0.09, steel)
    tip = foot + BOOM_M * along
    axis = rig.at(1, 0, 0)
    for side in (-1.0, 1.0):
        wheel, half = rig.at(*(tip + np.array([side * 0.35, 0.0, 0.0]))), axis * 0.1
        spar(rig.faces, wheel - half, wheel + half, 1.3, 1.3, STEELS[0], SPAR_SIDES)
        sheave = _sheave(rig, side)
        rig.rope(sheave, wheel)
        rig.rope(sheave - _up(0.7), rig.at(*(tip - 1.2 * along + 0.5 * over)))
        rig.rope(sheave, rig.at(side * 0.5, -1.6, ROOF_M))
    # Judgement: a hook parks above a truck and well below the tip.
    hook_m = rng.uniform(6.0, tip[2] - 6.0)
    ahead_m = tip[1] + HOOK_AHEAD_M
    for x_m in (-0.45, 0.45):
        rig.rope(rig.at(x_m, ahead_m, tip[2]), rig.at(x_m, ahead_m, hook_m))
    rig.box((-0.9, 0.9), (ahead_m - 0.3, ahead_m + 0.3), (hook_m - 1.0, hook_m), HOOK)
    block = (ahead_m - 0.2, ahead_m + 0.2)
    rig.box((-0.35, 0.35), block, (hook_m - 1.9, hook_m - 1.0), HOOK)
    rig.bar(
        rig.at(0, ahead_m, hook_m - 1.9),
        rig.at(0, ahead_m, hook_m - 2.6),
        0.25,
        STEELS[0],
    )


def _hoist(faces: Faces, rng: np.random.Generator) -> None:
    """A frame on four wheels, open to the front so a mast can pass, two slings hung
    across it. Judgement: what no constant above names is by eye on the maker's drawing.
    """
    rig = _Turned(faces, np.eye(3))
    paint = HOISTS[int(rng.integers(len(HOISTS)))]
    dim = shade(paint, 0.8)
    back_m, front_m = -HOIST_BASE_M / 2, HOIST_BASE_M / 2
    tall_m, wide_m = TYRE_M
    top_m = HOIST_CLEAR_M + 0.42
    for side in (-1.0, 1.0):
        x_m = side * HOIST_TRACK_M / 2
        for y_m in (back_m, front_m):
            at = np.array([x_m, y_m, tall_m / 2])
            _wheel(faces, at, np.array([1.0, 0.0, 0.0]), (tall_m, wide_m))
            for off_m in (-0.29, 0.29):
                across = x_m + off_m - 0.05, x_m + off_m + 0.05
                rig.box(across, (y_m - 0.12, y_m + 0.12), (0.45, 1.4), paint)
            post = np.array([x_m, y_m, 0.0])
            rig.box((x_m - 0.38, x_m + 0.38), (y_m - 0.2, y_m + 0.2), (1.25, 1.52), dim)
            rig.bar(
                post + _up(1.5),
                post + _up(HOIST_CLEAR_M + 0.1),
                0.38,
                paint,
                SPAR_SIDES,
            )
        beam = (x_m - 0.17, x_m + 0.17)
        rig.box(beam, (back_m, front_m), (1.55, 1.88), paint)
        rig.box(beam, BEAM_ENDS_M, (HOIST_CLEAR_M, top_m), paint)
        for y_m in (-2.0, -1.3, 1.3, 2.0):
            rig.box(beam, (y_m - 0.27, y_m + 0.27), (1.88, 2.4), dim)
    side = -HOIST_TRACK_M / 2
    rig.box((-HOIST_WIDE_M / 2, side + 0.2), (-0.8, 0.8), (0.35, 1.5), paint)
    rig.box((-HOIST_WIDE_M / 2, side + 0.2), (0.8, 1.35), (0.45, 1.84), dim)
    half_m = HOIST_TRACK_M / 2 + 0.24
    ends_m, thick_m = (-half_m, half_m), (back_m - 0.2, back_m + 0.2)
    rig.box(ends_m, thick_m, (HOIST_CLEAR_M + 0.1, HOIST_TALL_M), paint)
    for y_m in (-1.7, 1.7):
        _sling(faces, y_m, HOIST_TRACK_M / 2 - 0.35)


def _sling(faces: Faces, y_m: float, half_m: float) -> None:
    """A band `SLING_M` long that hangs in a parabola between the side beams."""
    x_m = np.linspace(-half_m, half_m, 13)
    span_m = 2 * half_m
    slopes = np.linspace(0.1, 8.0, 800)
    longs_m = span_m / 2 * (np.hypot(1.0, slopes) + np.arcsinh(slopes) / slopes)
    sag_m = float(np.interp(SLING_M, longs_m, slopes)) * span_m / 4
    z_m = HOIST_CLEAR_M - 0.3 - sag_m * (1.0 - (x_m / half_m) ** 2)
    for (x0, z0), (x1, z1) in pairwise(zip(x_m.tolist(), z_m.tolist(), strict=True)):
        a, b = (x0, y_m - 0.15, z0), (x1, y_m - 0.15, z1)
        c, d = (x1, y_m + 0.15, z1), (x0, y_m + 0.15, z0)
        faces.add([a, b, c, d], Part.TRIM, WEBBING)
        faces.add([d, c, b, a], Part.TRIM, WEBBING)
    for x in (-half_m, half_m):
        top = np.array([x, y_m, HOIST_CLEAR_M])
        spar(faces, top - _up(0.35), top, 0.25, 0.25, DARK, 6)
