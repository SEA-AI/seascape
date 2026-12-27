"""The shape of a square-rigged ship."""

import math
from collections import Counter
from itertools import pairwise

import numpy as np
import pytest

from seascape.physics.buildings import WHITE, Faces, Part, Rgb
from seascape.physics.ships import (
    BLACK,
    BUFF,
    ENSIGN,
    FADED,
    GREY,
    NAVY,
    RED,
    ROPE_SIDES,
    RUST,
    SPAR_SIDES,
    TARRED,
    UNDER_M,
    UNDER_TRUCK_M,
    Funnel,
    Mast,
    Ports,
    Ship,
    Yard,
    grown,
)

SHIP = Ship(
    long_m=100.0,
    beam_m=16.0,
    rail_m=8.0,
    rake_deg=5.0,
    sprit_m=20.0,
    sprit_up_m=18.0,
    masts=(
        Mast(
            at_m=10.0,
            wide_m=1.0,
            top_m=28.0,
            cap_m=32.0,
            trees_m=45.0,
            truck_m=60.0,
            yards=(Yard(up_m=25.0, long_m=30.0),),
            gaff_m=10.0,
        ),
    ),
    funnels=(Funnel(at_m=-10.0, wide_m=3.0, up_m=14.0),),
    ports=Ports(aft_m=-30.0, fore_m=20.0, count=6, up_m=5.0),
    davits_m=(-35.0,),
    cowls_m=(0.0,),
    steps_m=25.0,
)


def _polygons(faces: Faces) -> list[np.ndarray]:
    return np.split(np.array(faces.corners), np.cumsum(faces.sizes)[:-1])


def test_a_ship_is_as_long_wide_and_tall_as_asked() -> None:
    corners = np.array(grown(SHIP).corners)
    rail = corners[np.isclose(corners[:, 2], SHIP.rail_m)]
    assert np.ptp(rail, axis=0)[:2] == pytest.approx([16.0, 100.0])
    raked_rim_m = 0.05
    assert corners[:, 2].max() == pytest.approx(60.0, abs=raked_rim_m)
    assert corners[:, 1].max() == pytest.approx(70.0, abs=0.3)


def test_a_yard_crosses_its_mast_both_ways() -> None:
    corners = np.array(grown(SHIP).corners)
    aloft = corners[np.abs(corners[:, 2] - 25.0) < 0.5]
    assert aloft[:, 0].min() == pytest.approx(-15.0)
    assert aloft[:, 0].max() == pytest.approx(15.0)


def test_masts_lean_aft() -> None:
    corners = np.array(grown(SHIP).corners)
    head = corners[corners[:, 2] > 59.9]
    aft_m = (60.0 - SHIP.rail_m) * math.tan(math.radians(SHIP.rake_deg))
    stepped_ahead_m = 1.6
    assert head[:, 1].mean() == pytest.approx(10.0 - aft_m, abs=stepped_ahead_m)


def test_only_the_stern_has_windows() -> None:
    faces = grown(SHIP)
    glazed = [
        face
        for face, part in zip(_polygons(faces), faces.parts, strict=True)
        if part is Part.WALL
    ]
    assert glazed
    assert max(face[:, 1].max() for face in glazed) < -30.0


def _solids(faces: Faces) -> list[list[np.ndarray]]:
    """The faces joined by their corners, body by body, but for the flat ensign."""
    owner: dict[tuple[float, ...], int] = {}
    bodies: dict[int, list[np.ndarray]] = {}
    drawn = zip(_polygons(faces), faces.colours, strict=True)
    flown = {ENSIGN, NAVY}
    for i, face in enumerate(face for face, rgb in drawn if rgb not in flown):
        corners = [tuple(np.round(corner, 6)) for corner in face]
        met = {owner[corner] for corner in corners if corner in owner}
        bodies[i] = [face]
        for other in met:
            bodies[i] += bodies.pop(other)
        owner = {c: i if of in met else of for c, of in owner.items()}
        owner |= dict.fromkeys(corners, i)
    return list(bodies.values())


def _volume_m3(solid: list[np.ndarray]) -> float:
    middle = np.concatenate(solid).mean(0)
    return sum(
        np.dot(a - middle, np.cross(b - middle, c - middle)) / 6.0
        for a, *rest in solid
        for b, c in pairwise(rest)
    )


def _closed(solid: list[np.ndarray]) -> bool:
    edges = Counter(
        frozenset((tuple(np.round(a, 6)), tuple(np.round(b, 6))))
        for face in solid
        for a, b in zip(face, np.roll(face, -1, 0), strict=True)
    )
    return set(edges.values()) == {2}


def _holds(solid: list[np.ndarray], point: np.ndarray) -> bool:
    return all(np.cross(f[1] - f[0], f[2] - f[0]) @ (point - f[0]) < 0 for f in solid)


def test_yards_and_ropes_are_fast_to_their_mast() -> None:
    solids = [solid for solid in _solids(grown(SHIP)) if _closed(solid)]
    corners = [np.concatenate(solid) for solid in solids]
    masts = [
        solid
        for solid, at in zip(solids, corners, strict=True)
        if np.ptp(at[:, 2]) > 10.0 and np.ptp(at[:, 0]) < 1.5 and at[:, 2].max() < 60.1
        if abs(at[:, 0].mean()) < 1e-6 and abs(at[:, 1].mean()) < 15.0
        if max(len(face) for face in solid) == SPAR_SIDES
    ]
    assert len(masts) == 3
    platform_m = 28.5
    faces = _polygons(grown(SHIP))
    rope_ends = [face.mean(0) for face in faces if len(face) == ROPE_SIDES]
    aloft = [end for end in rope_ends if end[2] > platform_m]
    assert len(aloft) > 10
    assert all(any(_holds(mast, end) for mast in masts) for end in aloft)
    yard_ends = [f for f in faces if np.abs(f[:, 0]).max() < 1e-6 and len(f) > 4]
    assert len(yard_ends) == 2
    for end in yard_ends:
        assert any(_holds(mast, corner) for mast in masts for corner in end)


def test_every_part_of_a_ship_faces_outward() -> None:
    solids = _solids(grown(SHIP))
    assert sum(_closed(solid) for solid in solids) > 30
    assert min(_volume_m3(solid) for solid in solids) > 0.0


def test_the_stern_s_windows_look_out() -> None:
    faces = grown(SHIP)
    drawn = zip(_polygons(faces), faces.parts, strict=True)
    for a, b, c, _ in (face for face, part in drawn if part is Part.WALL):
        inside = np.array([0.0, -20.0, a[2]])
        assert np.cross(b - a, c - a) @ (a - inside) > 0.0


def _reach(rgb: Rgb) -> np.ndarray:
    """(N, 3) the corners of what is painted `rgb`."""
    faces = grown(SHIP)
    drawn = zip(_polygons(faces), faces.colours, strict=True)
    return np.concatenate([face for face, of in drawn if of == rgb])


def test_a_funnel_stands_where_asked() -> None:
    buff = _reach(BUFF)
    funnel = buff[np.isclose(buff[:, 2], 14.0)]
    assert np.ptp(funnel, axis=0)[:2] == pytest.approx([3.0, 3.0], abs=0.02)
    assert funnel[:, 1].mean() == pytest.approx(-10.0)


def test_a_bowsprit_reaches_past_the_hull() -> None:
    spars = _reach(FADED)
    tip = spars[np.argmax(spars[:, 1])]
    assert tip[1:] == pytest.approx([70.0, 18.0], abs=0.4)


def test_ropes_run_from_both_rails_to_the_masts() -> None:
    ropes = _reach(TARRED)
    assert ropes[:, 2].min() == pytest.approx(SHIP.rail_m, abs=0.1)
    assert ropes[:, 2].max() == pytest.approx(60.0 - UNDER_TRUCK_M, abs=0.1)
    assert (ropes[:, 0].min(), ropes[:, 0].max()) == pytest.approx((-8.0, 8.0), abs=0.1)


def test_bow_and_stern_overhang_the_water() -> None:
    red = _reach(RED)
    under = red[np.isclose(red[:, 2], -UNDER_M)]
    assert np.ptp(under, axis=0)[1] < 0.95 * SHIP.long_m


def test_gun_ports_and_steps_stand_down_both_sides() -> None:
    frames = _reach(GREY)
    for side in (-1.0, 1.0):
        along_m = np.sort(frames[side * frames[:, 0] > 0.0][:, 1])
        ports = np.split(along_m, np.flatnonzero(np.diff(along_m) > 2.0) + 1)
        middles_m = [(port[0] + port[-1]) / 2 for port in ports]
        np.testing.assert_allclose(middles_m, [-30, -20, -10, 0, 10, 20, 25], atol=0.01)


def test_a_davit_hangs_out_over_each_side() -> None:
    black = _reach(BLACK)
    aloft = black[(black[:, 2] > 12.0) & (black[:, 1] < -30.0)]
    assert aloft[:, 0].min() < -8.0
    assert aloft[:, 0].max() > 8.0


def test_a_figurehead_leans_out_past_the_bow() -> None:
    assert _reach(WHITE)[:, 1].max() > SHIP.long_m / 2 + 1.0


def test_an_ensign_flies_past_the_stern() -> None:
    assert _reach(ENSIGN)[:, 1].min() < -SHIP.long_m / 2 - 3.0


def test_sagging_chains_run_from_the_gallery_under_water() -> None:
    chains = _reach(RUST)
    top, foot = chains[np.argmax(chains[:, 2])], chains[np.argmin(chains[:, 2])]
    assert top[2] == pytest.approx(0.44 * SHIP.rail_m, abs=0.4)
    assert -UNDER_M < foot[2] < -0.5


def test_a_gaff_points_up_and_aft() -> None:
    corners = _reach(BUFF)
    # By hand: 0.77 and 0.64 of its 10 m from the mast 4 m under the platform.
    peak = [0.0, 10.0 - 1.4 - 0.5 - 7.7, 24.0 + 6.4]
    assert np.linalg.norm(corners - peak, axis=1).min() < 0.2


def test_a_hull_wears_most_and_ropes_not_at_all() -> None:
    faces = grown(SHIP)
    wear = dict(zip(faces.colours, faces.wear, strict=True))
    assert wear[TARRED] == wear[ENSIGN] == 0.0 < wear[BUFF] < wear[BLACK] == wear[RED]


def test_the_painted_hull_and_rudder_under_water_are_iron() -> None:
    faces = grown(SHIP)
    drawn = zip(faces.parts, faces.colours, strict=True)
    assert {part for part, rgb in drawn if rgb == RED} == {Part.IRON}


def test_no_plank_covers_the_stern_s_windows() -> None:
    """From outside, each pane is the first thing met on the way in to it."""
    faces = grown(SHIP)
    drawn = list(zip(_polygons(faces), faces.parts, faces.colours, strict=True))
    walls = [f for f, part, rgb in drawn if rgb in (BLACK, WHITE) and part is Part.IRON]
    for pane in (face for face, part, _ in drawn if part is Part.WALL):
        a, b, c = pane[:3]
        out = np.cross(b - a, c - a)
        out /= np.linalg.norm(out)
        middle = pane.mean(0)
        for wall in walls:
            normal = np.cross(wall[1] - wall[0], wall[2] - wall[0])
            if abs(normal @ out) < 1e-9:
                continue
            ahead_m = normal @ (wall[0] - middle) / (normal @ out)
            if not 1e-6 < ahead_m < 1.0:
                continue
            met = middle + ahead_m * out
            edges = zip(wall, np.roll(wall, -1, 0), strict=True)
            assert min(np.cross(q - p, met - p) @ normal for p, q in edges) < 0.0
