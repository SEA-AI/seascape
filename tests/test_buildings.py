"""A town grown from outlines: the shapes, and what the bands see of them."""

import math
from pathlib import Path

import bpy
import numpy as np
import pytest

from seascape.blender import blend, buildings, heat, rigs
from seascape.physics import lwir
from seascape.physics.buildings import (
    BLANK,
    Facade,
    Faces,
    Footprint,
    Kind,
    Part,
    grow,
    inset,
    within,
)
from tests.probes import probe
from tests.scenarios import variant

HOUSE = np.array([[0, 0], [12, 0], [12, 9], [0, 9]], float)
TERRACE = np.array([[0, 0], [60, 0], [60, 30], [0, 30]], float)
L_SHAPE = np.array([[0, 0], [40, 0], [40, 15], [15, 15], [15, 40], [0, 40]], float)
FLOOR_M, FOOT_M = 5.0, 3.0


def _grown(outline: np.ndarray, kind: Kind, height_m: float, seed: int) -> Faces:
    faces = Faces()
    footprint = Footprint(outline, FLOOR_M, FOOT_M, height_m, kind)
    grow(faces, footprint, "nordic", np.random.default_rng(seed))
    return faces


def _of(faces: Faces, part: Part) -> list[np.ndarray]:
    """The corners of each of `part`'s faces, (N, 3) each."""
    split = np.split(np.array(faces.corners, float), np.cumsum(faces.sizes)[:-1])
    return [f for f, p in zip(split, faces.parts, strict=True) if p is part]


@pytest.mark.parametrize("turn_deg", [0.0, 35.0])
@pytest.mark.parametrize(
    ("outline", "kind", "height_m"),
    [
        pytest.param(HOUSE, "house", 6.0, id="house"),
        pytest.param(L_SHAPE, "block", 14.0, id="L"),
        pytest.param(TERRACE, "block", 30.0, id="tall"),
        pytest.param(TERRACE, "shed", 8.0, id="shed"),
    ],
)
def test_a_building_stands_on_its_outline(
    outline: np.ndarray, kind: Kind, height_m: float, turn_deg: float
) -> None:
    turn = math.radians(turn_deg)
    R = np.array([[math.cos(turn), -math.sin(turn)], [math.sin(turn), math.cos(turn)]])
    for seed in range(12):
        faces = _grown(outline @ R.T, kind, height_m, seed)
        corners = np.array(faces.corners, float)
        plan = corners[:, :2] @ R
        assert corners[:, 2].min() == FOOT_M
        assert corners[:, 2].max() >= FLOOR_M + height_m - 0.1
        # Judgement: eaves, rails and cornices stand out less than 2 m.
        assert (plan.min(0) > outline.min(0) - 2.0).all()
        assert (plan.max(0) < outline.max(0) + 2.0).all()
        walls = np.concatenate(_of(faces, Part.WALL))[:, :2] @ R
        assert np.ptp(walls, axis=0) == pytest.approx(np.ptp(outline, axis=0), abs=0.1)


@pytest.mark.parametrize(
    ("outline", "kind", "middle"),
    [
        pytest.param(HOUSE, "house", (6.0, 4.4), id="house"),
        pytest.param(L_SHAPE, "block", (7.0, 7.0), id="L"),
        pytest.param(TERRACE, "shed", (29.0, 14.0), id="shed"),
    ],
)
def test_every_building_has_a_roof(
    outline: np.ndarray, kind: Kind, middle: tuple[float, float]
) -> None:
    for seed in range(20):
        faces = _grown(outline, kind, 9.0, seed)
        tops = _of(faces, Part.ROOF) + _of(faces, Part.DECK)
        assert any(within(top[:, :2], np.array([middle]))[0] for top in tops)


def test_no_window_is_cut_at_a_corner_or_a_floor() -> None:
    faces = _grown(L_SHAPE, "block", 14.0, 0)
    corners, bays = np.array(faces.corners, float), np.array(faces.bays)
    walls = np.repeat([p is Part.WALL for p in faces.parts], faces.sizes)
    assert bays[walls, 0] == pytest.approx(np.round(bays[walls, 0]))
    floor = walls & (corners[:, 2] >= FLOOR_M)
    assert bays[floor, 1] == pytest.approx(np.round(bays[floor, 1]))


def test_an_outline_moves_in_until_it_would_fold() -> None:
    inner = inset(L_SHAPE, 3.0)
    assert inner is not None
    assert inner[0] == pytest.approx([3.0, 3.0])
    assert inner[3] == pytest.approx([12.0, 12.0])
    # By hand: its arms are 15 m wide, so 7.5 m closes them.
    assert inset(L_SHAPE, 7.6) is None


@pytest.mark.usefixtures("empty_blend")
def test_a_town_keeps_its_houses_when_only_some_are_in_view() -> None:
    """The one ahead is drawn the same, the one abeam plain."""
    town = [
        Footprint(HOUSE + at, 0.0, -2.0, 6.0, "house")
        for at in ([200.0, 0.0], [0.0, 200.0])
    ]
    scenario = variant()
    built = rigs.add_rigs(scenario)
    seen = rigs.views(scenario, "eo", built.cameras)
    whole, culled = (
        buildings.add_buildings(
            "town", town, "nordic", None, np.random.default_rng(3), views
        ).data
        for views in (None, seen)
    )

    def ahead(mesh: bpy.types.Mesh) -> np.ndarray:
        co = np.array([v.co for v in mesh.vertices])
        return co[co[:, 1] > 100.0]

    assert ahead(whole) == pytest.approx(ahead(culled))
    abeam = len(culled.vertices) - len(ahead(culled))
    # By hand: four walls and a top.
    assert abeam == 5 * 4


PALE, DARK = (0.7, 0.7, 0.7), (0.1, 0.1, 0.1)
PATCHES = ("pale", "dark", "shaded", "glazed")
PATCH_PX = 32


def _patches(faces: Faces, *_: object, **__: object) -> None:
    """Four walls 4 m square in a row, facing -Y: one pale, one dark, a pale one under
    a slab, and a pale one that is nearly all window.
    """
    looks = ((PALE, BLANK), (DARK, BLANK), (PALE, BLANK), (PALE, Facade(0.9, 0.9)))
    for i, (rgb, facade) in enumerate(looks):
        x = 4.0 * i
        corners = [(x, 0, 0), (x + 4, 0, 0), (x + 4, 0, 4), (x, 0, 4)]
        bays = [(0.0, 1.0), (1.0, 1.0), (1.0, 2.0), (0.0, 2.0)]
        faces.add(corners, Part.WALL, rgb, bays, facade)
    slab = [(8.0, 0, 4), (12.0, 0, 4), (12.0, -3, 4), (8.0, -3, 4)]
    faces.add(slab, Part.TRIM, PALE)


@pytest.fixture
def patch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> dict[str, float]:
    """How bright each of `PATCHES` is off its middle, under a dim even sky, with the
    sun behind the camera in LWIR.
    """
    bpy.ops.wm.read_factory_settings(use_empty=True)
    monkeypatch.setattr(buildings, "grow", _patches)
    behind = {"sun_elevation_deg": 40.0, "sun_bearing_deg": 180.0}
    warm = heat.surroundings(variant(sky=behind)) if request.param == "ir" else None
    footprint = Footprint(HOUSE, 0.0, 0.0, 4.0, "house")
    rng = np.random.default_rng(0)
    buildings.add_buildings("town", [footprint], "nordic", warm, rng)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.world = bpy.data.worlds.new("sky")
    sc.world.node_tree.nodes["Background"].inputs["Color"].default_value = (1.0,) * 4
    sc.render.resolution_x, sc.render.resolution_y = 4 * PATCH_PX, PATCH_PX
    sc.render.image_settings.file_format = "OPEN_EXR"
    lens = bpy.data.cameras.new("lens")
    lens.type, lens.ortho_scale = "ORTHO", 16.0
    probe(lens, at=(8.0, -20.0, 2.0), pitch_deg=90.0, samples=16)
    sc.render.filepath = str(tmp_path / "a.exr")
    bpy.ops.render.render(write_still=True)
    across = blend.read(tmp_path / "a.exr")[..., 0]
    middles = across.reshape(PATCH_PX, 4, PATCH_PX)[10:22, :, 18:26]
    return dict(zip(PATCHES, np.median(middles, axis=(0, 2)).tolist(), strict=True))


@pytest.mark.render
@pytest.mark.parametrize("patch", ["ir"], indirect=True)
def test_the_sun_warms_a_wall_by_its_colour_and_what_is_over_it(
    patch: dict[str, float],
) -> None:
    kelvin = {k: float(lwir.brightness_temperature(v)) for k, v in patch.items()}
    # Judgement: 0.3 K, well past what the render's grain moves a median.
    assert kelvin["dark"] > kelvin["pale"] + 0.3
    assert kelvin["shaded"] < kelvin["pale"] - 0.3
    assert kelvin["glazed"] < kelvin["pale"] - 0.3


@pytest.mark.render
@pytest.mark.parametrize("patch", ["eo"], indirect=True)
def test_a_window_looks_darker_than_its_wall(patch: dict[str, float]) -> None:
    assert patch["dark"] < patch["pale"] / 3
    assert patch["glazed"] < patch["pale"] / 2
