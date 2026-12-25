import math
from collections import Counter
from contextlib import AbstractContextManager, nullcontext
from dataclasses import replace
from pathlib import Path

import bpy
import numpy as np
import pytest
from mathutils import Matrix

from seascape.blender import blend, land, scene, vessels
from seascape.config import Band, Land
from seascape.outputs.labels import horizon_px
from seascape.physics import earth, lwir, terrain, thermal, trees
from tests.scenarios import variant

RADIUS_M = earth.earth_radius_m(variant().sea.refraction_k)


def _coast(**land: float) -> Land:
    size = {"range_m": 800.0, "bearing_deg": 0.0, "width_m": 600.0, "depth_m": 200.0}
    return Land(**size | {"height_m": 20.0} | land)


def test_a_profile_of_the_ground_is_brownian() -> None:
    ground = terrain.fractal((1024, 1024), 1.0, 1024.0, np.random.default_rng(0))
    power = (np.abs(np.fft.rfft(ground, axis=0)) ** 2).mean(axis=1)
    k = np.arange(len(power))
    # Judgement: clear of the outer scale and of the grid's cut.
    band = (k >= 8) & (k <= 100)
    slope, _ = np.polyfit(np.log(k[band]), np.log(power[band]), 1)
    # Tolerance: one draw's scatter.
    assert slope == pytest.approx(-2.0, abs=0.2)


def test_an_island_a_cell_deep_stands_inside_its_ellipse() -> None:
    x_m, y_m, up = terrain.island(100.0, 5.0, 25.0, np.random.default_rng(0))
    outside = np.hypot(2 * x_m[:, None] / 100.0, 2 * y_m / 5.0) > 1.0
    assert up[outside].max() <= 0.0
    assert up.max() == pytest.approx(25.0)


def test_noise_never_takes_the_whole_summit(monkeypatch: pytest.MonkeyPatch) -> None:
    def peak(shape: tuple[int, int], *_: object) -> np.ndarray:
        """Takes the most off the middle of an island of a quarter that shape."""
        noise = np.zeros(shape)
        noise[shape[0] // 4, shape[1] // 4] = 9.0
        return noise

    monkeypatch.setattr(terrain, "fractal", peak)
    _, _, up = terrain.island(100.0, 100.0, 25.0, np.random.default_rng(0))
    middle = tuple(size // 2 for size in up.shape)
    assert up[middle] > 0.0


@pytest.mark.parametrize("turn_deg", [10.0, 60.0, 100.0, 170.0, 260.0, 345.0])
def test_land_reaches_a_hull_as_far_as_it_is_from_the_shore(turn_deg: float) -> None:
    """The normal at a point of the shore leads straight away from it. Its near shore
    stands 800 m off, its middle 200 m past it.
    """
    bearing = math.radians(70.0)
    coast = _coast(bearing_deg=70.0, width_m=9000.0, depth_m=400.0)
    turn = math.radians(turn_deg)
    on = np.array([4500.0 * math.cos(turn), 200.0 * math.sin(turn)])
    normal = on / np.square([4500.0, 200.0])
    normal /= np.linalg.norm(normal)
    ahead = np.array([math.sin(bearing), math.cos(bearing)])
    right = np.array([ahead[1], -ahead[0]])
    x, y = on + 100.0 * normal
    east, north = x * right + (1000.0 + y) * ahead
    assert coast.reaches(east, north, 100.5)
    assert not coast.reaches(east, north, 99.5)


@pytest.mark.parametrize(("north_m", "stranded"), [(690.0, []), (710.0, ["ship"])])
@pytest.mark.usefixtures("empty_blend")
def test_a_hull_grounds_by_its_length(north_m: float, stranded: list[str]) -> None:
    root = blend.empty("ship")
    root["length_m"], root["beam_m"] = 200.0, 10.0
    root.location.y = north_m
    hulls = vessels.footprints([root], 1)
    assert vessels.aground(hulls, [_coast(range_m=9e3), _coast()]) == stranded


@pytest.mark.parametrize(
    ("islands", "tree_cover", "refusal"),
    [
        pytest.param(1, 1.0, pytest.raises(ValueError, match="room for"), id="dense"),
        pytest.param(1, 0.1, nullcontext(), id="sparse"),
        pytest.param(8, 0.1, pytest.raises(ValueError, match="room for"), id="many"),
    ],
)
def test_forests_too_large_to_render_are_refused(
    islands: int, tree_cover: float, refusal: AbstractContextManager
) -> None:
    wide = _coast(width_m=20e3, depth_m=5e3, tree_height_m=5.0, tree_cover=tree_cover)
    with refusal:
        variant(land=[wide] * islands)


def test_a_wood_grows_in_stands() -> None:
    wood = terrain.wooded(np.full((201, 201), 50.0), 0.5, np.random.default_rng(0))
    # Judgement: neighbours strewn at random would be alike half the time.
    assert (wood[1:] == wood[:-1]).mean() > 0.8


@pytest.mark.parametrize(("tree_height_m", "gain"), [(5.0, 19.87), (15.0, 37.27)])
def test_a_canopy_trades_heat_by_the_log_law(tree_height_m: float, gain: float) -> None:
    # Worked by hand for 15 m: 3 m/s at 14.95 m over a roughness of 1.5 m has a friction
    # velocity of 0.4 x 3 / ln(14.95 / 1.5) = 0.522 m/s. The air's conductance is its
    # square over the wind, 0.0908 m/s, by its heat capacity, 1231 J m^-3 K^-1: 111.8
    # W m^-2 K^-1, a third of it for each m/s.
    assert thermal.canopy_gain_j_m3k(tree_height_m) == pytest.approx(gain, rel=0.01)


def test_the_ground_behind_rock_follows_the_air_alone() -> None:
    """Facing up, the rock sees no sea either."""
    env = thermal.Environment(
        t_air_k=290.0, t_sea_k=288.0, wind_m_s=3.0, sun_elevation_rad=math.radians(50)
    )
    warmer = replace(env, t_cabin_k=env.t_cabin_k + 20.0, t_sea_k=env.t_sea_k + 20.0)
    rock_k, unmoved_k = (
        float(thermal.lit_temperature_k(thermal.ROCK, e, 1.0, 1.0))
        for e in (env, warmer)
    )
    assert unmoved_k == rock_k


def test_rock_draws_heat_as_a_deep_solid_over_a_day() -> None:
    """Solved by finite differences of k T'' = i omega rho c T over 3 m of granite: its
    surface swings 1 K, its foot stays.
    """
    k, rho_c, step_m = 2.79, 2630.0 * 775.0, 0.005
    n = 600
    decay = 1j * 2.0 * np.pi / 86400.0 * rho_c * step_m**2 / k
    system = np.diag(np.full(n, 2.0 + decay))
    system -= np.diag(np.ones(n - 1), 1) + np.diag(np.ones(n - 1), -1)
    drive = np.zeros(n)
    drive[0] = 1.0
    first = np.linalg.solve(system, drive)[0]
    flux = k * (1.0 - first) / step_m + 0.5 * decay * k / step_m
    assert thermal.ROCK.u_w_m2k == pytest.approx(abs(flux), rel=0.01)


def test_a_canopy_stays_near_the_air_in_the_sun() -> None:
    env = thermal.Environment(
        t_air_k=290.0, t_sea_k=288.0, wind_m_s=3.0, sun_elevation_rad=math.radians(50)
    )
    canopy, rock = (
        float(thermal.lit_temperature_k(z, env, 1.0, 0.7)) - 290.0
        for z in (thermal.canopy(15.0), thermal.ROCK)
    )
    # Dense broadleaves run 4.5 to 5 K over the air (Leuzinger & Koerner, Agric. For.
    # Meteorol. 146 29, 2007), conifers less.
    assert 0.0 < canopy < 4.5 < rock


def _instances() -> list[tuple[bpy.types.Object, Matrix]]:
    found = bpy.context.evaluated_depsgraph_get().object_instances
    return [
        (i.instance_object.original, i.matrix_world.copy())
        for i in found
        if i.is_instance
    ]


def _corners(name: str) -> tuple[bpy.types.Mesh, np.ndarray]:
    mesh = bpy.data.objects[name].data
    return mesh, np.array([v.co for v in mesh.vertices])


def test_the_ground_lies_where_the_land_says() -> None:
    """Far and off axis, so the sea's curve and the bearing both show."""
    land = _coast(range_m=8000.0, bearing_deg=60.0, tree_cover=0.0)
    scene.build(variant(land=[land]), "eo")
    _, corners = _corners("land_0")
    up = corners[:, 2] - earth.sea_z_m(*corners[:, :2].T, RADIUS_M)
    dry = corners[up > 0.0]
    assert len(dry)
    assert all(land.reaches(east, north, 0.0) for east, north, _ in dry)
    # Tolerance: float32 at 8 km.
    assert up.max() == pytest.approx(20.0, abs=1e-2)
    assert bpy.data.objects["land_0"].pass_index == 0


def test_every_seed_and_island_draws_its_own_shape() -> None:
    shapes = set()
    for seed in (0, 1):
        scene.build(variant(seed=seed, land=[_coast(tree_cover=0.0)] * 2), "eo")
        shapes |= {_corners(f"land_{i}")[1].tobytes() for i in (0, 1)}
    assert len(shapes) == 4


def test_every_seed_plants_its_own_trees() -> None:
    """On ground of one shape, so only the planting differs."""
    planted = set()
    for seed in (0, 1):
        scene.build(variant(seed=seed, land=[_coast()]), "eo")
        island = bpy.data.objects["land_0"].modifiers["forest"].node_group
        scatter = next(
            n
            for n in island.nodes
            if n.bl_idname == "GeometryNodeDistributePointsOnFaces"
        )
        planted.add(scatter.inputs["Seed"].default_value)
    assert len(planted) == 2


@pytest.mark.parametrize("band", ["eo", "ir"])
def test_land_is_seen_through_the_haze(band: Band) -> None:
    built = scene.build(variant(land=[_coast()]), band)
    assert built.cameras
    skins = [m for m in bpy.data.materials if m.name.startswith(("rock", "foliage"))]
    assert len(skins) == 2
    for skin in skins:
        (surface,) = skin.node_tree.get_output_node("CYCLES").inputs["Surface"].links
        assert surface.from_node.name == "haze", skin.name


def test_each_island_s_canopy_settles_by_its_own_trees() -> None:
    forests = [_coast(tree_height_m=h) for h in (5.0, 40.0)]
    scene.build(variant(land=forests), "ir")
    tables = {
        bytes(np.float32(n.image.pixels[:]))
        for i in (0, 1)
        for n in bpy.data.materials[f"foliage_{i}"].node_tree.nodes
        if n.bl_idname == "ShaderNodeTexImage" and n.image.name.startswith("foliage")
    }
    assert len(tables) == 2


def test_the_ground_ends_deep_and_past_its_ellipse() -> None:
    """A rim on the ellipse would show between waves, or cut the shore if sunk."""
    skerry = _coast(width_m=100.0, depth_m=50.0, height_m=1.0, tree_cover=0.0)
    scene.build(variant(land=[skerry]), "eo")
    mesh, corners = _corners("land_0")
    sides = Counter(key for face in mesh.polygons for key in face.edge_keys)
    rim = np.unique([key for key, faces in sides.items() if faces == 1])
    assert corners[rim, 2].max() < -4.5
    assert np.ptp(corners[:, 0]) > 101.0
    assert np.ptp(corners[:, 1]) > 51.0


class TestWoodedCoast:
    @pytest.fixture(scope="class", autouse=True)
    @classmethod
    def coast(cls) -> scene.Built:
        land = _coast(range_m=1500.0, bearing_deg=5.0, width_m=4000.0, tree_cover=0.7)
        return scene.build(variant(land=[land]), "eo")

    def test_forest_covers_its_share_of_the_ground_above_the_spray(self) -> None:
        mesh, corners = _corners("land_0")
        up = corners[:, 2] - earth.sea_z_m(*corners[:, :2].T, RADIUS_M)
        found = [
            (p.material_index == land.WOODED_SLOT, up[list(p.vertices)].min())
            for p in mesh.polygons
        ]
        wooded, low_m = map(np.array, zip(*found, strict=True))
        inland = low_m > terrain.SPRAY_M
        assert not wooded[~inland].any()
        assert wooded[inland].mean() == pytest.approx(0.7, abs=0.01)

    def test_trees_stand_upright_on_dry_land(self) -> None:
        trees = _instances()
        roots = np.array([m.translation for _, m in trees])
        up = roots[:, 2] - [earth.sea_z_m(x, y, RADIUS_M) for x, y, _ in roots]
        lean = [m.to_3x3().normalized().col[2].z for _, m in trees]
        assert up.min() > 0.0
        assert lean == pytest.approx(np.ones(len(trees)), abs=1e-5)

    def test_trees_keep_apart(self) -> None:
        roots = np.array([m.translation for _, m in _instances()])
        apart = np.sort([np.linalg.norm(roots - r, axis=1) for r in roots[::20]])[:, 1]
        # Tolerance: float32's rounding at 1.5 km.
        assert apart.min() >= trees.SPACING * 15.0 - 0.01

    def test_trees_are_of_every_height_a_mixed_stand_has(self) -> None:
        tall = np.array([m.to_scale().z for _, m in _instances()]) / 15.0
        # Tolerance: the mean of thousands, uniform within 40% of it, scatters under 1%.
        assert tall.mean() == pytest.approx(1.0, rel=0.02)
        assert (tall.min(), tall.max()) == pytest.approx(trees.SPREAD, abs=0.02)

    def test_trees_are_no_target(self) -> None:
        assert {obj.pass_index for obj, _ in _instances()} == {0}


def test_the_labelled_horizon_lies_behind_the_land() -> None:
    """The ridge is high and wide enough to hide the line whatever its noise."""
    ridge = _coast(width_m=8000.0, depth_m=800.0, height_m=60.0, tree_cover=0.0)
    coast = scene.build(variant(land=[ridge]), "eo")
    mount = variant().band_mounts("eo")[0]
    camera = scene.calibrate(coast, mount, "", 0.0)
    T_world_camera = np.array(camera.extrinsics["world"])
    sc = bpy.context.scene
    depsgraph = bpy.context.evaluated_depsgraph_get()
    hits = set()
    for x, y in horizon_px(camera, RADIUS_M):
        ray = np.linalg.solve(camera.K, (x - 0.5, y - 0.5, 1.0))
        toward = T_world_camera[:3, :3] @ ray
        hit, *_, obj, _ = sc.ray_cast(depsgraph, T_world_camera[:3, 3], toward)
        hits.add(obj.name if hit else None)
    assert hits == {"land_0"}


def test_sailing_onto_land_is_refused() -> None:
    clip = variant(
        land=[_coast(range_m=60.0)],
        ownship={"speed_mps": 20.0},
        outputs={"duration_s": 5.0, "fps": 1},
    )
    with pytest.raises(scene.OverlapError, match="ownship"):
        scene.build(clip, "eo")


def test_land_past_the_sea_is_inside_the_far_plane() -> None:
    """The trees on a skerry stand over the horizon that hides its rock."""
    built = scene.build(
        variant(land=[_coast(range_m=46e3, height_m=3.0, tree_height_m=60.0)]), "eo"
    )
    assert all(c.data.clip_end > 46.2e3 for c in built.cameras.values())


@pytest.mark.render
def test_a_forest_reads_near_the_air_and_sunlit_rock_warmer(tmp_path: Path) -> None:
    """The camera looks level at mid-slope, the sun behind it, the island wider than the
    frame.
    """

    def kelvin(cover: float) -> float:
        scenario = variant(
            rig={"height_m": 12.0},
            cameras={"ir": {"hfov_deg": 1.0, "width_px": 24, "height_px": 24}},
            land=[_coast(range_m=300.0, tree_cover=cover)],
            sky={"sun_bearing_deg": 180.0, "sun_elevation_deg": 40.0},
        )
        built = scene.build(scenario, "ir")
        sc = bpy.context.scene
        sc.camera = built.cameras["bow_ir"]
        sc.render.resolution_x = sc.render.resolution_y = 24
        sc.cycles.samples = 16
        sc.render.filepath = str(tmp_path / f"{cover}.exr")
        bpy.ops.render.render(write_still=True)
        radiance = blend.read(tmp_path / f"{cover}.exr")[..., 0]
        return float(np.median(lwir.brightness_temperature(radiance)))

    air_k = variant().sky.t_air_k
    forest_k, rock_k = kelvin(1.0), kelvin(0.0)
    # Leuzinger & Koerner 2007's warmest broadleaves.
    assert forest_k == pytest.approx(air_k, abs=4.5)
    # Judgement: past the noise of a median over 576 pixels.
    assert rock_k > forest_k + 1.0
