import math
from pathlib import Path

import bpy
import numpy as np
import pytest
from mathutils import Matrix

from seascape.blender import blend, scene
from seascape.config import Land
from seascape.outputs.labels import horizon_px
from seascape.physics import earth, lwir, terrain, thermal
from tests.scenarios import variant

RADIUS_M = earth.earth_radius_m(variant().sea.refraction_k)


def _coast(**land: float) -> Land:
    size = {"range_m": 800.0, "bearing_deg": 0.0, "width_m": 600.0, "depth_m": 200.0}
    return Land(**size | {"height_m": 20.0} | land)


def test_a_profile_of_the_ground_is_brownian() -> None:
    # Turcotte 1997: a profile's power falls as wavenumber^-2.
    ground = terrain.fractal((1024, 1024), 1.0, 1024.0, np.random.default_rng(0))
    power = (np.abs(np.fft.rfft(ground, axis=0)) ** 2).mean(axis=1)
    k = np.arange(len(power))
    band = (k >= 8) & (k <= 100)  # clear of the outer scale and of the grid's cut
    slope, _ = np.polyfit(np.log(k[band]), np.log(power[band]), 1)
    assert slope == pytest.approx(-2.0, abs=0.2)  # one draw's scatter


@pytest.mark.parametrize("seed", range(5))
def test_an_island_stands_inside_its_ellipse(seed: int) -> None:
    along, across, up = terrain.island(
        900.0, 300.0, 25.0, 5.0, np.random.default_rng(seed)
    )
    outside = np.hypot(along[:, None] / 450.0, across / 150.0) > 1.0
    assert up[outside].max() <= 0.0
    assert up.max() == pytest.approx(25.0)


@pytest.mark.parametrize(
    ("right_m", "ahead_m", "near"),
    [
        (0.0, 810.0, True),
        (0.0, 790.0, False),
        (-290.0, 900.0, True),
        (-310.0, 900.0, False),
    ],
)
def test_land_reaches_along_and_across_its_bearing(
    right_m: float, ahead_m: float, near: bool
) -> None:
    # Bearing 45: ahead is north-east, right south-east.
    east, north = (ahead_m + right_m) / math.sqrt(2), (ahead_m - right_m) / math.sqrt(2)
    assert _coast(bearing_deg=45.0).reaches(east, north, 0.0) is near


def test_a_canopy_stays_near_the_air_in_the_sun() -> None:
    env = thermal.Environment(
        t_air_k=290.0, t_sea_k=288.0, wind_m_s=3.0, sun_elevation_rad=math.radians(50)
    )
    canopy, rock = (
        float(thermal.lit_temperature_k(z, env, 1.0, 0.7)) - 290.0
        for z in (thermal.CANOPY, thermal.ROCK)
    )
    # Under the 4.5 K Leuzinger & Koerner 2007 give the warmest broadleaves.
    assert 0.0 < canopy < 4.5 < rock


@pytest.fixture(scope="module")
def coast() -> scene.Built:
    """A wooded coast to starboard of north, wider than the frame."""
    land = _coast(range_m=1500.0, bearing_deg=5.0, width_m=4000.0, tree_cover=0.7)
    return scene.build(variant(land=[land]), "eo")


def _instances() -> list[tuple[bpy.types.Object, Matrix]]:
    found = bpy.context.evaluated_depsgraph_get().object_instances
    return [
        (i.instance_object.original, i.matrix_world.copy())
        for i in found
        if i.is_instance
    ]


@pytest.mark.usefixtures("coast")
def test_trees_stand_upright_on_dry_land_and_are_no_target() -> None:
    trees = _instances()
    roots = np.array([m.translation for _, m in trees])
    up = roots[:, 2] - [earth.sea_z_m(x, y, RADIUS_M) for x, y, _ in roots]
    lean = [m.to_3x3().normalized().col[2].z for _, m in trees]
    assert up.min() > 0.0
    assert lean == pytest.approx(np.ones(len(trees)), abs=1e-5)
    assert {obj.pass_index for obj, _ in trees} == {0}


def test_the_labelled_horizon_lies_behind_the_land(coast: scene.Built) -> None:
    mount = variant().band_mounts("eo")[0]
    camera = scene.calibrate(coast, mount, "", 0.0)
    T_world_camera = np.array(camera.extrinsics["world"])
    sc = bpy.context.scene
    hits = set()
    for x, y in horizon_px(camera, RADIUS_M):
        ray = np.linalg.solve(camera.K, (x - 0.5, y - 0.5, 1.0))
        toward = T_world_camera[:3, :3] @ ray
        depsgraph = bpy.context.evaluated_depsgraph_get()
        hit, *_, obj, _ = sc.ray_cast(depsgraph, T_world_camera[:3, 3], toward)
        hits.add(obj.name if hit else None)
    assert hits
    assert "sea" not in hits and None not in hits


def test_sailing_onto_land_is_refused() -> None:
    clip = variant(
        land=[_coast(range_m=60.0)],
        ownship={"speed_mps": 20.0},
        outputs={"duration_s": 5.0, "fps": 1},
    )
    with pytest.raises(scene.OverlapError, match="ownship"):
        scene.build(clip, "eo")


def test_land_past_the_sea_is_inside_the_far_plane() -> None:
    peak = _coast(range_m=30e3, height_m=400.0)
    built = scene.build(variant(land=[peak]), "eo")
    assert all(c.data.clip_end > 30e3 for c in built.cameras.values())


@pytest.mark.render
def test_a_forest_reads_near_the_air_and_sunlit_rock_warmer(tmp_path: Path) -> None:
    """Level at mid-slope through a frame narrower than the island, the sun behind."""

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
    assert forest_k == pytest.approx(air_k, abs=3.0)
    assert rock_k > forest_k + 3.0
