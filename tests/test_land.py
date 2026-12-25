import math
from collections import Counter
from dataclasses import replace
from pathlib import Path

import bpy
import numpy as np
import pytest
from mathutils import Matrix, Vector

from seascape.blender import blend, heat, houses, land, scene, vessels
from seascape.config import Land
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
    band = (k >= 8) & (k <= 100)  # clear of the outer scale and of the grid's cut
    slope, _ = np.polyfit(np.log(k[band]), np.log(power[band]), 1)
    assert slope == pytest.approx(-2.0, abs=0.2)  # one draw's scatter


@pytest.mark.parametrize(("width_m", "depth_m"), [(900.0, 300.0), (100.0, 5.0)])
def test_an_island_stands_inside_its_ellipse(width_m: float, depth_m: float) -> None:
    x_m, y_m, up = terrain.island(width_m, depth_m, 25.0, 5.0, np.random.default_rng(0))
    outside = np.hypot(2 * x_m[:, None] / width_m, 2 * y_m / depth_m) > 1.0
    assert up[outside].max() <= 0.0
    assert up.max() == pytest.approx(25.0)


@pytest.mark.parametrize("species", trees.SPECIES)
def test_a_crown_is_lit_from_outside(species: str) -> None:
    tree = trees.grow(trees.SPECIES[species], np.random.default_rng(0))
    leaves = tree.faces[tree.leafy, 0]
    out, facing = tree.points[leaves, :2], tree.normals[leaves, :2]
    # Lit by its clumps alone, a crown gives under 0.7.
    assert ((out * facing).sum(axis=1) > 0.0).mean() > 0.75
    assert tree.points[:, 2].max() == pytest.approx(1.0)


def test_land_reaches_a_hull_as_far_as_it_is_from_the_shore() -> None:
    # The normal at a point of the shore leads straight away from it.
    bearing = math.radians(70.0)
    coast = _coast(bearing_deg=70.0, width_m=9000.0, depth_m=400.0)
    turn = np.radians([10.0, 60.0, 100.0, 170.0, 260.0, 345.0])
    on = np.column_stack([4500.0 * np.cos(turn), 200.0 * np.sin(turn)])
    normal = on / np.square([4500.0, 200.0])
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    ahead = np.array([math.sin(bearing), math.cos(bearing)])
    right = np.array([ahead[1], -ahead[0]])
    # Its near shore stands 800 m off, its middle 200 m past it.
    for x, y in on + 100.0 * normal:
        east, north = x * right + (1000.0 + y) * ahead
        assert coast.reaches(east, north, 100.5)
        assert not coast.reaches(east, north, 99.5)


def test_a_hull_grounds_by_its_length() -> None:
    root = blend.empty("ship")
    root["length_m"], root["beam_m"] = 200.0, 10.0
    for north_m, stranded in ((690.0, []), (710.0, ["ship"])):
        root.location.y = north_m
        assert vessels.aground([root], [_coast(range_m=9e3), _coast()], 1) == stranded


@pytest.mark.parametrize(("tree_height_m", "exchange"), [(5.0, 59.6), (15.0, 111.8)])
def test_a_canopy_trades_heat_by_the_log_law(
    tree_height_m: float, exchange: float
) -> None:
    # Worked by hand for 15 m: 3 m/s at 14.95 m over a roughness of 1.5 m has a friction
    # velocity of 0.4 x 3 / ln(14.95 / 1.5) = 0.522 m/s. The air's conductance is its
    # square over the wind, 0.0908 m/s, by its heat capacity, 1231 J m^-3 K^-1.
    windy, calm = (
        thermal.canopy_convection_w_m2k(v, tree_height_m) for v in (3.0, 0.0)
    )
    assert windy - calm == pytest.approx(exchange, rel=0.01)


@pytest.mark.parametrize(
    ("zone", "k", "rho_c"),
    [(thermal.ROCK, 2.79, 2630.0 * 775.0), (thermal.SOIL, 0.52, 2050.0 * 1840.0)],
    ids=["granite", "soil"],
)
def test_ground_draws_heat_as_a_deep_solid_over_a_day(
    zone: thermal.Zone, k: float, rho_c: float
) -> None:
    # k T'' = i omega rho c T by finite differences over 3 m: its surface swings 1 K,
    # its foot stays.
    step_m = 0.005
    n = 600
    decay = 1j * 2.0 * np.pi / 86400.0 * rho_c * step_m**2 / k
    system = np.diag(np.full(n, 2.0 + decay))
    system -= np.diag(np.ones(n - 1), 1) + np.diag(np.ones(n - 1), -1)
    drive = np.zeros(n)
    drive[0] = 1.0
    first = np.linalg.solve(system, drive)[0]
    flux = k * (1.0 - first) / step_m + 0.5 * decay * k / step_m
    assert zone.u_w_m2k == pytest.approx(abs(flux), rel=0.01)


def test_ground_the_sun_never_reaches_stays_colder_than_the_day() -> None:
    """Colder than the same face with nothing under it, which follows the air."""
    env = thermal.Environment(
        t_air_k=290.0, t_sea_k=290.0, wind_m_s=3.0, sun_elevation_rad=math.radians(50)
    )
    shaded, sunlit = (
        float(thermal.lit_temperature_k(thermal.ROCK, env, cos, 0.7)) for cos in (0, 1)
    )
    skin = replace(thermal.ROCK, interior="none", u_w_m2k=0.0)
    thin = float(thermal.lit_temperature_k(skin, env, 0.0, 0.7))
    assert shaded < thin - 0.5
    assert sunlit > 290.0 + 4.5


def test_a_canopy_stays_near_the_air_in_the_sun() -> None:
    env = thermal.Environment(
        t_air_k=290.0, t_sea_k=288.0, wind_m_s=3.0, sun_elevation_rad=math.radians(50)
    )
    canopy, soil, rock = (
        float(thermal.lit_temperature_k(z, env, 1.0, 0.7)) - 290.0
        for z in (thermal.canopy(15.0), thermal.SOIL, thermal.ROCK)
    )
    # Under the 4.5 K Leuzinger & Koerner 2007 give the warmest broadleaves.
    assert 0.0 < canopy < 4.5 < rock
    assert canopy < soil


@pytest.fixture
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
    assert up.max() == pytest.approx(20.0, abs=1e-2)  # float32 at 8 km
    assert bpy.data.objects["land_0"].pass_index == 0


def test_every_seed_and_island_draws_its_own_shape() -> None:
    shapes = set()
    for seed in (0, 1):
        scene.build(variant(seed=seed, land=[_coast(tree_cover=0.0)] * 2), "eo")
        shapes |= {_corners(f"land_{i}")[1].tobytes() for i in (0, 1)}
    assert len(shapes) == 4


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


@pytest.mark.usefixtures("coast")
def test_forest_covers_its_share_of_the_dry_ground() -> None:
    mesh, corners = _corners("land_0")
    up = corners[:, 2] - earth.sea_z_m(*corners[:, :2].T, RADIUS_M)
    forest = np.array([v.value for v in mesh.attributes["forest"].data])
    dry = up > land.SPRAY_M
    assert not forest[~dry].any()
    assert forest[dry].mean() == pytest.approx(0.7, abs=0.01)


@pytest.mark.usefixtures("coast")
def test_trees_stand_on_dry_land_and_are_no_target() -> None:
    found = _instances()
    assert {obj.pass_index for obj, _ in found} == {0}
    planted = [(obj, m) for obj, m in found if obj.name.startswith("trees")]
    roots = np.array([m.translation for _, m in planted])
    up = roots[:, 2] - [earth.sea_z_m(x, y, RADIUS_M) for x, y, _ in roots]
    lean = [m.to_3x3().normalized().col[2].z for _, m in planted]
    assert up.min() > land.SPRAY_M
    assert min(lean) > 0.998
    apart = np.sort([np.linalg.norm(roots - r, axis=1) for r in roots[::20]])[:, 1]
    assert apart.min() > 0.999 * land.TREE_SPACING * 15.0
    # Thousands of trees: their mean scatters under 1%.
    tall = [m.to_scale().z for _, m in planted]
    assert np.mean(tall) == pytest.approx(15.0, rel=0.02)


@pytest.mark.usefixtures("coast")
def test_a_tree_s_leaves_are_leaf_and_its_limbs_bark() -> None:
    mesh = next(o.data for o, _ in _instances() if "trees_0_pine" in o.name)
    faces = Counter(mesh.materials[f.material_index].name[:4] for f in mesh.polygons)
    assert faces["leaf"] == trees.SPECIES["pine"].leaves
    assert faces["bark"] == len(mesh.polygons) - faces["leaf"]


@pytest.mark.parametrize("tree_cover", [0.0, 0.7])
def test_boulders_lie_clear_of_the_wood(tree_cover: float) -> None:
    coast = _coast(range_m=1500.0, tree_cover=tree_cover)
    scene.build(variant(land=[coast]), "eo")
    found = [(o, m) for o, m in _instances() if o.name.startswith("boulders")]
    assert len(found) > 100
    at = np.array([m.translation for _, m in found])
    # The wood ends between a vertex and the next, so a few lie nearest a wooded one;
    # strewn evenly, most would.
    mesh, corners = _corners("land_0")
    forest = np.array([v.value for v in mesh.attributes["forest"].data])
    near = [np.argmin(np.linalg.norm(corners[:, :2] - p[:2], axis=1)) for p in at]
    assert forest[near].mean() < 0.2
    across = [max(o.dimensions) * m.to_scale().x for o, m in found]
    assert max(across) <= land.BOULDER_M[1] * (1 + 1e-5)


def test_houses_stand_apart_on_low_dry_ground_clear_of_trees() -> None:
    scene.build(variant(land=[_coast(tree_cover=1.0, houses=40, height_m=60.0)]), "eo")
    stood = [o for o in bpy.data.objects if o.name.startswith("house_")]
    assert len(stood) == 40
    assert {o.pass_index for o in stood} == {0}
    at = np.array([o.location for o in stood])
    _, corners = _corners("land_0")
    up = corners[:, 2] - earth.sea_z_m(*corners[:, :2].T, RADIUS_M)
    house_up = at[:, 2] - earth.sea_z_m(*at[:, :2].T, RADIUS_M)
    assert house_up.min() > land.SPRAY_M
    assert house_up.mean() < 0.75 * up[up > land.SPRAY_M].mean()
    apart = np.linalg.norm(at[:, None, :2] - at[None, :, :2], axis=2)
    np.fill_diagonal(apart, np.inf)
    assert apart.min() >= land.HOUSE_SPACING_M
    roots = [m.translation[:2] for o, m in _instances() if o.name.startswith("trees")]
    trunks = np.linalg.norm(at[:, None, :2] - np.array(roots)[None], axis=2)
    # Tolerance: a tree can stand up to a grid's cell inside the yard.
    assert trunks.min() > 0.5 * land.YARD_M


def test_houses_past_the_dry_ground_are_left_out() -> None:
    skerry = _coast(width_m=60.0, depth_m=30.0, height_m=4.0, houses=1000)
    scene.build(variant(land=[skerry, _coast(height_m=0.5, houses=5)]), "eo")
    stood = Counter(o.name[:12] for o in bpy.data.objects if o.name[:6] == "house_")
    assert 0 < stood["house_land_0"] < 1000
    assert stood["house_land_1"] == 0


def test_a_house_faces_outwards_and_ends_under_its_top() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    for mesh in houses.houses("house", None, np.random.default_rng(0)):
        middle = Vector((0.0, 0.0, 1.0))
        assert all((f.center - middle).dot(f.normal) > 0.0 for f in mesh.polygons)
        assert 2.0 < max(v.co.z for v in mesh.vertices) <= houses.TALLEST_M


def test_houses_shelter_each_other_from_the_wind() -> None:
    # By hand: 8 m/s 10 m over the sea is 8 x 12.61 / 10.82 = 9.32 m/s at 60 m, and
    # among houses 9.32 x 1.386 / 4.094 = 3.16 m/s at 4 m.
    assert thermal.sheltered_wind_m_s(8.0) == pytest.approx(3.16, abs=0.01)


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


@pytest.mark.render
def test_no_two_trees_are_as_warm(tmp_path: Path) -> None:
    """A row of flat crowns alike but for the tree they stand for, square to the sun."""
    surroundings = heat.surroundings(variant(sky={"sun_elevation_deg": 50.0}))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine, sc.cycles.samples = "CYCLES", 16
    sc.render.resolution_x, sc.render.resolution_y = 80, 8
    sc.render.image_settings.file_format = "OPEN_EXR"
    crown = bpy.data.materials.new("crown")
    tree = crown.node_tree
    tree.nodes.clear()
    normal = blend.combine(tree, *(surroundings.sun or (0.0, 0.0, 1.0)))
    skin = heat.canopy_skin(tree, normal, thermal.canopy(15.0), surroundings, "crown")
    blend.node(tree, "ShaderNodeOutputMaterial", {"Surface": skin})
    # Past the frame all round, so no pixel blends with the empty world.
    for i in range(12):
        bpy.ops.mesh.primitive_plane_add(size=1.0, location=(i - 5.5, 0.0, 0.0))
        bpy.context.object.scale.y = 3.0
        bpy.context.object.data.materials.append(crown)
    bpy.ops.object.camera_add(location=(0.0, 0.0, 5.0))
    sc.camera = bpy.context.object
    sc.camera.data.type, sc.camera.data.ortho_scale = "ORTHO", 10.0
    sc.render.filepath = str(tmp_path / "crowns.exr")
    bpy.ops.render.render(write_still=True)

    seen = lwir.brightness_temperature(blend.read(tmp_path / "crowns.exr")[..., 0])
    crowns_k = np.median(seen.reshape(8, 10, 8), axis=(0, 2))
    # Leuzinger & Koerner 2007: crowns run 0.3 to 2.7 K over the air. Judgement: 0.5 K
    # is past the noise.
    assert 0.5 < np.ptp(crowns_k) < 2.4


@pytest.mark.render
def test_a_leaf_its_crown_hides_from_the_sun_stays_cooler(tmp_path: Path) -> None:
    """A leaf lying flat under a low sun, with a card square to the sun beside it or
    none. The card hides three quarters of the sky around the sun, a third of the sky
    overhead. The leaf warms as rock does, to show it.
    """
    surroundings = heat.surroundings(variant(sky={"sun_elevation_deg": 20.0}))
    sun = Vector(surroundings.sun)

    def kelvin(hidden: bool) -> float:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        sc = bpy.context.scene
        sc.render.engine, sc.cycles.samples = "CYCLES", 64
        sc.render.resolution_x = sc.render.resolution_y = 8
        sc.render.image_settings.file_format = "OPEN_EXR"
        leaf = bpy.data.materials.new("leaf")
        tree = leaf.node_tree
        tree.nodes.clear()
        normal = tree.nodes.new("ShaderNodeNewGeometry").outputs["Normal"]
        skin = heat.canopy_skin(tree, normal, thermal.ROCK, surroundings, "leaf")
        blend.node(tree, "ShaderNodeOutputMaterial", {"Surface": skin})
        bpy.ops.mesh.primitive_plane_add(size=1.0)
        bpy.context.object.data.materials.append(leaf)
        if hidden:
            bpy.ops.mesh.primitive_plane_add(
                size=5.0,
                location=1.5 * sun,
                rotation=sun.to_track_quat("Z", "Y").to_euler(),
            )
        bpy.ops.object.camera_add(location=(0.0, 0.0, 5.0))
        sc.camera = bpy.context.object
        sc.camera.data.type, sc.camera.data.ortho_scale = "ORTHO", 0.5
        sc.render.filepath = str(tmp_path / f"{hidden}.exr")
        bpy.ops.render.render(write_still=True)
        radiance = blend.read(tmp_path / f"{hidden}.exr")[..., 0]
        return float(np.median(lwir.brightness_temperature(radiance)))

    open_k, hidden_k = kelvin(hidden=False), kelvin(hidden=True)
    # Judgement: by the sky overhead alone it would cool half as much.
    assert open_k > hidden_k + 1.0


@pytest.mark.render
def test_ground_the_trees_shade_stays_cooler(tmp_path: Path) -> None:
    """The camera looks down at bare rock, under a roof wider than its view or none."""
    scenario = variant(sky={"sun_elevation_deg": 50.0})
    surroundings = heat.surroundings(scenario)

    def kelvin(roofed: bool) -> float:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        sc = bpy.context.scene
        sc.render.engine = "CYCLES"
        sc.cycles.samples = 64
        sc.render.resolution_x = sc.render.resolution_y = 8
        sc.render.image_settings.file_format = "OPEN_EXR"
        bpy.ops.mesh.primitive_plane_add(size=100.0)
        rock = bpy.data.materials.new("rock")
        rock.node_tree.nodes.clear()
        normal = rock.node_tree.nodes.new("ShaderNodeNewGeometry").outputs["Normal"]
        skin = heat.ground_skin(
            rock.node_tree, normal, thermal.ROCK, surroundings, "rock"
        )
        blend.node(rock.node_tree, "ShaderNodeOutputMaterial", {"Surface": skin})
        bpy.context.object.data.materials.append(rock)
        if roofed:
            bpy.ops.mesh.primitive_plane_add(size=20.0, location=(0.0, 0.0, 5.0))
        bpy.ops.object.camera_add(location=(0.0, 0.0, 3.0))
        sc.camera = bpy.context.object
        sc.render.filepath = str(tmp_path / f"{roofed}.exr")
        bpy.ops.render.render(write_still=True)
        radiance = blend.read(tmp_path / f"{roofed}.exr")[..., 0]
        return float(np.median(lwir.brightness_temperature(radiance)))

    open_k, shaded_k = kelvin(roofed=False), kelvin(roofed=True)
    # Judgement: past the noise of a median over 64 pixels.
    assert open_k > shaded_k + 3.0
