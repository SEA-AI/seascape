import math
from collections import Counter
from collections.abc import Mapping
from contextlib import AbstractContextManager, nullcontext
from dataclasses import replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NamedTuple

import bpy
import numpy as np
import pytest
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

from seascape import angles
from seascape.blender import blend, faces, heat, land, land_heat, palms, scene, vessels
from seascape.blender import houses as houses_look
from seascape.blender.rigs import View
from seascape.config import Band, Land
from seascape.outputs.labels import horizon_px
from seascape.physics import earth, houses, lwir, terrain, thermal, trees
from tests.scenarios import variant

RADIUS_M = earth.earth_radius_m(variant().sea.refraction_k)
SUNNY = heat.surroundings(variant(sky={"sun_elevation_deg": 50.0}))


def _coast(**land: Any) -> Land:
    fields: dict[str, Any] = {
        "range_m": 800.0,
        "bearing_deg": 0.0,
        "width_m": 600.0,
        "depth_m": 200.0,
        "height_m": 20.0,
    }
    return Land(**fields | land)


def test_a_profile_of_the_ground_is_brownian() -> None:
    ground = terrain.fractal((1024, 1024), 1.0, 1024.0, np.random.default_rng(0))
    power = (np.abs(np.fft.rfft(ground, axis=0)) ** 2).mean(axis=1)
    k = np.arange(len(power))
    # Judgement: clear of the outer scale and of the grid's cut.
    band = (k >= 8) & (k <= 100)
    slope, _ = np.polyfit(np.log(k[band]), np.log(power[band]), 1)
    # Judgement: one draw's scatter.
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


def test_a_flat_clump_is_lit_from_above_and_below() -> None:
    flat = trees.SPECIES["pine"]._replace(flat=0.2)
    tree = trees.grow(flat, np.random.default_rng(0))
    leaves = tree.faces[tree.leafy, 0]
    # Judgement: a ball's normals stand half upright.
    assert np.abs(tree.normals[leaves, 2]).mean() > 0.6


def test_branches_carry_leaves_as_wide_as_the_crown() -> None:
    kind = trees.SPECIES["pine"]
    tree = trees.grow(kind, np.random.default_rng(0))
    limbs, leaves = (
        np.linalg.norm(tree.points[np.unique(tree.faces[side]), :2], axis=1)
        for side in (~tree.leafy, tree.leafy)
    )
    # Judgement: a branch reaches up to 1.25 times the outline, and as much again on
    # the side the tree leans.
    assert 0.8 * kind.crown < limbs.max() < 1.25**2 * kind.crown
    assert 0.8 * kind.crown < np.quantile(leaves, 0.98) < 1.25**2 * kind.crown
    assert tree.points[:, 2].max() == pytest.approx(1.0)


def test_a_forest_gives_up_the_lowest_ground_first() -> None:
    up_m = np.broadcast_to(np.linspace(1.0, 25.0, 100), (400, 100))
    under = terrain.wooded(up_m, 0.5, np.random.default_rng(0))
    assert under.mean() == pytest.approx(0.5, abs=0.001)
    # Judgement: with nothing stripped the two would hold about as many.
    assert under[up_m < 3.0].mean() < 0.5 * under[up_m > 12.0].mean()


def test_the_bare_shore_is_wider_in_some_coves(monkeypatch: pytest.MonkeyPatch) -> None:
    up_m = np.broadcast_to(np.linspace(1.0, 10.0, 60), (1200, 60))

    def spread(cove_m: float) -> float:
        monkeypatch.setattr(terrain, "COVE_M", cove_m)
        under = terrain.wooded(up_m, 0.5, np.random.default_rng(0))
        return under[:, :30].reshape(20, -1).mean(axis=1).std()

    # Judgement: clear of what the stands alone give a 300 m stretch.
    assert spread(300.0) > 1.3 * spread(terrain.CELL_M)


def test_every_boulder_splits_its_own_way() -> None:
    rng = np.random.default_rng(0)
    (one, faces), (other, _) = terrain.boulder(rng), terrain.boulder(rng)
    assert np.ptp(one, axis=0).max() == pytest.approx(1.0)
    assert faces.max() == len(one) - 1
    assert not np.allclose(one, other)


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


@pytest.mark.parametrize(
    ("zone", "k", "rho_c"),
    [
        pytest.param(thermal.ROCK, 2.79, 2630.0 * 775.0, id="granite"),
        pytest.param(thermal.SOIL, 0.52, 2050.0 * 1840.0, id="soil"),
        pytest.param(thermal.SHINGLE, 0.7, 1680.0 * 830.0, id="gravel"),
        pytest.param(thermal.PAVING, 1.4, 2320.0 * 880.0, id="concrete"),
        pytest.param(thermal.BRICK, 0.7, 1600.0 * 840.0, id="brick"),
        pytest.param(thermal.TIMBER, 0.12, 510.0 * 1350.0, id="pine"),
    ],
)
def test_a_solid_draws_heat_as_a_deep_solid_over_a_day(
    zone: thermal.Zone, k: float, rho_c: float
) -> None:
    """Solved by finite differences of k T'' = i omega rho c T over 3 m: its surface
    swings 1 K, its foot stays.
    """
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


def test_deep_ground_lies_at_the_balance_of_the_day_s_mean() -> None:
    env = replace(SUNNY.env, t_air_k=290.0)
    deep = replace(thermal.ROCK, u_w_m2k=1e6)
    # By hand: a half sine of sun over half the day averages 1 / pi of its peak, and
    # half of Stockholm's 6.3 K range, times sin 50 / cos 59.3, is 4.73 K.
    mean = replace(
        thermal.ROCK,
        interior="none",
        u_w_m2k=0.0,
        absorptance=thermal.ROCK.absorptance / math.pi,
        absorptance_range=(0.0, 1.0),
    )
    day = replace(env, t_air_k=290.0 - 4.73)
    ground_k, mean_k = (
        thermal.lit_temperature_k(zone, at, 0.7, 1.0)
        for zone, at in ((deep, env), (mean, day))
    )
    assert ground_k == pytest.approx(mean_k, abs=0.02)


def test_the_ground_at_night_does_not_care_how_far_the_sun_is_down() -> None:
    deep = replace(thermal.ROCK, u_w_m2k=1e6)
    dusk_k, midnight_k = (
        thermal.lit_temperature_k(
            deep, replace(SUNNY.env, sun_elevation_rad=math.radians(e)), 0.0, 1.0
        )
        for e in (-10.0, -30.0)
    )
    assert midnight_k == pytest.approx(dusk_k, abs=1e-6)


def test_every_canopy_stays_nearer_the_air_in_the_sun_than_the_ground() -> None:
    env = thermal.Environment(
        t_air_k=290.0, t_sea_k=288.0, wind_m_s=3.0, sun_elevation_rad=math.radians(50)
    )
    canopy = thermal.canopy(15.0)
    zones = [replace(canopy, absorptance=a) for a in canopy.absorptance_range]
    palest, darkest, soil, rock = (
        float(thermal.lit_temperature_k(z, env, 1.0, 0.7)) - 290.0
        for z in (*zones, thermal.SOIL, thermal.ROCK)
    )
    # Dense broadleaves run up to 5 K over the air (Leuzinger & Koerner, Agric. For.
    # Meteorol. 146 29, 2007), conifers less.
    assert 0.0 < palest < darkest < 5.0
    assert darkest < soil < rock


def _instances() -> list[tuple[bpy.types.Object, Matrix]]:
    found = bpy.context.evaluated_depsgraph_get().object_instances
    return [
        (i.instance_object.original, i.matrix_world.copy())
        for i in found
        if i.is_instance
    ]


class Plant(NamedTuple):
    kind: str
    foot: tuple[float, float, float]
    size_m: float


def _plants() -> set[Plant]:
    return {
        Plant(obj.name.split("_")[0], tuple(m.translation), m.col[2].length)
        for obj, m in _instances()
    }


def _view(y_m: float, bearing_deg: float, fisheye: bool = False) -> View:
    """A level camera on the Y axis, 10 m up and 40 deg wide."""
    lens = SimpleNamespace(fisheye=(0.0,) * 4 if fisheye else None)
    mount: Any = SimpleNamespace(camera=SimpleNamespace(lens=lens))
    turn = Matrix.Rotation(angles.yaw(bearing_deg), 4, "Z")
    level = Matrix.Rotation(math.pi / 2, 4, "X")
    return View(
        mount=mount,
        t_s=0.0,
        matrix=Matrix.Translation((0.0, y_m, 10.0)) @ turn @ level,
        angle_x_rad=math.radians(40.0),
        pixel_rad=0.001,
    )


def _in_sight(point: Vector, view: View, ground: BVHTree) -> bool:
    right, _, back = view.matrix.inverted() @ point
    toward = view.matrix.translation - point
    return (
        abs(right) <= -back * math.tan(view.angle_x_rad / 2)
        and ground.ray_cast(point, toward, toward.length)[0] is None
    )


def _grown(
    sky: dict[str, float], views: list[View] | None, **hill: float
) -> set[Plant]:
    """What stands in EO on a hill, 600 m wide and 800 m north unless `hill` says."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    coast = _coast(**{"height_m": 40.0, "tree_cover": 0.3} | hill)
    land.add_land(variant(land=[coast], sky=sky), RADIUS_M, None, views)
    return _plants()


@pytest.mark.parametrize(
    ("sky", "views", "hill"),
    [
        pytest.param(
            {},
            [_view(0.0, 0.0), _view(1600.0, 170.0)],
            {"depth_m": 400.0},
            id="two-sides",
        ),
        pytest.param(
            {"sun_elevation_deg": 5.0, "sun_bearing_deg": 270.0},
            [_view(0.0, 25.0)],
            {},
            id="low-sun-abeam",
        ),
        pytest.param(
            {"sun_elevation_deg": 3.0, "sun_bearing_deg": 270.0},
            [_view(0.0, 25.0)],
            {"range_m": 10_000.0, "width_m": 3000.0, "height_m": 10.0},
            id="low-sun-on-a-coast-below-the-horizon",
        ),
        pytest.param({}, [_view(0.0, 0.0, fisheye=True)], {}, id="fisheye"),
    ],
)
def test_no_plant_left_out_is_seen_or_shades_what_is(
    sky: dict[str, float], views: list[View], hill: dict[str, float]
) -> None:
    every, kept = _grown(sky, None, **hill), _grown(sky, views, **hill)
    island = bpy.data.objects["land_0"]
    island.modifiers.clear()
    ground = BVHTree.FromObject(island, bpy.context.evaluated_depsgraph_get())
    sun = Vector(variant(sky=sky).sky.sun_vector)

    def seen(plant: Plant) -> bool:
        """Its top, or where the top's shadow falls on dry ground."""
        points = [Vector(plant.foot) + Vector((0.0, 0.0, plant.size_m))]
        fallen = ground.ray_cast(points[0], -sun)[0]
        if fallen and fallen.z > earth.sea_z_m(fallen.x, fallen.y, RADIUS_M):
            points.append(fallen + 0.1 * sun)
        return any(_in_sight(point, view, ground) for point in points for view in views)

    left_out = every - kept
    assert kept < every
    assert not [plant for plant in left_out if seen(plant)]
    for kind in {plant.kind for plant in every}:
        shown = [p.foot for p in kept if p.kind == kind and seen(p)]
        near = KDTree(len(shown))
        for i, foot in enumerate(shown):
            near.insert(foot, i)
        near.balance()
        # Judgement: inside the two heights kept, by the ground's grid.
        assert all(
            near.find(p.foot)[2] > 1.5 * p.size_m for p in left_out if p.kind == kind
        )


def test_a_view_facing_away_plants_nothing() -> None:
    assert not _grown({}, [_view(0.0, 180.0)])


def test_a_culled_build_plants_less_and_moves_nothing() -> None:
    scenario = variant(land=[_coast(width_m=900.0, tree_cover=0.3)], objects=[])
    scene.build(scenario, "ir")
    every = _plants()
    scene.build(scenario, "ir", cull=True)
    # Judgement: half of this coast is in the frame, and some hides behind its hill.
    assert len(_plants()) < 0.75 * len(every)
    assert _plants() < every


def _wooded(name: str, found: list[tuple[bpy.types.Object, Matrix]]) -> np.ndarray:
    """1 for each of `found` that stands nearest a wooded vertex of island `name`."""
    mesh, corners = _corners(name)
    forest = faces.floats(mesh.attributes["forest"].data, "value", len(corners))
    at = np.array([m.translation for _, m in found])
    near = [np.argmin(np.linalg.norm(corners[:, :2] - p[:2], axis=1)) for p in at]
    return forest[near]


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
    # By hand: a float32 near 8 km steps by up to 1 mm.
    assert up.max() == pytest.approx(20.0, abs=1e-2)
    assert bpy.data.objects["land_0"].pass_index == 0


def test_every_seed_and_island_draws_its_own_shape() -> None:
    shapes = set()
    for seed in (0, 1):
        scene.build(variant(seed=seed, land=[_coast(tree_cover=0.0)] * 2), "eo")
        shapes |= {_corners(f"land_{i}")[1].tobytes() for i in (0, 1)}
    assert len(shapes) == 4


def test_every_seed_plants_its_own_trees() -> None:
    seeds = set()
    for seed in (0, 1):
        scene.build(variant(seed=seed, land=[_coast()]), "eo")
        planting = bpy.data.objects["land_0"].modifiers["planting"].node_group
        seeds |= {
            n.inputs["Seed"].default_value
            for n in planting.nodes
            if n.bl_idname == "GeometryNodeDistributePointsOnFaces"
        }
    trees_bushes_and_boulders = 3
    assert len(seeds) == 2 * trees_bushes_and_boulders


SKINS = ("ground", "stone", "leaf", "bark")


@pytest.mark.parametrize("band", ["eo", "ir"])
def test_land_is_seen_through_the_haze(band: Band) -> None:
    built = scene.build(variant(land=[_coast()]), band)
    assert built.cameras
    skins = [m for m in bpy.data.materials if m.name.startswith(SKINS)]
    assert {m.name.split("_")[0] for m in skins} == set(SKINS)
    for skin in skins:
        (surface,) = skin.node_tree.get_output_node("CYCLES").inputs["Surface"].links
        assert surface.from_node.name == "haze", skin.name


def test_land_glows_with_the_sun_down() -> None:
    built = scene.build(
        variant(land=[_coast()], sky={"sun_elevation_deg": -10.0}), "ir"
    )
    assert built.cameras


def test_each_island_s_canopy_settles_by_its_own_trees() -> None:
    forests = [_coast(tree_height_m=h) for h in (5.0, 40.0)]
    scene.build(variant(land=forests), "ir")
    leaves = {
        slot.material
        for i in (0, 1)
        for tree in bpy.data.collections[f"trees_{i}"].objects
        for slot in tree.material_slots
        if slot.material.name.startswith("leaf")
    }
    tables = {
        bytes(np.float32(n.image.pixels[:]))
        for leaf in leaves
        for n in leaf.node_tree.nodes
        if n.bl_idname == "ShaderNodeTexImage" and n.image.name.startswith("canopy")
    }
    palest_and_darkest = 2
    assert len(tables) == 2 * palest_and_darkest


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

    @staticmethod
    def standing(kind: str) -> list[tuple[bpy.types.Object, Matrix]]:
        return [(o, m) for o, m in _instances() if o.name.startswith(kind)]

    def test_forest_covers_its_share_of_the_ground_above_the_spray(self) -> None:
        mesh, corners = _corners("land_0")
        up = corners[:, 2] - earth.sea_z_m(*corners[:, :2].T, RADIUS_M)
        forest = faces.floats(mesh.attributes["forest"].data, "value", len(up))
        inland = up > terrain.SPRAY_M
        assert not forest[~inland].any()
        assert forest[inland].mean() == pytest.approx(0.7, abs=0.01)

    # Judgement: undergrowth strays a little past the wood, whose edge lies between a
    # vertex and the next. Strewn evenly, 0.7 would stand in it.
    @pytest.mark.parametrize(("kind", "share"), [("trees", 0.85), ("bushes", 0.8)])
    def test_the_wood_stands_in_the_forest(self, kind: str, share: float) -> None:
        found = self.standing(kind)
        assert len(found) > 1000
        assert _wooded("land_0", found[::10]).mean() > share

    def test_boulders_lie_clear_of_the_wood(self) -> None:
        found = self.standing("boulders")
        assert len(found) > 100
        assert _wooded("land_0", found[::10]).mean() < 0.2

    def test_a_wood_mixes_its_species(self) -> None:
        found = Counter(
            o.name.split("_")[2].split(".")[0] for o, _ in self.standing("trees")
        )
        assert set(found) == set(trees.WOODS["nordic"].stand)
        assert found.most_common(1)[0][0] == "pine"

    def test_trees_stand_nearly_upright_on_dry_land(self) -> None:
        found = self.standing("trees")
        roots = np.array([m.translation for _, m in found])
        up = roots[:, 2] - [earth.sea_z_m(x, y, RADIUS_M) for x, y, _ in roots]
        lean = [m.to_3x3().normalized().col[2].z for _, m in found]
        assert up.min() > terrain.SPRAY_M
        assert min(lean) > 0.998

    def test_trees_keep_apart(self) -> None:
        roots = np.array([m.translation for _, m in self.standing("trees")])
        apart = np.sort([np.linalg.norm(roots - r, axis=1) for r in roots[::20]])[:, 1]
        # By hand: a float32 near 1.5 km steps by 0.1 mm.
        assert apart.min() >= trees.SPACING * 15.0 - 0.01

    def test_trees_are_of_every_height_a_mixed_stand_has(self) -> None:
        tall = np.array([m.to_scale().z for _, m in self.standing("trees")]) / 15.0
        # By hand: uniform within 45 %, the mean of a thousand scatters by 0.8 %.
        assert tall.mean() == pytest.approx(1.0, rel=0.02)
        assert (tall.min(), tall.max()) == pytest.approx(trees.SPREAD, abs=0.02)

    def test_a_tree_s_leaves_are_leaf_and_its_limbs_bark(self) -> None:
        pine = next(o for o, _ in self.standing("trees_0_pine"))
        drawn = Counter(
            pine.material_slots[f.material_index].material.name
            for f in pine.data.polygons
        )
        assert drawn["leaf_pine"] == trees.SPECIES["pine"].leaves
        assert drawn["bark_pine"] == len(pine.data.polygons) - drawn["leaf_pine"]

    def test_a_tree_s_leaves_are_lit_from_outside(self) -> None:
        pine = next(o for o, _ in self.standing("trees_0_pine")).data
        leaves = [f for f in pine.polygons if f.material_index][::50]
        lit = np.array([pine.corner_normals[f.loop_start].vector.xy for f in leaves])
        out = np.array([f.center.xy for f in leaves])
        # Judgement: by its faces' own normals, half would.
        assert ((out * lit).sum(axis=1) > 0.0).mean() > 0.75

    def test_what_stands_on_land_is_no_target(self) -> None:
        assert {obj.pass_index for obj, _ in _instances()} == {0}


def test_a_bare_skerry_carries_boulders_no_wider_than_theirs() -> None:
    scene.build(variant(land=[_coast(tree_cover=0.0)]), "eo")
    found = _instances()
    assert len(found) > 100
    across = [max(o.dimensions) * m.to_scale().x for o, m in found]
    assert max(across) <= terrain.BOULDER_M[1] * (1 + 1e-5)


def test_each_island_grows_the_woods_it_names() -> None:
    size = {"width_m": 300.0, "depth_m": 200.0, "tree_cover": 1.0}
    lands = [
        _coast(**size, bearing_deg=0.0, woods="broadleaf"),
        _coast(**size, bearing_deg=180.0),
    ]
    scene.build(variant(land=lands), "eo")
    names = [o.name.split(".")[0].split("_") for o, _ in _instances()]
    grown = [
        {species for kind, i, species in names if (kind, i) == ("trees", island)}
        for island in "01"
    ]
    assert grown == [set(trees.WOODS[w].stand) for w in ("broadleaf", "nordic")]


def test_coasts_together_hold_no_more_undergrowth_than_memory_does() -> None:
    size = {"width_m": 3000.0, "depth_m": 1000.0, "tree_height_m": 5.0}
    ahead, astern = (
        _coast(**size, bearing_deg=b, tree_cover=1.0) for b in (0.0, 180.0)
    )
    scene.build(variant(land=[ahead, astern]), "eo")
    bushes = sum(o.name.startswith("bushes") for o, _ in _instances())
    # Judgement: past the one place in four that ground this eroded fills.
    assert 0 < bushes < trees.BUSHES_MAX / 3


@pytest.fixture(scope="module")
def village() -> SimpleNamespace:
    """A wooded coast with 200 houses, off axis, measured before a later build clears
    it.
    """
    size = {"width_m": 2200.0, "depth_m": 500.0, "height_m": 46.0, "bearing_deg": 60.0}
    scene.build(variant(land=[_coast(**size, tree_cover=1.0, houses=200)]), "eo")
    planted = {"trees": [], "bushes": [], "boulders": []}
    for thing, matrix in _instances():
        planted[thing.name.split("_")[0]].append(matrix.translation[:2])
    ground = bpy.data.objects["land_0"]
    ground.modifiers.clear()
    bpy.context.view_layer.update()
    stood = [o for o in bpy.data.objects if o.name.startswith("house_")]
    over_m = []
    for house in stood:
        for corner in {tuple(v.co) for v in house.data.vertices if v.co.z < 0.0}:
            at = house.matrix_world @ Vector(corner)
            hit, found, *_ = ground.ray_cast(Vector((*at[:2], 500.0)), (0, 0, -1))
            assert hit
            over_m.append((found.z - at.z, house.location.z - found.z))
    return SimpleNamespace(
        at=np.array([o.location for o in stood]),
        ridges=np.array([o.matrix_world.to_3x3().col[0] for o in stood]),
        labels={o.pass_index for o in stood},
        corners=_corners("land_0")[1],
        planted=planted,
        over_m=np.array(over_m),
        along=_coast(**size).R_world_land[:, 0],
    )


def test_houses_stand_apart_on_low_dry_ground(village: SimpleNamespace) -> None:
    at = village.at
    assert len(at) == 200
    assert village.labels == {0}
    up, house_up = (
        p[:, 2] - earth.sea_z_m(*p[:, :2].T, RADIUS_M) for p in (village.corners, at)
    )
    assert house_up.min() > terrain.SPRAY_M
    assert house_up.mean() < 0.75 * up[up > terrain.SPRAY_M].mean()
    apart = np.linalg.norm(at[:, None, :2] - at[None, :, :2], axis=2)
    np.fill_diagonal(apart, np.inf)
    # Judgement: the mesh's float32 rounding.
    assert apart.min() >= terrain.HOUSE_SPACING_M - 1e-3


@pytest.mark.parametrize("kind", ["trees", "bushes", "boulders"])
def test_a_yard_stays_clear(village: SimpleNamespace, kind: str) -> None:
    """The yard's edge falls somewhere within a cell of the grid."""
    roots = np.array(village.planted[kind])
    clear_m = [np.linalg.norm(roots - at, axis=1).min() for at in village.at[:, :2]]
    assert min(clear_m) > terrain.YARD_M - terrain.CELL_M


def test_a_house_on_a_slope_neither_floats_nor_sinks(village: SimpleNamespace) -> None:
    """A corner reaches just past the cell its floor is levelled on."""
    foot_m, floor_m = village.over_m.T
    assert foot_m.min() > 0.0
    assert floor_m.min() > -houses.SILL_M


def test_a_house_lies_along_its_shore(village: SimpleNamespace) -> None:
    # By hand: turns of 0.4 rad, one standard deviation, average a cosine of exp(-0.4^2
    # / 2) = 0.92.
    assert village.ridges.mean(axis=0)[:2] @ village.along > 0.85


def _flat(wooded: np.ndarray) -> np.ndarray:
    """Where 60 houses settle on level ground 1500 m by 1000 m, (60, 2)."""
    x_m, y_m = (terrain.CELL_M * np.arange(n) for n in wooded.shape)
    up_m = np.full(wooded.shape, 3.0)
    rng = np.random.default_rng(0)
    sites, _, _ = terrain.settled(x_m, y_m, up_m, wooded, 60, rng)
    i, j = np.unravel_index(sites, wooded.shape)
    return np.column_stack([x_m[i], y_m[j]])


def test_houses_gather_in_villages() -> None:
    at = _flat(np.zeros((300, 200), bool))
    apart = np.linalg.norm(at[:, None] - at[None], axis=2)
    np.fill_diagonal(apart, np.inf)
    # Clark & Evans, Ecology 35, 1954: strewn at random, the nearest lies
    # 0.5 / sqrt(density) off, 79 m here.
    assert apart.min(axis=1).mean() < 0.5 * 79.0


def test_most_houses_stand_in_the_open() -> None:
    wooded = np.zeros((300, 200), bool)
    wooded[:, ::2] = True
    at = _flat(wooded)
    row, column = np.rint(at.T / terrain.CELL_M).astype(int)
    # Judgement: evenly strewn, half would.
    assert (~wooded[row, column]).mean() > 0.75


@pytest.mark.usefixtures("empty_blend")
def test_a_roof_takes_a_roof_s_finish() -> None:
    painted = {finish.rgb for finish in houses_look.ROOFS}
    for mesh in houses_look.houses(None, np.random.default_rng(0)):
        for face in mesh.polygons:
            matte = mesh.materials[face.material_index].node_tree.nodes["Diffuse BSDF"]
            rgb = tuple(round(c, 3) for c in matte.inputs["Color"].default_value[:3])
            # Judgement: a wall stands upright, a roof slopes 45 deg at most.
            assert (rgb in painted) == (face.normal.z > 0.5)


@pytest.mark.render
@pytest.mark.usefixtures("empty_blend")
def test_houses_meet_the_sheltered_wind(tmp_path: Path) -> None:
    land.add_land(variant(land=[_coast(tree_cover=0.0, houses=1)]), RADIUS_M, SUNNY)
    (stood,) = (o for o in bpy.data.objects if o.name.startswith("house_"))
    roof = stood.data.materials[houses.Part.ROOF]
    built_k, lee_k, windy_k = (
        _kelvin(_seen(skin, tmp_path / "a.exr", across_m=2.0))
        for skin in (
            roof,
            houses_look._skin(houses_look.ROOFS[0], heat.sheltered(SUNNY)),
            houses_look._skin(houses_look.ROOFS[0], SUNNY),
        )
    )
    assert built_k == pytest.approx(lee_k, abs=0.1)
    assert built_k > windy_k + 1.0


@pytest.mark.render
@pytest.mark.usefixtures("empty_blend")
def test_a_yellow_wall_is_warmer_than_a_white_one(tmp_path: Path) -> None:
    yellow_k, white_k = (
        _kelvin(_seen(houses_look._skin(wall, SUNNY), tmp_path / "a.exr", across_m=2.0))
        for wall in houses_look.WALLS[2:4]
    )
    assert yellow_k > white_k + 1.0


def test_houses_past_the_dry_ground_are_left_out() -> None:
    x_m = y_m = terrain.CELL_M * np.arange(12)
    up_m = np.full((12, 12), -1.0)
    settled = partial(terrain.settled, x_m, y_m, wooded=up_m > 0.0, count=1000)
    sites, _, _ = settled(up_m=up_m, rng=np.random.default_rng(0))
    assert len(sites) == 0
    up_m[4:8, 4:8] = 2.0
    sites, _, _ = settled(up_m=up_m, rng=np.random.default_rng(0))
    assert 0 < len(sites) < 5
    assert (up_m.flat[sites] == 2.0).all()


def test_a_house_faces_outwards_and_ends_under_its_top() -> None:
    rng = np.random.default_rng(0)
    for _ in range(20):
        faces = [corners for _, corners in houses.shape(rng)]
        for corners in faces:
            normal = np.cross(corners[1] - corners[0], corners[2] - corners[1])
            assert (corners.mean(axis=0) - (0.0, 0.0, 1.0)) @ normal > 0.0
        assert 2.0 < np.concatenate(faces)[:, 2].max() <= houses.TALLEST_M


def test_houses_shelter_each_other_from_the_wind() -> None:
    # By hand: 8 m/s 10 m over the sea is 8 x ln(60 / z0) / ln(10 / z0) = 9.3 m/s at
    # 60 m for z0 near 0.2 mm, and among houses 9.3 x 1.386 / 4.094 = 3.15 at 4 m.
    assert thermal.sheltered_wind_m_s(8.0) == pytest.approx(3.15, abs=0.03)


def test_the_ground_does_not_jump_as_the_sun_rises() -> None:
    below, above = (
        thermal.lit_temperature_k(
            thermal.ROCK,
            replace(SUNNY.env, sun_elevation_rad=math.radians(e)),
            0.0,
            1.0,
        )
        for e in (-0.01, 0.01)
    )
    assert above == pytest.approx(below, abs=0.05)


@pytest.mark.render
@pytest.mark.usefixtures("empty_blend")
def test_the_ground_takes_no_sun_from_a_house_s_wall(tmp_path: Path) -> None:
    skin = houses_look._skin(houses_look.WALLS[0], SUNNY)
    seen = partial(_seen, skin, tmp_path / "a.exr", sky=0.0, across_m=2.0)
    open_sky, beside = seen(), seen(card=Vector((0.0, 6.0, 2.0)))
    assert _kelvin(beside) == pytest.approx(_kelvin(open_sky), abs=0.5)


def test_the_labelled_horizon_lies_behind_the_land() -> None:
    """The ridge, or a boulder on it, hides the line whatever its noise."""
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
    assert hits
    assert "sea" not in hits
    assert None not in hits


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
            # Judgement: the frame spans several ledges and turf patches, not one.
            cameras={"ir": {"hfov_deg": 2.5, "width_px": 24, "height_px": 24}},
            land=[_coast(range_m=300.0, tree_cover=cover)],
            sky={"sun_bearing_deg": 180.0, "sun_elevation_deg": 40.0},
            sea={"wind_speed_mps": 3.0},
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


SEEN_PX = 20
BARE = {land.FOREST: 0.0, land.HEIGHT: 1.5}
WOODED = BARE | {land.FOREST: 1.0}
SPLASHED = BARE | {land.HEIGHT: 0.0}
INLAND = BARE | {land.HEIGHT: 9.0}
BEACH = INLAND | {land.BEACH: 1.0}
TOWN = INLAND | {land.YARD: 1.0}


def _seen(
    material: bpy.types.Material,
    path: Path,
    ground: Mapping[str, float] = BARE,
    camera_m: float = 10.0,
    card: Vector | None = None,
    sheets: int = 1,
    across_m: float = 40.0,
    sky: float = 1.0,
) -> np.ndarray:
    """The median pixel (3,) of a level sheet of `material`, standing for `ground` all
    over, under a `sky` that bright, from `camera_m` over it or, negative, under. The
    frame is `across_m` wide, over `sheets` side by side, one more past it each way. A
    `card` that far off faces it and hides three quarters of the sky about it.
    """
    for left in list(bpy.data.objects):
        bpy.data.objects.remove(left)
    sc = bpy.context.scene
    sc.render.engine, sc.cycles.samples = "CYCLES", 16
    sc.render.resolution_x = sc.render.resolution_y = SEEN_PX
    sc.render.image_settings.file_format = "OPEN_EXR"
    sc.world = bpy.data.worlds.new("white")
    sc.world.node_tree.nodes["Background"].inputs["Color"].default_value = (sky,) * 4
    bpy.ops.mesh.primitive_plane_add(size=1.0)
    sheet = bpy.context.object.data
    bpy.data.objects.remove(bpy.context.object)
    wide_m = across_m / sheets
    for i in range(-1, sheets + 1):
        laid = bpy.data.objects.new("sheet", sheet)
        laid.location.x = (i + 0.5) * wide_m - across_m / 2
        laid.scale = (wide_m, 2.0 * across_m, 1.0)
        sc.collection.objects.link(laid)
    for name, value in ground.items():
        sheet.attributes.new(name, "FLOAT", "POINT").data.foreach_set(
            "value", [value] * len(sheet.vertices)
        )
    sheet.materials.append(material)
    if card is not None:
        bpy.ops.mesh.primitive_plane_add(
            size=10.0 / 3.0 * card.length,
            location=card,
            rotation=card.to_track_quat("Z", "Y").to_euler(),
        )
    turn = 0.0 if camera_m > 0.0 else math.pi
    bpy.ops.object.camera_add(location=(0.0, 0.0, camera_m), rotation=(turn, 0.0, 0.0))
    sc.camera = bpy.context.object
    sc.camera.data.type, sc.camera.data.ortho_scale = "ORTHO", across_m
    sc.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    return np.median(blend.read(path)[..., :3].reshape(-1, 3), axis=0)


@pytest.fixture
def level_rock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Rock without ledges, whose tilt to the sun would tell more than a test's own."""
    monkeypatch.setattr(land, "RELIEF_M", 0.0)


def _kelvin(pixel: np.ndarray) -> float:
    return float(lwir.brightness_temperature(pixel[0]))


@pytest.mark.render
@pytest.mark.usefixtures("empty_blend")
def test_the_forest_s_floor_is_greener_than_the_rock(tmp_path: Path) -> None:
    ground = land.painted().ground
    floor, rock = (_seen(ground, tmp_path / "a.exr", ground=g) for g in (WOODED, BARE))
    assert floor[1] > 1.5 * floor[2]
    assert rock[1] < 1.1 * rock[2]


@pytest.mark.render
@pytest.mark.usefixtures("empty_blend")
def test_a_shingle_shore_is_tan_then_green_then_paved(tmp_path: Path) -> None:
    ground = land.painted("shingle").ground
    beach, grass, town = (
        _seen(ground, tmp_path / "a.exr", ground=g) for g in (BEACH, INLAND, TOWN)
    )
    pixels = blend.read(tmp_path / "a.exr")
    # Judgement: some gardens, and more street.
    assert 0.05 < np.mean(pixels[..., 1] > 1.5 * pixels[..., 2]) < 0.5
    assert beach[0] > beach[1] > 1.2 * beach[2]
    assert grass[1] > 1.5 * grass[2]
    assert np.ptp(town) < 0.15 * town.max()


@pytest.mark.render
@pytest.mark.usefixtures("empty_blend")
def test_the_tides_leave_a_dark_line_on_shingle(tmp_path: Path) -> None:
    ground = land.painted("shingle").ground
    line, above = (
        _seen(ground, tmp_path / "a.exr", ground=BEACH | {land.HEIGHT: up_m})
        for up_m in (land.STRAND_M, 9.0)
    )
    assert line[1] < 0.9 * above[1]


@pytest.mark.render
@pytest.mark.usefixtures("empty_blend", "level_rock")
def test_turf_fills_some_of_the_rock_clear_of_the_waves(tmp_path: Path) -> None:
    ground = land.painted().ground
    green = []
    for height in (BARE, INLAND):
        _seen(ground, tmp_path / "a.exr", ground=height)
        seen = blend.read(tmp_path / "a.exr")
        green.append((seen[..., 1] > 1.5 * seen[..., 2]).mean())
    assert green[0] == 0.0
    # Judgement: about half of it, give or take the few hollows in view.
    assert 0.2 < green[1] < 0.8


@pytest.mark.render
@pytest.mark.usefixtures("empty_blend")
def test_ledges_are_level_but_for_the_drops_between(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    low = heat.surroundings(
        variant(sky={"sun_elevation_deg": 30.0}, sea={"wind_speed_mps": 3.0})
    )

    def seen_k() -> np.ndarray:
        _seen(land.radiating(15.0, low).ground, tmp_path / "a.exr")
        return lwir.brightness_temperature(blend.read(tmp_path / "a.exr")[..., 0])

    ledges_k = seen_k()
    monkeypatch.setattr(land, "RELIEF_M", 0.0)
    off_k = np.abs(ledges_k - seen_k())
    # Judgement: between the 0.20 that ledges give and the 0.12 of relief without steps.
    assert (off_k < 0.3).mean() > 0.16
    assert (off_k > 2.0).mean() > 0.1


@pytest.mark.render
@pytest.mark.usefixtures("empty_blend")
@pytest.mark.parametrize("shore", ["rock", "shingle"])
def test_a_shore_the_sea_splashes_is_dark(tmp_path: Path, shore: terrain.Shore) -> None:
    ground = land.painted(shore).ground
    wet, dry = (
        _seen(ground, tmp_path / "a.exr", ground=g | {land.BEACH: 1.0})
        for g in (SPLASHED, INLAND if shore == "shingle" else BARE)
    )
    # Judgement: more than the belt's share where its edge strays.
    assert 0.2 < wet[1] / dry[1] < 0.6


@pytest.mark.render
@pytest.mark.usefixtures("empty_blend")
def test_a_leaf_is_lit_the_way_it_faces_from_either_side(tmp_path: Path) -> None:
    leaf = land.radiating(15.0, SUNNY).leaf["pine"]
    above, below = (
        _kelvin(_seen(leaf, tmp_path / "a.exr", camera_m=z)) for z in (10.0, -10.0)
    )
    assert below == pytest.approx(above, abs=0.05)


@pytest.mark.render
@pytest.mark.usefixtures("empty_blend")
def test_a_palm_s_fronds_are_as_warm_from_either_side(tmp_path: Path) -> None:
    """The dead ones, dry wood in the sun, warmer than the living."""
    (dead, dead_under), (living, living_under) = (
        [_kelvin(_seen(skin, tmp_path / "a.exr", camera_m=z)) for z in (10.0, -10.0)]
        for skin in palms.palm_skins("date", SUNNY)
    )
    assert dead_under == pytest.approx(dead, abs=0.05)
    assert living_under == pytest.approx(living, abs=0.05)
    assert dead > living + 0.5


@pytest.mark.render
@pytest.mark.usefixtures("empty_blend")
def test_bark_stays_cooler_than_the_sunny_leaf(tmp_path: Path) -> None:
    look = land.radiating(15.0, SUNNY)
    leaf, bark = (
        _kelvin(_seen(skin["pine"], tmp_path / "a.exr"))
        for skin in (look.leaf, look.bark)
    )
    assert leaf > bark + 0.5


@pytest.mark.render
@pytest.mark.usefixtures("empty_blend", "level_rock")
def test_ground_a_forest_shades_stays_cooler(tmp_path: Path) -> None:
    look = land.radiating(15.0, SUNNY)
    open_k, shaded_k = (
        _kelvin(
            _seen(look.stone, tmp_path / "a.exr", camera_m=3.0, card=z, across_m=0.5)
        )
        for z in (None, Vector((0.0, 0.0, 5.0)))
    )
    # Judgement: past the noise of a median over 400 pixels.
    assert open_k > shaded_k + 3.0


@pytest.mark.render
@pytest.mark.usefixtures("empty_blend", "level_rock")
def test_a_forest_s_shade_reaches_as_far_as_its_trees_are_tall(tmp_path: Path) -> None:
    low_k, tall_k = (
        _kelvin(
            _seen(
                land.radiating(tall_m, SUNNY).stone,
                tmp_path / "a.exr",
                camera_m=3.0,
                card=Vector((0.0, 0.0, 20.0)),
                across_m=0.5,
            )
        )
        for tall_m in (5.0, 15.0)
    )
    # Judgement: past the noise of a median over 400 pixels.
    assert low_k > tall_k + 1.0


@pytest.mark.render
@pytest.mark.usefixtures("empty_blend")
def test_ground_a_forest_hides_from_the_night_sky_stays_warmer(tmp_path: Path) -> None:
    """It mirrors a black sky, or what it mirrors of the card would tell too."""
    night = heat.surroundings(variant(sky={"sun_elevation_deg": -20.0}))
    ground = land.radiating(15.0, night).ground
    open_k, hidden_k = (
        _kelvin(
            _seen(
                ground,
                tmp_path / "a.exr",
                ground=WOODED,
                camera_m=3.0,
                card=card,
                across_m=0.5,
                sky=0.0,
            )
        )
        for card in (None, Vector((0.0, 0.0, 5.0)))
    )
    assert hidden_k > open_k + 0.5


@pytest.mark.render
@pytest.mark.usefixtures("empty_blend", "level_rock")
@pytest.mark.parametrize(
    ("shore", "ground", "zone", "lee"),
    [
        pytest.param("rock", WOODED, thermal.SOIL, True, id="floor"),
        pytest.param("rock", BARE, thermal.ROCK, False, id="rock"),
        pytest.param("shingle", BEACH, thermal.SHINGLE, False, id="shingle"),
        pytest.param("shingle", TOWN, thermal.PAVING, True, id="paving"),
    ],
)
def test_ground_warms_as_what_it_is_in_the_wind_it_meets(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    shore: terrain.Shore,
    ground: Mapping[str, float],
    zone: thermal.Zone,
    lee: bool,
) -> None:
    """Under a sky about as bright, so little hangs on how much of it each mirrors."""
    monkeypatch.setattr(land, "VERGES", -1.0)
    windy = heat.surroundings(
        variant(sky={"sun_elevation_deg": 50.0}, sea={"wind_speed_mps": 8.0})
    )
    look = land.radiating(15.0, windy, shore).ground
    warm = lwir.band_radiance(290.0)
    seen_k = _kelvin(_seen(look, tmp_path / "a.exr", ground=ground, sky=warm))
    env = (heat.sheltered(windy) if lee else windy).env
    expected_k = thermal.lit_temperature_k(zone, env, math.sin(math.radians(50.0)), 1.0)
    # Judgement: its patches and cracks move the median by less.
    assert seen_k == pytest.approx(expected_k, abs=1.0)


@pytest.mark.render
@pytest.mark.usefixtures("empty_blend", "level_rock")
def test_turf_in_the_open_meets_the_sea_s_wind(tmp_path: Path) -> None:
    windy = heat.surroundings(
        variant(sky={"sun_elevation_deg": 50.0}, sea={"wind_speed_mps": 8.0})
    )
    looks = land.painted(), land.radiating(15.0, windy)
    seen = []
    for look, sky in zip(looks, (1.0, lwir.band_radiance(290.0)), strict=True):
        _seen(look.ground, tmp_path / "a.exr", ground=INLAND, sky=sky)
        seen.append(blend.read(tmp_path / "a.exr"))
    turf = seen[0][..., 1] > 1.5 * seen[0][..., 2]
    turf_k = np.median(lwir.brightness_temperature(seen[1][..., 0][turf]))
    expected_k = thermal.lit_temperature_k(
        thermal.SOIL, windy.env, math.sin(math.radians(50.0)), 1.0
    )
    # Judgement: its patches and cracks move the median by less.
    assert turf_k == pytest.approx(expected_k, abs=1.0)


@pytest.mark.render
@pytest.mark.usefixtures("empty_blend", "level_rock")
def test_the_patches_dark_in_eo_are_the_warm_ones(tmp_path: Path) -> None:
    noon = heat.surroundings(variant(sky={"sun_elevation_deg": 89.0}))
    looks = land.painted(), land.radiating(15.0, noon)
    seen = []
    for look in looks:
        _seen(look.ground, tmp_path / "a.exr", ground=WOODED, across_m=8.0)
        seen.append(blend.read(tmp_path / "a.exr")[..., 0].ravel())
    # Judgement: the ledges' tilt blurs both to -0.45; patches of their own would give
    # 0.
    assert np.corrcoef(np.array(seen))[0, 1] < -0.3


@pytest.mark.render
@pytest.mark.usefixtures("empty_blend")
def test_no_two_stands_are_as_warm(tmp_path: Path) -> None:
    """A row of flat crowns, each in a stand of its own."""
    leaf = land.radiating(15.0, SUNNY).leaf["pine"]
    _seen(leaf, tmp_path / "a.exr", sheets=10, across_m=1700.0)
    seen = lwir.brightness_temperature(blend.read(tmp_path / "a.exr")[..., 0])
    crowns_k = np.median(seen.reshape(SEEN_PX, 10, -1), axis=(0, 2))
    # Leuzinger & Koerner 2007: crowns run 0.3 to 2.7 K over the air. Judgement: 0.5 K
    # is past the noise.
    assert 0.5 < np.ptp(crowns_k) < 2.4


@pytest.mark.parametrize("elevation_deg", [30.0, 89.0])
@pytest.mark.render
@pytest.mark.usefixtures("empty_blend")
def test_a_leaf_in_the_open_warms_by_all_the_sun_that_reaches_it(
    elevation_deg: float, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The darkest tree's leaf gets twice its stand's mean sun, more than there is."""
    canopy = thermal.canopy(15.0)
    darkest = canopy.absorptance_range[1]
    dark = replace(canopy, absorptance=darkest, absorptance_range=(darkest, darkest))
    monkeypatch.setattr(thermal, "canopy", lambda _: dark)
    sunny = heat.surroundings(variant(sky={"sun_elevation_deg": elevation_deg}))
    leaf = land.radiating(15.0, sunny).leaf["pine"]
    seen = _seen(leaf, tmp_path / "a.exr", sky=0.0)[0] / dark.emissivity
    facing = math.sin(math.radians(elevation_deg))
    warmest_k = thermal.lit_temperature_k(dark, sunny.env, facing / darkest, 1.0)
    assert lwir.brightness_temperature(seen) == pytest.approx(warmest_k, abs=0.1)


@pytest.mark.render
@pytest.mark.usefixtures("empty_blend")
def test_a_tree_is_toned_like_its_neighbours_but_not_the_same(tmp_path: Path) -> None:
    tone = bpy.data.materials.new("tone")
    tree = tone.node_tree
    glow = blend.node(
        tree, "ShaderNodeEmission", {"Color": land_heat.tree_tone(tree).socket}
    )
    tree.links.new(glow.outputs[0], tree.nodes["Material Output"].inputs["Surface"])
    scatter = []
    for across_m in (1.0, 1700.0):
        _seen(tone, tmp_path / "a.exr", sheets=10, across_m=across_m)
        seen = blend.read(tmp_path / "a.exr")[..., 0].reshape(SEEN_PX, 10, -1)
        scatter.append(np.median(seen, axis=(0, 2)).std())
    # Judgement: with no stands the two would scatter alike, and with nothing else to a
    # tree its neighbours would not scatter.
    assert 0.1 * scatter[1] < scatter[0] < 0.6 * scatter[1]


@pytest.mark.render
@pytest.mark.usefixtures("empty_blend")
def test_the_tree_brightest_in_eo_is_the_coolest(tmp_path: Path) -> None:
    looks = land.painted(), land.radiating(15.0, SUNNY)
    seen = []
    for look in looks:
        _seen(look.leaf["pine"], tmp_path / "a.exr", sheets=10, across_m=1700.0)
        sheets = blend.read(tmp_path / "a.exr")[..., 0].reshape(SEEN_PX, 10, -1)
        seen.append(np.median(sheets, axis=(0, 2)))
    assert np.corrcoef(np.array(seen))[0, 1] < -0.9


@pytest.mark.render
@pytest.mark.usefixtures("empty_blend")
def test_a_leaf_its_crown_hides_from_the_sun_stays_cooler(tmp_path: Path) -> None:
    """A card square to a low sun hides three quarters of the sky around the sun, and a
    third of the sky overhead.
    """
    low = heat.surroundings(variant(sky={"sun_elevation_deg": 20.0}))
    leaf = land.radiating(15.0, low).leaf["pine"]
    sun = Vector(low.sun)
    open_k, hidden_k = (
        _kelvin(_seen(leaf, tmp_path / "a.exr", card=card, across_m=0.5))
        for card in (None, 1.5 * sun)
    )
    # Judgement: 0.3 K, well past the 0.1 K the sky overhead's shade makes.
    assert open_k > hidden_k + 0.3


@pytest.mark.render
def test_shade_leaves_a_stand_as_warm_on_the_whole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A canopy's absorptance is its stand's mean, shade included. The sun is abeam."""

    def kelvin() -> float:
        scenario = variant(
            rig={"height_m": 6.0},
            cameras={"ir": {"hfov_deg": 2.0, "width_px": 48, "height_px": 12}},
            land=[_coast(range_m=300.0, height_m=5.0, tree_cover=1.0)],
            sky={"sun_bearing_deg": 90.0, "sun_elevation_deg": 40.0},
        )
        built = scene.build(scenario, "ir")
        sc = bpy.context.scene
        sc.camera = built.cameras["bow_ir"]
        sc.render.resolution_x, sc.render.resolution_y = 48, 12
        sc.cycles.samples = 16
        sc.render.filepath = str(tmp_path / "a.exr")
        bpy.ops.render.render(write_still=True)
        above_the_shore = blend.read(tmp_path / "a.exr")[7:, :, 0]
        return float(np.mean(lwir.brightness_temperature(above_the_shore)))

    def evenly(tree: bpy.types.NodeTree, *_: object) -> bpy.types.NodeSocket:
        return blend.scalar(tree, "ADD", land_heat.CANOPY_OPEN, 0.0)

    shaded_k = kelvin()
    monkeypatch.setattr(land_heat, "open_sky", evenly)
    # Judgement: counted twice, the shade cools the stand by 0.29 K, which this must
    # see.
    assert shaded_k == pytest.approx(kelvin(), abs=0.2)
