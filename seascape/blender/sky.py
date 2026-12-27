"""The world: the sky each band sees, its sun, and the haze between."""

import math

import bpy
import cv2
import numpy as np
from mathutils import Vector

from seascape.assets import download, skies
from seascape.blender import sea
from seascape.blender.blend import (
    SUN,
    Num,
    clamped,
    curve_image,
    drive,
    lookup,
    mix_shader,
    node,
    pixels,
    scalar,
    separate,
    texels,
    value,
    vector,
)
from seascape.config import (
    Band,
    Sky,
)
from seascape.physics import aerosol, lwir, solar
from seascape.physics.colour import LUMINANCE

# Judgement: nearer than a lens is to anything it sees.
HAZE_NEAR_M = 0.1

THERMAL_SKY_PX = 2048

# Judgement: a texel of 0.09 degrees, a sixth of the sun's disc. At 2048 land renders
# about 10 % grainier; at a photo's own 8K Cycles spends a second an image on the map.
LIGHT_MAP_PX = 4096

# IAU 2015 Resolution B3's solar radius, 6.957e8 m, at 1 au: a semi-diameter of 16
# arcminutes.
SUN_DIAMETER_DEG = 32.0 / 60.0

# Judgement: a texel of 0.18 degrees, 2 m on a cloud base 660 m overhead.
SHADOWS_PX = 2048


def add_world(sky: Sky, band: Band) -> bpy.types.World:
    """The world `band` sees.

    With a nonzero `sun_threshold`, EEVEE turns world light above it into a sun a mirror
    cannot see.
    """
    world = bpy.data.worlds.new("sky")
    world.sun_threshold = 0.0
    tree = world.node_tree
    if band == "ir":
        return _thermal_sky(world, sky)
    background = tree.nodes["Background"].inputs["Color"]
    ray = tree.nodes.new("ShaderNodeTexCoord").outputs["Generated"]
    if sky.hdri is not None:
        world.cycles.sampling_method = "MANUAL"
        world.cycles.sample_map_resolution = LIGHT_MAP_PX
        if sky.fog_weight:
            colour = _fogged_photo(tree, sky, ray, sky.sun_transmittance)
        else:
            colour = _photo(tree, sky, ray)
        tree.links.new(colour, background)
        if sky.sun_diffuse_fraction is not None:
            _add_hidden_sun(sky)
        return world
    node = _sky_texture(tree, sky)
    for prop in SUN:
        world[prop] = getattr(node, prop)
        drive(node, prop, "sky", world, sky=f'["{prop}"]')
    for prop in SUN[:2]:
        world.id_properties_ui(prop).update(subtype="ANGLE")
    if not sky.fog_weight:
        tree.links.new(node.outputs["Color"], background)
        return world
    clear = _clear_eo(tree, sky, world, ray)
    disc = vector(tree, "SUBTRACT", node.outputs["Color"], clear)
    kept = value(tree, "fog_sun", sky.sun_transmittance)
    drive(
        kept,
        "default_value",
        f"exp(-{aerosol.fog_beam_depth(sky.visibility_km)!r} / max(sin(e), 1e-6))",
        world,
        e=f'["{SUN[0]}"]',
    )
    dome = _misted(tree, sky, clear, _clear_eo(tree, sky, world, _horizon(tree, ray)))
    sun = vector(tree, "SCALE", disc, kept)
    tree.links.new(vector(tree, "ADD", dome, sun), background)
    return world


def _add_hidden_sun(sky: Sky) -> None:
    """The sun a photo's cloud hides, shown to camera rays, from which Blender hides a
    new Sun.
    """
    assert sky.sun_diffuse_fraction is not None
    assert sky.sun_elevation_deg is not None
    diffuse = sky.photo.diffuse_irradiance
    assert diffuse is not None
    beam = solar.beam_normal(
        diffuse, sky.sun_diffuse_fraction, math.radians(sky.sun_elevation_deg)
    )
    light = bpy.data.lights.new("sun", "SUN")
    light.angle = math.radians(SUN_DIAMETER_DEG)
    light.energy = beam * sky.sun_transmittance
    sun = bpy.data.objects.new("sun", light)
    sun.visible_camera = True
    sun.rotation_euler = Vector(sky.sun_vector).to_track_quat("Z", "Y").to_euler()
    bpy.context.scene.collection.objects.link(sun)


def _fogged_photo(
    tree: bpy.types.NodeTree,
    sky: Sky,
    direction: bpy.types.NodeSocket,
    sun_kept: float,
) -> bpy.types.NodeSocket:
    """The photo misted, its sun's disc keeping some of itself. A sun behind cloud
    greys with it.

    Args:
        tree: The world, or the haze group.
        sky: Whose photo, fog and sun.
        direction: The ray, in world axes: X east, Y north, Z up.
        sun_kept: The share of the sun's disc the result keeps, whatever the mist
            would; 0 drops it.
    """
    colour = _photo(tree, sky, direction)
    horizon = _photo(tree, sky, _horizon(tree, direction))
    misted = _misted(tree, sky, colour, horizon)
    extra = sun_kept - (1.0 - sky.fog_weight)
    floor = sky.photo.sun_floor
    if floor is None or not extra:
        return misted
    unit = vector(tree, "NORMALIZE", direction)
    toward = vector(tree, "DOT_PRODUCT", unit, sky.sun_vector)
    near = scalar(tree, "GREATER_THAN", toward, math.cos(math.radians(skies.DISC_DEG)))
    luminance = vector(tree, "DOT_PRODUCT", colour, LUMINANCE)
    bright = scalar(tree, "GREATER_THAN", luminance, floor)
    disc = scalar(tree, "MULTIPLY", near, bright, name="photo_disc")
    sun = vector(tree, "SCALE", colour, scalar(tree, "MULTIPLY", disc, extra))
    return vector(tree, "ADD", misted, sun)


def _clear_eo(
    tree: bpy.types.NodeTree,
    sky: Sky,
    world: bpy.types.World,
    direction: bpy.types.NodeSocket,
) -> bpy.types.NodeSocket:
    """The Sky Texture without its sun disc in `direction`, its sun the world's.

    The sun disc disables the Vector input, and a link to it is then ignored.
    """
    node = _sky_texture(tree, sky)
    for prop in SUN:
        drive(node, prop, "sky", world, sky=f'["{prop}"]')
    node.sun_disc = False
    tree.links.new(direction, node.inputs["Vector"])
    return node.outputs["Color"]


def _horizon(
    tree: bpy.types.NodeTree, direction: bpy.types.NodeSocket
) -> bpy.types.NodeSocket:
    """The horizon under or over `direction`."""
    flat = vector(tree, "MULTIPLY", direction, (1.0, 1.0, 0.0))
    return vector(tree, "NORMALIZE", flat)


def _misted(
    tree: bpy.types.NodeTree,
    sky: Sky,
    colour: bpy.types.NodeSocket,
    horizon: bpy.types.NodeSocket,
) -> bpy.types.NodeSocket:
    """`colour` moved `Sky.fog_weight` of the way to the fog's grey of `horizon`."""
    grey = _grey(tree, horizon)
    if sky.fog_weight == 1.0:
        return grey
    toward = vector(tree, "SUBTRACT", grey, colour)
    return vector(tree, "ADD", colour, vector(tree, "SCALE", toward, sky.fog_weight))


def _grey(
    tree: bpy.types.NodeTree, colour: bpy.types.NodeSocket
) -> bpy.types.NodeSocket:
    """Fog's sky, from the clear sky at the horizon ahead.

    Judgement: fog drops scatter the visible without colour and many times over. Its
    brightness is the clear horizon's, which the haze fades every target into, so fog
    and sky meet without a seam.

    Args:
        tree: The world, or the haze group.
        colour: The clear sky's RGB at the horizon ahead; its luminance is the grey.
    """
    return node(tree, "ShaderNodeRGBToBW", {"Color": colour}).outputs["Val"]


def _photo(
    tree: bpy.types.NodeTree, sky: Sky, direction: bpy.types.NodeSocket
) -> bpy.types.NodeSocket:
    """`sky`'s photo in `direction`, its sun turned to `sky.sun_bearing_deg`."""
    return _turned(tree, _photo_image(sky), sky.photo_turn_rad, direction)


def _photo_image(sky: Sky) -> bpy.types.Image:
    photo = sky.photo
    assert sky.hdri is not None
    return bpy.data.images.load(
        str(download(sky.hdri, photo.url, photo.sha256)), check_existing=True
    )


def _turned(
    tree: bpy.types.NodeTree,
    image: bpy.types.Image,
    turn_rad: float,
    direction: bpy.types.NodeSocket,
) -> bpy.types.NodeSocket:
    """`image`, laid out as a photographed sky, in `direction`, turned by `turn_rad`."""
    turn = node(
        tree,
        "ShaderNodeMapping",
        {"Rotation": (0.0, 0.0, turn_rad), "Vector": direction},
    )
    environment = node(
        tree,
        "ShaderNodeTexEnvironment",
        {"Vector": turn.outputs["Vector"]},
        image=image,
    )
    return environment.outputs["Color"]


def _sky_texture(tree: bpy.types.NodeTree, sky: Sky) -> bpy.types.Node:
    """Haze is `aerosol_density`: `turbidity` is silently ignored by the scattering
    models.
    """
    assert sky.sun_elevation_deg is not None
    # Its aerosol stays at Blender's default: more darkens its horizon, where maritime
    # aerosol, nearly non-absorbing and grey across the visible (Hess et al. 1998),
    # whitens it. `visibility_km` hazes what is in front of it.
    texture = tree.nodes.new("ShaderNodeTexSky")
    texture.sky_type = "MULTIPLE_SCATTERING"
    texture.sun_elevation = math.radians(sky.sun_elevation_deg)
    texture.sun_rotation = math.radians(sky.sun_bearing_deg)
    return texture


def add_air(sky: Sky, band: Band, far_m: float) -> None:
    """The haze, then the clouds' shadows: a hazed cloud would dim all the light
    through it.
    """
    add_haze(sky, band, far_m)
    if band == "eo" and sky.casts_cloud_shadows:
        add_cloud_shadows(sky, far_m)


def add_haze(sky: Sky, band: Band, far_m: float) -> None:
    """Koschmieder's airlight, in every surface: a ray keeps exp(-optical depth) of the
    light it brings back and takes the rest from the sky ahead of it, no lower than the
    horizon. That sky is constant along the ray, so the mix is exact over its length,
    and hazing a ray to the sky would change nothing: the world has none.

    EO's extinction is uniform. LWIR's optical depth grows slower than the path.
    """
    if band == "eo" and not sky.extinction_per_m:
        return
    group = bpy.data.node_groups.new("haze", "ShaderNodeTree")
    for in_out in ("INPUT", "OUTPUT"):
        group.interface.new_socket(
            "Shader", in_out=in_out, socket_type="NodeSocketShader"
        )
    geometry = group.nodes.new("ShaderNodeNewGeometry")
    ahead = vector(
        group, "SCALE", geometry.outputs["Incoming"], -1.0, name="haze_ahead"
    )
    horizon = vector(group, "MAXIMUM", ahead, (-1.0, -1.0, 0.0), name="haze_horizon")
    airlight = node(group, "ShaderNodeEmission", name="haze_airlight")
    group.links.new(_sky_ahead(group, sky, band, horizon), airlight.inputs["Color"])
    depth = _optical_depth(group, sky, band, far_m)
    kept = (Num(group, depth) * -1.0).op("EXPONENT")
    unlit = node(group, "NodeGroupInput").outputs["Shader"]
    shader = mix_shader(group, (1.0 - kept), unlit, airlight.outputs["Emission"])
    shader.node.name = "haze_mix"
    if band == "ir":
        shader = _less_sky(group, sky, ahead, shader)
    node(group, "NodeGroupOutput", {"Shader": shader})
    for material in bpy.data.materials:
        haze(material)


def add_cloud_shadows(sky: Sky, far_m: float) -> None:
    """The photo's clouds, laid out flat at their base, where the photo's camera, at the
    origin, sees them. They hide the sun's disc and pass every other ray: the photo
    already holds the light of the rest of the sky. Diffuse rays miss them: the few that
    find the disc through a thin cloud speckle the frame.

    Args:
        sky: Its photo, sun and cloud base.
        far_m: The farthest surface they shade.
    """
    assert sky.sun_elevation_deg is not None
    photo = _photo_image(sky)
    rgb = pixels(photo)[::-1, :, :3]
    shape = (SHADOWS_PX, SHADOWS_PX // 2)
    share = skies.cloud(cv2.resize(rgb, shape, interpolation=cv2.INTER_AREA), sky.photo)
    material = bpy.data.materials.new("clouds")
    tree = material.node_tree
    tree.nodes.clear()
    geometry = tree.nodes.new("ShaderNodeNewGeometry").outputs
    hiding = skies.shading(share, sky.photo)[::-1]
    overhead = curve_image("cloud_shadows", hiding, float_buffer=False)
    hidden = _turned(tree, overhead, sky.photo_turn_rad, geometry["Position"])
    back = vector(tree, "DOT_PRODUCT", geometry["Incoming"], sky.sun_vector)
    sunward = Num(tree, back).op("LESS_THAN", -math.cos(math.radians(skies.DISC_DEG)))
    passed = 1.0 - sunward * Num(tree, hidden)
    clear = node(tree, "ShaderNodeBsdfTransparent", {"Color": passed.socket})
    node(tree, "ShaderNodeOutputMaterial", {"Surface": clear.outputs["BSDF"]})
    mesh = bpy.data.meshes.new("clouds")
    reach_m = far_m + sky.cloud_base_m / math.tan(math.radians(sky.sun_elevation_deg))
    around = ((-1, -1), (1, -1), (1, 1), (-1, 1))
    corners = [(x * reach_m, y * reach_m, sky.cloud_base_m) for x, y in around]
    mesh.from_pydata(corners, [], [(0, 1, 2, 3)])
    mesh.materials.append(material)
    clouds = bpy.data.objects.new("clouds", mesh)
    clouds.visible_camera = clouds.visible_diffuse = False
    clouds.display_type = "BOUNDS"
    bpy.context.scene.collection.objects.link(clouds)


def haze(material: bpy.types.Material) -> None:
    """Put the build's haze between a material's surface and its output. `build` does
    it for every material it makes; one made after is seen through clear air.

    Not a light, though the airlight emits: each light sample would run the whole shader
    for what the rays that hit it already bring back.

    Args:
        material: Hazed once; a second call changes nothing.
    """
    group = bpy.data.node_groups.get("haze")
    tree = material.node_tree
    if group is None or tree is None:
        return
    output = tree.get_output_node("CYCLES")
    if output is None or not output.inputs["Surface"].links:
        return
    seen = _opaque(output.inputs["Surface"])
    if getattr(seen.links[0].from_node, "node_tree", None) == group:
        return
    wrapper = node(tree, "ShaderNodeGroup", name="haze", node_tree=group)
    tree.links.new(seen.links[0].from_socket, wrapper.inputs["Shader"])
    tree.links.new(wrapper.outputs["Shader"], seen)
    material.cycles.emission_sampling = "NONE"


def _opaque(surface: bpy.types.NodeSocket) -> bpy.types.NodeSocket:
    """The input that holds what a surface shows of itself. Through its holes a ray
    meets what is behind, whose own haze counts the whole path.
    """
    mix = surface.links[0].from_node
    if mix.bl_idname != "ShaderNodeMixShader" or not mix.inputs["Shader"].links:
        return surface
    first = mix.inputs["Shader"].links[0].from_node
    clear = first.bl_idname == "ShaderNodeBsdfTransparent"
    return mix.inputs["Shader_001"] if clear else surface


def _sky_ahead(
    tree: bpy.types.NodeTree, sky: Sky, band: Band, direction: bpy.types.NodeSocket
) -> bpy.types.NodeSocket:
    """The band's sky in `direction`."""
    if band == "ir":
        return _ir_sky(tree, sky, direction)
    if sky.hdri is not None:
        if sky.fog_weight:
            return _fogged_photo(tree, sky, direction, 0.0)
        return _photo(tree, sky, direction)

    def clear(toward: bpy.types.NodeSocket) -> bpy.types.NodeSocket:
        colour = _clear_eo(tree, sky, bpy.context.scene.world, toward)
        colour.node.name = "haze_sky"
        return colour

    if not sky.fog_weight:
        return clear(direction)
    return _misted(tree, sky, clear(direction), clear(_horizon(tree, direction)))


def _haze_ranges_m(far_m: float) -> np.ndarray:
    """Texel centres of the LWIR depth table, log-spaced out to the far plane."""
    return HAZE_NEAR_M * (far_m / HAZE_NEAR_M) ** texels()


def _optical_depth(
    tree: bpy.types.NodeTree, sky: Sky, band: Band, far_m: float
) -> bpy.types.NodeSocket:
    """The band's optical depth over the ray that reached the shading point.

    Limitation: exact along camera rays. LWIR takes a secondary ray, the sea reflected
    in a hull's paint, as if it ran straight out from the camera, ending at the shading
    point's distance; its true start needs the path's length so far, which a shader
    cannot read.
    """
    light_path = tree.nodes.new("ShaderNodeLightPath")
    secondary = scalar(tree, "SUBTRACT", 1.0, light_path.outputs["Is Camera Ray"])
    distance = tree.nodes.new("ShaderNodeCameraData").outputs["View Distance"]
    start = scalar(
        tree,
        "MULTIPLY",
        scalar(tree, "SUBTRACT", distance, light_path.outputs["Ray Length"]),
        secondary,
        name="haze_start",
    )
    if band == "eo":
        path = scalar(tree, "SUBTRACT", distance, start)
        return scalar(tree, "MULTIPLY", path, sky.extinction_per_m, name="haze_beta")
    ranges = _haze_ranges_m(far_m)
    image = curve_image(
        "haze_depth",
        lwir.path_optical_depth(
            ranges, sky.visibility_km, sky.atmosphere, sky.haze_type
        ),
    )
    span = far_m / HAZE_NEAR_M

    def at(range_m: bpy.types.NodeSocket) -> bpy.types.NodeSocket:
        """Clamped, as Blender's log of a negative is 0, a range inside the table."""
        texel = Num(tree, range_m).op("MAXIMUM", HAZE_NEAR_M).op("LOGARITHM", span)
        return lookup(tree, image, (texel - math.log(HAZE_NEAR_M, span)))

    behind = scalar(tree, "MULTIPLY", at(start), secondary)
    return scalar(tree, "SUBTRACT", at(distance), behind)


def _sky_image(sky: Sky) -> bpy.types.Image:
    """`lwir.sky_radiance` baked against sin(elevation) at texel centres, which is what
    the shader samples.

    A world shader's ray direction is a unit vector, so its Z is already sin(elevation)
    and no arcsine node is needed. Below the horizon Z is clamped to 0, where the curve
    holds at its first texel.
    """
    if (baked := bpy.data.images.get("sky_radiance")) is not None:
        return baked
    return curve_image("sky_radiance", _table_sky(sky, _curve_elevation()))


def _curve_elevation() -> np.ndarray:
    """The elevation at each texel centre of a curve baked against sin(elevation)."""
    return np.arcsin(texels())


def _table_sky(sky: Sky, elevation: np.ndarray) -> np.ndarray:
    """`lwir.sky_radiance` at `elevation`, through the aerosol."""
    radiance = lwir.sky_radiance(elevation, sky.t_air_k, sky.atmosphere)
    return _hazed(sky, radiance, elevation)


def _hazed(sky: Sky, radiance: np.ndarray, elevation: np.ndarray) -> np.ndarray:
    return aerosol.sky_radiance(
        radiance,
        elevation,
        sky.visibility_km,
        sky.t_air_k,
        sky.atmosphere,
        sky.haze_type,
    )


def cloud_fraction(sky: Sky) -> float:
    """The share of a horizontal surface's sky the photo's cloud covers, 0 under a
    Sky Texture. Bakes the cloud images if the world has not.
    """
    if sky.hdri is None:
        return 0.0
    _, image = _cloud_images(sky)
    return image["cloud_fraction"]


def _cloud_images(sky: Sky) -> tuple[bpy.types.Image, bpy.types.Image]:
    """The photo's cloud share at its own resolution, and `lwir.cloudy_sky_radiance`
    under it at THERMAL_SKY_PX, both laid out as the photo.
    """
    if (baked := bpy.data.images.get("cloudy_sky_radiance")) is not None:
        return bpy.data.images["cloud_share"], baked
    photo = _photo_image(sky)
    rgba = pixels(photo)
    bpy.data.images.remove(photo)
    share = skies.cloud(rgba[::-1, :, :3], sky.photo)[::-1]
    share_image = curve_image("cloud_share", share, float_buffer=False)
    h, w = share.shape
    f = max(1, w // THERMAL_SKY_PX)
    cloud = cv2.resize(share, (w // f, h // f), interpolation=cv2.INTER_AREA)
    rows = cloud.shape[0]
    elevation = np.radians(texels(rows) * 180.0 - 90.0)
    clear = _table_sky(sky, elevation)[:, None]
    excess = _cloud_excess(sky, elevation)[:, None]
    image = curve_image("cloudy_sky_radiance", clear + cloud * excess)
    curve_image("cloud_excess", _cloud_excess(sky, _curve_elevation()))
    up = elevation > 0
    weight = np.sin(elevation[up]) * np.cos(elevation[up])
    fraction = weight @ cloud[up].mean(axis=1) / weight.sum()
    # By hand: a weighted mean of values in [0, 1] can round past 1.
    image["cloud_fraction"] = float(np.clip(fraction, 0.0, 1.0))
    return share_image, image


def _cloudy_sky(
    tree: bpy.types.NodeTree, sky: Sky, direction: bpy.types.NodeSocket
) -> bpy.types.NodeSocket:
    """The photo's sky along a ray: radiance is affine in the cloud share, so the
    clear sky plus the share of what a whole cloud adds.

    Args:
        tree: The IR world, or the haze group.
        sky: Its photo gives the cloud share.
        direction: The ray, a unit vector in world axes: X east, Y north, Z up.
    """
    share_image, _ = _cloud_images(sky)
    share = _turned(tree, share_image, sky.photo_turn_rad, direction)
    share.node.interpolation = "Cubic"
    up = _sin_elevation(tree, direction)
    excess = lookup(tree, _cloud_excess_image(sky), up)
    return Num(tree, share).madd(excess, lookup(tree, _sky_image(sky), up)).socket


def _cloud_excess(sky: Sky, elevation: np.ndarray) -> np.ndarray:
    """What a whole cloud of the photo's genus adds to the hazed clear sky at
    `elevation`.
    """
    if sky.photo.cloud_genus == "cirrus":
        whole = lwir.cirrus_sky_radiance(elevation, 1.0, sky.t_air_k, sky.atmosphere)
    else:
        whole = lwir.cloudy_sky_radiance(
            elevation, 1.0, sky.cloud_base_m, sky.t_air_k, sky.atmosphere
        )
    return _hazed(sky, whole, elevation) - _table_sky(sky, elevation)


def _cloud_excess_image(sky: Sky) -> bpy.types.Image:
    """What a whole cloud adds to the hazed clear sky, baked with `_cloud_images`."""
    _cloud_images(sky)
    return bpy.data.images["cloud_excess"]


def _clouds(sky: Sky) -> sea.Clouds | None:
    """The IR world's clouds by bearing, read off the image the world baked first."""
    if sky.hdri is None:
        return None
    _, image = _cloud_images(sky)
    rgba = pixels(image)
    h = rgba.shape[0]
    elevation = np.radians(texels(h) * 180.0 - 90.0)
    radiance = rgba[..., 0].astype(np.float64)
    return sea.Clouds(elevation, radiance, sky.photo_turn_rad)


def _sky_round(sky: Sky, clouds: sea.Clouds | None) -> sea.SkyCurve:
    """The IR world's radiance against elevation, averaged round the horizon: its clear
    sky's table, or its clouds' rows.
    """
    if clouds is None:
        elevation = _curve_elevation()
        return elevation, _table_sky(sky, elevation)
    return clouds.elevation, clouds.radiance.mean(axis=1)


def _thermal_sky(world: bpy.types.World, sky: Sky) -> bpy.types.World:
    """Downwelling radiance, as raw W m^-2 sr^-1: against elevation, or under the
    photo's clouds. A rough glossy ray sees none of it (`_less_sky`).

    The world is not sampled as a light: such a sample is no glossy ray, so it would add
    the sky the sea's tables already hold.
    """
    tree = world.node_tree
    tree.nodes.clear()
    coord = tree.nodes.new("ShaderNodeTexCoord")
    radiance = _ir_sky(tree, sky, coord.outputs["Generated"])
    shown = scalar(tree, "SUBTRACT", 1.0, _rough_glossy(tree))
    scaled = vector(tree, "SCALE", radiance, shown)
    background = node(tree, "ShaderNodeBackground", {"Color": scaled})
    node(tree, "ShaderNodeOutputWorld", {"Surface": background.outputs["Background"]})
    world.cycles.sampling_method = "NONE"
    return world


def _ir_sky(
    tree: bpy.types.NodeTree, sky: Sky, direction: bpy.types.NodeSocket
) -> bpy.types.NodeSocket:
    """The ir world's radiance in `direction`."""
    if sky.hdri is not None:
        return _cloudy_sky(tree, sky, direction)
    return lookup(tree, _sky_image(sky), _sin_elevation(tree, direction))


def _sin_elevation(
    tree: bpy.types.NodeTree, direction: bpy.types.NodeSocket
) -> bpy.types.NodeSocket:
    """A unit `direction`'s Z, held at 0 below the horizon."""
    _, _, z = separate(tree, direction)
    return clamped(tree, z)


def _rough_glossy(tree: bpy.types.NodeTree) -> bpy.types.NodeSocket:
    """1 on a glossy ray off a lobe, 0 on any other: a hull's glass and bare metal are
    sharp mirrors.
    """
    path = tree.nodes.new("ShaderNodeLightPath")
    sharp = scalar(tree, "SUBTRACT", 1.0, path.outputs["Is Singular Ray"])
    return scalar(tree, "MULTIPLY", path.outputs["Is Glossy Ray"], sharp)


def _less_sky(
    tree: bpy.types.NodeTree,
    sky: Sky,
    ahead: bpy.types.NodeSocket,
    shader: bpy.types.NodeSocket,
) -> bpy.types.NodeSocket:
    """A shader less the sky a rough glossy ray would have met ahead of it.

    The sea's tables integrate the sky exactly, and sampling it through the lobe is
    what leaves the sea grainy. So the world shows a rough glossy ray nothing, and what
    the ray meets instead returns only its difference from that sky: a control variate.
    Outside the haze, as the world's sky is.

    Args:
        tree: The haze group.
        sky: The sky the sea's tables hold.
        ahead: The ray's direction, away from the camera.
        shader: The surface to take the sky off.
    """
    behind = vector(
        tree,
        "SCALE",
        _ir_sky(tree, sky, ahead),
        scalar(tree, "MULTIPLY", _rough_glossy(tree), -1.0),
    )
    emission = node(tree, "ShaderNodeEmission", {"Color": behind}, name="haze_less_sky")
    add = node(
        tree,
        "ShaderNodeAddShader",
        {"Shader": shader, "Shader_001": emission.outputs["Emission"]},
    )
    return add.outputs["Shader"]


def sea_light(sky: Sky, band: Band) -> sea.Light:
    """The sky and sun as the sea's shader reflects them in `band`."""
    if band == "ir":
        clouds = _clouds(sky)
        return sea.Light(sky=_sky_round(sky, clouds), sun_up=sky.sun_up, clouds=clouds)
    if sky.sun_elevation_deg is None:
        return sea.Light()
    return sea.Light(sun=sky.sun_vector)
