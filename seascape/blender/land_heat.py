"""How land looks in LWIR: crowns that shade each other, over patches of ground."""

from collections.abc import Callable
from dataclasses import replace
from functools import partial

import bpy

from seascape.blender.blend import Num, combine, mix_shader, node
from seascape.blender.heat import Heat, emission, reflecting
from seascape.physics import thermal

# Measured: at 64 samples a pixel, 4 rays to find the open sky halve the grain
# 1 leaves in a half-shaded ground, and 8 take another fifth.
OCCLUSION_RAYS = 4
# Measured: how open `_open_sky` finds the leaves of a stand in view, 0.39 with the sun
# behind it to 0.55 with the sun on it, in renders of 8 and 15 m trees, the sun 20 to 60
# deg up. A canopy's absorptance is its stand's mean, shade included, so a leaf's own
# share is taken over this.
CANOPY_OPEN = 0.5


def canopy_skin(
    tree: bpy.types.NodeTree,
    normal: bpy.types.NodeSocket,
    zone: thermal.Zone,
    heat: Heat,
    name: str,
    shade_m: float,
) -> bpy.types.NodeSocket:
    """A crown's skin: `zone` at its heat balance under the sun its `normal` meets. A
    leaf less open to the sun than its stand's mean runs cooler, one more open warmer.
    The tree EO draws brightest, by the same draw, absorbs least.

    Limitation: the sky around the sun stands for the sun itself, so a shadow has a wide
    edge, and a tree further than `shade_m` casts none.
    """
    # Measured: Cycles takes the surface's own normal for one left on the socket, so
    # the sun's direction is linked.
    sunward = combine(tree, *(heat.sun or (0.0, 0.0, 1.0)))
    lit = Num(tree, _open_sky(tree, sunward, shade_m)) / CANOPY_OPEN
    dark = 1.0 - Num(tree, tree.nodes.new("ShaderNodeObjectInfo").outputs["Random"])
    glow = partial(
        emission, tree, heat=heat, normal=normal, lit=lit, brightest=1.0 / CANOPY_OPEN
    )
    skin = _ranged(tree, zone, name, dark.socket, glow)
    return reflecting(tree, skin, zone.emissivity, None)


def ground_skin(
    tree: bpy.types.NodeTree,
    normal: bpy.types.NodeSocket,
    zone: thermal.Zone,
    heat: Heat,
    name: str,
    shade_m: float,
    dark: bpy.types.NodeSocket,
) -> bpy.types.NodeSocket:
    """Ground's skin: `zone` at its heat balance, its sun and sky cut by the share of
    the sky that what stands within `shade_m` hides. The ground takes hours to settle,
    and over them the sun crosses that sky.

    `dark` runs from 0 on its lightest patches, which absorb least, to 1.
    """
    seen = _open_sky(tree, normal, shade_m)
    glow = partial(emission, tree, heat=heat, normal=normal, lit=seen, sky=seen)
    skin = _ranged(tree, zone, name, dark, glow)
    return reflecting(tree, skin, zone.emissivity, None)


def bark_skin(
    tree: bpy.types.NodeTree, zone: thermal.Zone, heat: Heat, name: str
) -> bpy.types.NodeSocket:
    """`zone` out of the sun and sky, as a trunk is under its crown."""
    glow = emission(tree, zone, heat, name, combine(tree, 0.0, 0.0, -1.0))
    return reflecting(tree, glow, zone.emissivity, None)


def _open_sky(
    tree: bpy.types.NodeTree, towards: bpy.types.NodeSocket, reach_m: float
) -> bpy.types.NodeSocket:
    """The share of the half of the sky about `towards`, a world direction, that nothing
    within `reach_m` hides, weighted by its cosine to it.
    """
    sky = node(
        tree,
        "ShaderNodeAmbientOcclusion",
        {"Normal": towards, "Distance": reach_m},
        samples=OCCLUSION_RAYS,
    )
    return sky.outputs["AO"]


def _ranged(
    tree: bpy.types.NodeTree,
    zone: thermal.Zone,
    name: str,
    share: bpy.types.NodeSocket,
    glow: Callable[..., bpy.types.NodeSocket],
) -> bpy.types.NodeSocket:
    """`glow`, `emission` but for its zone and name, `share` of the way up `zone`'s
    `absorptance_range`.
    """
    low, high = (
        glow(zone=replace(zone, absorptance=a), name=f"{name}_{a}")
        for a in zone.absorptance_range
    )
    return mix_shader(tree, share, low, high)
