"""How land looks in LWIR: crowns that shade each other, over patches of ground."""

from dataclasses import replace

import bpy

from seascape.blender.blend import Num, Operand, combine, mix_shader, node, spread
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
# Judgement: a stand of one age and species is some tens of metres across, and sets this
# share of how light its trees are; the rest is each tree's own.
STAND_PER_M = 0.02
STAND_SHARE = 0.8


def tree_tone(tree: bpy.types.NodeTree) -> Num:
    """How light a tree is among its wood's, 0 to 1, near its neighbours'."""
    planted = tree.nodes.new("ShaderNodeObjectInfo").outputs
    stand = node(
        tree,
        "ShaderNodeTexNoise",
        {"Vector": planted["Location"], "Scale": STAND_PER_M, "Detail": 2.0},
    )
    stands = Num(tree, spread(tree, stand.outputs["Factor"]))
    return stands.madd(STAND_SHARE, Num(tree, planted["Random"]) * (1.0 - STAND_SHARE))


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
    dark = 1.0 - tree_tone(tree)
    glow = _ranged(tree, zone, heat, name, normal, lit, dark.socket)
    return reflecting(tree, glow, zone.emissivity, None)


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
    glow = _ranged(tree, zone, heat, name, normal, seen, dark, sky=seen)
    return reflecting(tree, glow, zone.emissivity, None)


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
    heat: Heat,
    name: str,
    normal: bpy.types.NodeSocket,
    lit: Operand,
    share: bpy.types.NodeSocket,
    sky: Operand = 1.0,
) -> bpy.types.NodeSocket:
    """`zone`'s emission, `share` of the way up its `absorptance_range`."""
    low, high = (
        emission(
            tree, replace(zone, absorptance=a), heat, f"{name}_{a}", normal, lit, sky
        )
        for a in zone.absorptance_range
    )
    return mix_shader(tree, share, low, high)
