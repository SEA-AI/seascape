"""Rows of palms on a coast."""

from collections.abc import Sequence
from functools import partial

import bpy
import numpy as np
from mathutils import Matrix

from seascape.assets.coasts import PalmRow
from seascape.blender.heat import Heat, emission, reflecting
from seascape.blender.land import crown, material, matte, tree_mesh
from seascape.blender.land_heat import canopy_skin
from seascape.physics import coasts, palms, thermal

# Judgement: how many different palms of each kind a coast repeats, turned about.
VARIANTS = 4
# Judgement: how far a palm stands off its place in the row, over their spacing.
STRAY = 0.05
AROUND = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])


def add_palms(
    rows: Sequence[PalmRow],
    land: coasts.Ground,
    spot: coasts.Spot,
    radius_m: float,
    heat: Heat | None,
    rng: np.random.Generator,
) -> list[float]:
    """Plant `rows` on their coast; return how high each reaches."""
    kinds = {
        name: _kind(name, heat, rng) for name in dict.fromkeys(r.kind for r in rows)
    }
    tops_m = []
    for row in rows:
        p_chart = coasts.spaced(np.array(row.line_m), row.spacing_m)
        p_chart += rng.normal(scale=STRAY * row.spacing_m, size=p_chart.shape)
        foot_m = palms.PALMS[row.kind].radius_m[0][1] * AROUND
        row_m = []
        for at in p_chart:
            mesh = kinds[row.kind][rng.integers(VARIANTS)]
            facing_rad = rng.uniform(0.0, 2.0 * np.pi)
            T_world_palm = coasts.stood(
                tuple(at), facing_rad, foot_m, land, spot, radius_m
            )
            obj = bpy.data.objects.new(f"palm_{row.kind}", mesh)
            obj.matrix_world = Matrix(T_world_palm)
            bpy.context.scene.collection.objects.link(obj)
            row_m.append(T_world_palm[2, 3] + max(c[2] for c in obj.bound_box))
        tops_m.append(max(row_m))
    return tops_m


def _kind(
    name: palms.PalmName, heat: Heat | None, rng: np.random.Generator
) -> list[bpy.types.Mesh]:
    """`VARIANTS` palms of one kind, in their materials."""
    meshes = []
    skins = palm_skins(name, heat)
    for _ in range(VARIANTS):
        mesh = tree_mesh(f"palm_{name}", palms.grow(palms.PALMS[name], rng))
        for slot, skin in enumerate(skins):
            mesh.materials[slot] = skin
        meshes.append(mesh)
    return meshes


def palm_skins(
    name: palms.PalmName, heat: Heat | None
) -> tuple[bpy.types.Material, bpy.types.Material]:
    """Its bark and its leaves. In LWIR a trunk is dry wood in the sun, as its one crown
    shades little of it.
    """
    palm = palms.PALMS[name]
    if heat is None:
        foliage = partial(matte, ends=palm.leaf_rgb, passed=palm.passed)
        bark = material(
            f"bark_palm_{name}",
            partial(crown, foliage=partial(matte, ends=palm.bark_rgb)),
        )
    else:
        foliage = partial(
            canopy_skin,
            zone=thermal.canopy(float(np.mean(palm.trunk_m))),
            heat=heat,
            name=f"palm_{name}",
            shade_m=palm.frond_m,
        )
        bark = material(
            f"bark_palm_{name}", partial(crown, foliage=partial(_wooden, heat=heat))
        )
    return bark, material(f"leaf_palm_{name}", partial(crown, foliage=foliage))


def _wooden(
    tree: bpy.types.NodeTree, normal: bpy.types.NodeSocket, heat: Heat
) -> bpy.types.NodeSocket:
    """Dry wood facing `normal`: a dead leaf has one temperature on both its sides."""
    wood = thermal.ZONES["wood_composite"]
    glow = emission(tree, wood, heat, "palm_bark", normal)
    return reflecting(tree, glow, wood.emissivity, None)
