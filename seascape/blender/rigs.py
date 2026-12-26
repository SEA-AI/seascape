"""Rigs and their cameras, and where each camera points."""

import math
from collections.abc import Callable, Sequence
from typing import NamedTuple

import bpy
import numpy as np
from mathutils import Euler, Matrix

from seascape import angles
from seascape.blender.blend import (
    BLENDER_TO_CV,
    animate,
    empty,
)
from seascape.config import (
    Band,
    Mount,
    Scenario,
)
from seascape.motion import Tilt, head_pose
from seascape.physics import fisheye


class _RigObjects(NamedTuple):
    root: bpy.types.Object
    heads: dict[str, bpy.types.Object]
    cameras: dict[str, bpy.types.Object]


def add_rigs(scenario: Scenario) -> _RigObjects:
    """The scenario's rigs and cameras under one root.

    The sensor fit is horizontal: AUTO fits the field of view to whichever image
    dimension is larger, so a portrait sensor would silently reinterpret hfov as a
    vertical angle.
    """
    root = empty("rigs")

    heads: dict[str, bpy.types.Object] = {}
    for name, rig in scenario.rigs.items():
        head = empty(f"head_{name}", root)
        head.matrix_basis = Matrix(rig.pose().tolist())
        heads[name] = head

    cameras: dict[str, bpy.types.Object] = {}
    for mount in scenario.mounts:
        data = bpy.data.cameras.new(mount.name)
        data.sensor_fit = "HORIZONTAL"
        width, height = mount.camera.width_px, mount.camera.height_px
        if (k := mount.camera.lens.fisheye) is None:
            data.angle_x = math.radians(mount.camera.hfov_deg)
        else:
            fx = mount.camera.fisheye_focal_px
            data.type, data.panorama_type = "PANO", "FISHEYE_LENS_POLYNOMIAL"
            pitch_mm = data.sensor_width / width
            for i, c in enumerate(fisheye.polynomial(k, fx, width, height, pitch_mm)):
                setattr(data, f"fisheye_polynomial_k{i}", c)
            data.angle_x = width / fx
        camera = bpy.data.objects.new(data.name, data)
        bpy.context.collection.objects.link(camera)
        camera.parent = heads[mount.rig_name]
        camera.rotation_mode = "XYZ"
        camera.matrix_basis = Matrix(mount.camera.pose().tolist()) @ BLENDER_TO_CV
        cameras[mount.name] = camera
    return _RigObjects(root, heads, cameras)


def stabilise(
    heads: dict[str, bpy.types.Object],
    scenario: Scenario,
    tilt: Tilt,
) -> dict[str, Callable[[float], np.ndarray]]:
    """Key each rig on a pan-tilt unit to `motion.head_pose`: its pan to a turn by
    the ptu, and its tilt to the unit's loop holding its pitch against the base under
    it. Returns every rig's `T_ownship_head` at a frame's time, by name.

    Args:
        heads: The head empties `add_rigs` made, by name.
        scenario: Its rigs, its turn and the times keyed.
        tilt: The ownship's `R_level_ownship` at a time, heading aside.
    """
    poses = {name: head_pose(scenario, name, tilt) for name in scenario.rigs}
    for name, rig in scenario.rigs.items():
        if rig.ptu is not None:
            _hold(heads[name], poses[name], scenario.outputs.times_s)
    return poses


def _hold(
    head: bpy.types.Object,
    T_ownship_head: Callable[[float], np.ndarray],
    times_s: Sequence[float],
) -> None:
    """Keys each euler nearest the last, so a pan past the stern keys no spin back."""
    eulers: dict[float, Euler] = {}
    last: Euler | None = None
    for t_s in times_s:
        turn = Matrix(T_ownship_head(t_s)[:3, :3].tolist())
        last = turn.to_euler("XYZ") if last is None else turn.to_euler("XYZ", last)
        eulers[t_s] = last
    animate(head, "rotation_euler", times_s, lambda t: tuple(eulers[t]))


class View(NamedTuple):
    """A camera's pose at one instant, and its pixel at the render's scale."""

    mount: Mount
    t_s: float
    matrix: Matrix
    angle_x_rad: float
    pixel_rad: float


def views(
    scenario: Scenario, band: Band, cameras: dict[str, bpy.types.Object]
) -> list[View]:
    """Every frame's pose of each of `band`'s cameras, the scene left at frame 0."""
    sc = bpy.context.scene
    scale = sc.render.resolution_percentage / 100
    found = []
    for frame, t_s in enumerate(scenario.outputs.times_s):
        sc.frame_set(frame)
        for mount in scenario.band_mounts(band):
            data = cameras[mount.name].data
            found.append(
                View(
                    mount,
                    t_s,
                    cameras[mount.name].matrix_world.copy(),
                    data.angle_x,
                    data.angle_x / (mount.camera.width_px * scale),
                )
            )
    sc.frame_set(0)
    return found


def boresight_deg(camera: bpy.types.Object) -> tuple[float, float]:
    """Bearing and elevation a built camera points at, in degrees, in the world.
    `matrix_world` is stale until the depsgraph runs, so build first.
    """
    forward = (camera.matrix_world @ BLENDER_TO_CV).to_3x3().col[2].normalized()
    return angles.bearing_deg(forward.x, forward.y), float(
        angles.elevation_deg(forward.z)
    )


def _sides(view: View) -> np.ndarray:
    """(3, 2), the inward normals of its frame's left and right sides, in camera."""
    across = math.tan(view.angle_x_rad / 2)
    return np.array([[1.0, 0.0, -across], [-1.0, 0.0, -across]]).T


def boxes_framed(view: View, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """Which upright boxes from corner `low` to `high`, (N, 3) each, reach between the
    sides of the view's frame; all of them for a fisheye.
    """
    if view.mount.camera.lens.fisheye is not None:
        return np.ones(len(low), dtype=bool)
    T_world_camera = np.array(view.matrix)
    sides = T_world_camera[:3, :3] @ _sides(view)
    middles = ((low + high) / 2 - T_world_camera[:3, 3]) @ sides
    return (middles + (high - low) / 2 @ np.abs(sides) >= 0.0).all(axis=1)


def framed(view: View, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """Which lines from `starts` to `ends`, (N, 3) each, cross between the sides of the
    view's frame; all of them for a fisheye.

    Each side clips a line to the fractions of it inside, by both ends' distances.
    """
    if view.mount.camera.lens.fisheye is not None:
        return np.ones(len(starts), dtype=bool)
    T_world_camera = np.array(view.matrix)
    sides = _sides(view)
    start, end = (
        (points - T_world_camera[:3, 3]) @ T_world_camera[:3, :3] @ sides
        for points in (starts, ends)
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        crossing = start / (start - end)
    enters = np.where(start >= 0.0, 0.0, np.where(end >= 0.0, crossing, np.inf))
    leaves = np.where(end >= 0.0, 1.0, np.where(start >= 0.0, crossing, -np.inf))
    return enters.max(axis=1) <= leaves.min(axis=1)
