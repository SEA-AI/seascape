"""Render the cameras a scenario asks for: one image each, per band and frame.

EO reaches 8 bits through a camera the build puts in the compositor. LWIR cannot: its
pixels are radiance in W m^-2 sr^-1, which Blender would clip to white, so an ir frame
is rendered float and written here as a thermal camera writes one: a png as 16-bit
centikelvin, a jpg as 8-bit grey through `agc.Agc`.
"""

import shutil
import tempfile
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from importlib.metadata import version
from itertools import chain
from pathlib import Path
from typing import Any

import bpy
import cv2
import numpy as np

from seascape.assets import manifest
from seascape.blender import blend, scene, sea
from seascape.blender.blend import node
from seascape.blender.compositor import INDEX_ROLL, JPEG_QUALITY, unroll
from seascape.blender.vessels import (
    Outline,
    heading_deg,
    in_world,
    outline,
)
from seascape.config import (
    Camera,
    Crop,
    ImageFormat,
    Mount,
    Scenario,
    Stitch,
    recorded_name,
    substream,
)
from seascape.outputs import (
    agc,
    journal,
    labels,
    microbolometer,
    provenance,
    stem,
    stitch,
)
from seascape.outputs.calibration import CameraCalibration
from seascape.physics import earth

LABELS = "labels"
# Judgement: a trail the pixel's own aperture hides. A lower one spends a second scene
# load on boats that only roll; a higher one leaves a visible smear out.
MIN_TRAIL_PX = 0.25


def _frame(path: Path) -> np.ndarray:
    """An image as written, top row first: RGB, or its one channel."""
    if path.suffix == ".exr":
        return blend.read(path)[::-1, :, :3]
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise OSError(f"cannot read {path}")
    return image if image.ndim == 2 else image[..., 2::-1]


def _write_thermal(
    exr: Path,
    fmt: ImageFormat,
    tone: agc.Agc,
    camera: Camera,
    noise: microbolometer.Noise,
) -> None:
    """Rewrite a float LWIR render beside it as a camera reads it, and delete the exr.

    Args:
        exr: The float render, radiance in its first channel.
        fmt: The format written; a png holds counts, any other the tone-mapped frame.
        tone: The camera's automatic gain control, kelvin to 8-bit grey.
        camera: Whose lens and focal plane the frame goes through.
        noise: The camera's, carried from frame to frame.
    """
    radiance = blend.read(exr)[::-1, :, 0].astype(np.float64)
    t_k = microbolometer.seen(radiance, camera, noise)
    out = exr.with_suffix(f".{fmt}")
    if fmt == "png":
        image, params = agc.counts(t_k), []
    else:
        image, params = tone(t_k), [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
    if not cv2.imwrite(str(out), image, params):
        raise OSError(f"cannot write {out}")
    exr.unlink()


def _index_output(folder: Path) -> bpy.types.CompositorNodeOutputFile:
    """Write each render's object-index pass as float EXR named `<file_name>index.exr`.

    Cycles takes it on the ray through the pixel centre, where calibration.json puts
    the pixel, whatever the pixel filter.

    Args:
        folder: Where the passes are written.
    """
    sc = bpy.context.scene
    labelled = sc.view_layers.new(LABELS)
    labelled.use_motion_blur, labelled.samples = False, 1
    labelled.use = False
    for layer in (bpy.context.view_layer, labelled):
        layer.use_pass_object_index = True
    tree = sc.compositing_node_group
    layers = tree.nodes.new("CompositorNodeRLayers")
    layers.name = "index.layers"
    output = tree.nodes.new("CompositorNodeOutputFile")
    output.name = "index.output"
    output.directory = str(folder)
    output.format.media_type = "IMAGE"
    output.format.file_format = "OPEN_EXR"
    output.format.color_depth = "32"
    output.file_output_items.new("FLOAT", "index")
    tree.links.new(
        unroll(tree, layers.outputs["Object Index"], INDEX_ROLL), output.inputs["index"]
    )
    return output


def _video_output(folder: Path) -> None:
    """Write each render's frame, as the scene writes it but cut by a Crop node, named
    `<file_name>video.<format>`; `_cut` sets the crop.

    Written by a file output node: the render's own output pads a cropped frame back to
    the render's size.

    Args:
        folder: Where the frames are written.
    """
    tree = bpy.context.scene.compositing_node_group
    frame = next(n for n in tree.nodes if n.bl_idname == "NodeGroupOutput")
    picture = frame.inputs["Image"].links[0].from_socket
    crop = node(tree, "CompositorNodeCrop", {"Image": picture})
    output = tree.nodes.new("CompositorNodeOutputFile")
    output.name = "video.output"
    output.directory = str(folder)
    output.format.media_type = "IMAGE"
    settings = bpy.context.scene.render.image_settings
    output.format.file_format = settings.file_format
    output.format.color_depth = settings.color_depth
    output.format.quality = settings.quality
    output.file_output_items.new("RGBA", "video")
    tree.links.new(crop.outputs["Image"], output.inputs["video"])


def _cut(name: str, width_px: int, height_px: int, crop: Crop | None) -> None:
    """Name the next render's cropped frame, and cut it to `crop`; None writes none.

    Args:
        name: The camera's name, which the file takes.
        width_px: Before the crop.
        height_px: Before the crop.
        crop: What the camera's video keeps of its frame.
    """
    output = bpy.context.scene.compositing_node_group.nodes["video.output"]
    output.file_name = f"{name}."
    output.mute = crop is None
    if crop is None:
        return
    sockets = output.inputs["video"].links[0].from_node.inputs
    sockets["X"].default_value = crop.left_px
    sockets["Y"].default_value = crop.bottom_px
    sockets["Width"].default_value = width_px - crop.left_px - crop.right_px
    sockets["Height"].default_value = height_px - crop.top_px - crop.bottom_px


def _targets(
    built: scene.Built, outlines: Mapping[str, Outline]
) -> list[labels.Target]:
    """Each target as the frame shows it.

    Args:
        built: The scene, at the frame's time.
        outlines: Each hull's `outline`, by name.
    """
    return [
        labels.Target(
            pass_index=root.pass_index,
            name=root.name,
            category_id=manifest()[asset].category_id,
            category=manifest()[asset].category,
            supercategory=manifest()[asset].supercategory,
            centre_m=tuple(root.matrix_world.translation.xy),
            waterline_m=in_world(root, outlines[root.name].waterline)[:, :2],
            topsides_m=in_world(root, outlines[root.name].topsides),
            heading_deg=heading_deg(root) % 360.0,
            dims_m=(root["length_m"], root["beam_m"], root["height_m"]),
            engine_off_min=root["engine_off_min"],
        )
        for asset, roots in built.targets.items()
        for root in roots
    ]


def _info(scenario: Scenario) -> dict[str, Any]:
    """COCO's info block, and what it takes to reproduce the render."""
    preferences = bpy.context.preferences.addons["cycles"].preferences
    gpu = bpy.context.scene.cycles.device == "GPU"
    return {
        "version": version("seascape"),
        "date_created": datetime.now(UTC).isoformat(timespec="seconds"),
        "commit": provenance.commit(),
        "blender": bpy.app.version_string,
        "blender_build": bpy.app.build_hash.decode(),
        "backend": preferences.compute_device_type if gpu else "CPU",
        "devices": [d.name for d in preferences.devices if d.use] if gpu else ["CPU"],
        "scenario": scenario.model_dump(mode="json"),
    }


def _render_still(path: Path, what: str) -> None:
    """Render the active camera to `path`, which `render.filepath` names.

    A GPU that dies partway can leave the frame unwritten, silently.
    """
    result = bpy.ops.render.render(write_still=True)
    if "FINISHED" not in result or not path.is_file() or not path.stat().st_size:
        raise RuntimeError(
            f"{what} was not written to {path} (Blender returned {sorted(result)})"
        )


def _trail_px(built: scene.Built, mount: Mount, time_s: float) -> float:
    """How far a turning camera's picture trails the scene at most, in pixels: what a
    far point in a corner or the centre of the frame moves in one lag time constant.

    Args:
        built: The scene, at `time_s`.
        mount: The camera.
        time_s: The frame's time; the sequence starts at rest at 0.
    """
    before_s = max(time_s - mount.camera.microbolometer.lag_tau_s, 0.0)
    R_world_now, R_world_then = (
        (built.ownship_pose(t) @ built.head_poses[mount.rig_name](t))[:3, :3]
        for t in (time_s, before_s)
    )
    camera = built.cameras[mount.name]
    corners = np.array(camera.data.view_frame(scene=bpy.context.scene))
    rays = np.vstack([corners, corners.mean(axis=0)])
    rays = rays @ np.array(camera.matrix_world.to_3x3()).T
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    moved_rad = np.linalg.norm(rays @ (R_world_then @ R_world_now.T).T - rays, axis=1)
    return float(moved_rad.max()) / (camera.data.angle_x / mount.camera.width_px)


def _blur(trails: bool) -> None:
    """Render the next frame with motion blur or without. With it, rays start at random
    moments and scramble the object index, which then comes from the labels' own view
    layer, at the price of loading the scene twice.

    Args:
        trails: Whether the camera turns fast enough for its lag to show.
    """
    sc = bpy.context.scene
    sc.render.use_motion_blur = trails
    sc.view_layers[LABELS].use = trails
    layers = sc.compositing_node_group.nodes["index.layers"]
    layers.layer = LABELS if trails else bpy.context.view_layer.name


type Shot = tuple[Mount, CameraCalibration, np.ndarray, np.ndarray]


def _stitch(
    shots: list[Shot], into: Path, frame: int | None, fmt: ImageFormat
) -> tuple[list[Shot], list[Path]]:
    """`shots` with each stitch's two frames replaced by the one stitched from them.

    Args:
        shots: One frame's shots, its cameras as written.
        into: The render's folder.
        frame: The frame's number in a sequence; None for a still.
        fmt: The format written; an exr records no videos.
    """
    if fmt == "exr":
        return shots, []
    by_camera = {(s[0].rig_name, s[0].camera_name): s for s in shots}
    rigs = {m.rig_name: m.rig for m, *_ in shots}
    written = []
    for rig_name, rig in rigs.items():
        for name, video in rig.videos.items():
            if not isinstance(video, Stitch) or (
                (rig_name, video.cameras[0]) not in by_camera
            ):
                continue
            pair = [by_camera.pop((rig_name, c)) for c in video.cameras]
            (mount, left, *_), (_, right, *_) = pair
            out = recorded_name(rig_name, name)
            camera = stitch.fused(left, right, out, f"{stem(out, frame)}.{fmt}")
            image, index = stitch.stitch(
                (pair[0][3], pair[1][3]),
                (pair[0][2], pair[1][2]),
                (left, right),
                camera,
            )
            path = into / camera.image
            path.parent.mkdir(exist_ok=True)
            params = [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY] if fmt == "jpg" else []
            bgr = image if image.ndim == 2 else image[..., ::-1]
            if not cv2.imwrite(str(path), bgr, params):
                raise OSError(f"cannot write {path}")
            by_camera[(rig_name, name)] = (mount, camera, index, _frame(path))
            written.append(path)
    return list(by_camera.values()), written


def _shoot(
    built: scene.Built,
    mount: Mount,
    rng: np.random.Generator,
    frame: tuple[int | None, float],
    fmt: ImageFormat,
    thermal: tuple[agc.Agc, microbolometer.Noise] | None,
    into: Path,
    passes: Path,
) -> tuple[Shot, CameraCalibration | None, list[Path]]:
    """Render one camera's frame, and cut from it the frame its rig records.

    Args:
        built: The scene, at the frame's time.
        mount: The camera to render through.
        rng: Draws its sensor's noise.
        frame: The frame's number in a sequence, None for a still, and its time.
        fmt: The format written.
        thermal: The AGC and noise an ir frame is written through; None keeps
            the render.
        into: The render's folder.
        passes: Where the compositor writes the index pass and the cropped frame.

    Returns:
        The labelled frame as its mount, calibration, object index and image; the
        camera as rendered, if a video records it; and the files written.
    """
    number, time_s = frame
    scene.look_through(built.cameras, mount, rng)
    video = mount.video if fmt != "exr" else None
    crop = video[1] if video and isinstance(video[1], Crop) else None
    width, height = mount.camera.width_px, mount.camera.height_px
    tree = bpy.context.scene.compositing_node_group
    tree.nodes["index.output"].file_name = f"{mount.name}."
    _cut(mount.name, width, height, crop)
    bpy.context.scene.render.filepath = str(into / stem(mount.name, number))
    ext = "exr" if thermal else fmt
    rendered = into / f"{stem(mount.name, number)}.{ext}"
    _blur(_trail_px(built, mount, time_s) > MIN_TRAIL_PX)
    _render_still(rendered, f"camera {mount.name}'s frame")
    camera = scene.calibrate(built, mount, f"{stem(mount.name, number)}.{fmt}", time_s)
    own = mount._replace(camera=mount.rig.cameras[mount.camera_name])
    source = scene.calibrate(built, own, camera.image, time_s)
    index = blend.read(passes / f"{mount.name}.index.exr")[::-1, :, 0]
    written = []
    if video is not None and not isinstance(video[1], Stitch):
        out = video[0]
        camera = camera.model_copy(update={"name": out})
        if crop is not None:
            written.append(rendered)
            rendered = into / f"{stem(out, number)}.{ext}"
            rendered.parent.mkdir(exist_ok=True)
            shutil.move(passes / f"{mount.name}.video.{ext}", rendered)
            image = f"{stem(out, number)}.{fmt}"
            camera = camera.model_copy(update={"image": image}).cropped(crop)
            rows = slice(crop.top_px, height - crop.bottom_px)
            index = index[rows, crop.left_px : width - crop.right_px]
    if thermal:
        tone, noise = thermal
        _write_thermal(rendered, fmt, tone, mount.camera, noise)
    written.append(into / camera.image)
    taken = (mount, camera, np.rint(index).astype(int), _frame(into / camera.image))
    return taken, source if video else None, written


def render(
    scenario: Scenario,
    into: Path,
    advance: Callable[[Mount, Path, int], None] = lambda *_: None,
) -> list[Path]:
    """Write one image per camera and frame, their calibration and their labels. A
    sequence puts each camera's frames in a folder of its own.

    Blender resolves a relative render.filepath against the .blend, not the shell.

    Args:
        scenario: What to render; each band is built culled to its own cameras at
            their resolution.
        into: Where the images and their truth go; made if missing.
        advance: Runs after each image, given its camera, path and frame.
    """
    into = into.resolve()
    into.mkdir(parents=True, exist_ok=True)
    outputs = scenario.outputs
    radius_m = earth.earth_radius_m(scenario.sea.refraction_k)
    sequence = len(outputs.times_s) > 1
    written: list[Path] = []
    truth = labels.Labels()
    with (
        tempfile.TemporaryDirectory() as tmp,
        journal.Journal(into, truth) as frames,
    ):
        passes = Path(tmp)
        for band in outputs.bands:
            mounts = scenario.band_mounts(band)
            if not mounts:
                continue
            thermal = band == "ir" and outputs.format != "exr"
            built = scene.build(scenario, band, cull=True)
            sea.remember_foam()
            truth.info = truth.info or _info(scenario)
            _index_output(passes)
            _video_output(passes)
            sc = bpy.context.scene
            tones = {m.name: agc.Agc(m.camera.agc, 1 / outputs.fps) for m in mounts}
            noises = {
                m.name: microbolometer.Noise(
                    m.camera.microbolometer,
                    substream(scenario.seed, f"microbolometer/{m.name}"),
                    1 / outputs.fps,
                )
                for m in mounts
            }
            outlines = {
                root.name: outline(root)
                for root in chain.from_iterable(built.targets.values())
            }
            for frame, time_s in enumerate(outputs.times_s):
                sc.frame_set(frame)
                targets = _targets(built, outlines)
                shot, raw = [], []
                for mount in mounts:
                    taken, source, files = _shoot(
                        built,
                        mount,
                        substream(scenario.seed, f"sensor/{mount.name}"),
                        (frame if sequence else None, time_s),
                        outputs.format,
                        (tones[mount.name], noises[mount.name]) if thermal else None,
                        into,
                        passes,
                    )
                    shot.append(taken)
                    raw += [source] if source else []
                    written += files
                    advance(mount, files[-1], frame)
                shot, files = _stitch(
                    shot, into, frame if sequence else None, outputs.format
                )
                written += files
                faints = [labels.faint(i, f, targets) for _, _, i, f in shot]
                if outputs.keep_if_any_sees:
                    presents = [labels.present(i, targets) for _, _, i, _ in shot]
                    faints = labels.agreed(faints, presents)
                taken_by: dict[str, list[int]] = {}
                for (mount, camera, index, image), low in zip(
                    shot, faints, strict=True
                ):
                    image_id = truth.add(
                        camera,
                        time_s,
                        index,
                        image,
                        targets,
                        radius_m,
                        mount.camera,
                        faint=low,
                    )
                    taken_by.setdefault(mount.rig_name, []).append(image_id)
                T_world_ownship = built.ownship_pose(time_s)
                for rig, image_ids in taken_by.items():
                    T_world_head = T_world_ownship @ built.head_poses[rig](time_s)
                    truth.add_instant(
                        rig,
                        time_s,
                        image_ids,
                        T_world_ownship,
                        T_world_head,
                        targets,
                        radius_m,
                    )
                frames.append([camera for _, camera, _, _ in shot], raw)
    if not written:
        raise ValueError(
            f"no rig has a camera in any of {outputs.bands}: nothing to render"
        )
    return written + frames.written
