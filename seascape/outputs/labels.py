"""What each camera saw, in COCO's detection format, written beside its images.

Imports no Blender, so a consumer reads it without the bpy wheel. Pixel coordinates
follow COCO, where pixel i spans [i, i + 1); calibration.json puts pixel centres on
integers, half a pixel off.
"""

import math
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, NamedTuple

import cv2
import numpy as np
from pydantic import Field

from seascape import angles
from seascape.config import (
    Agc,
    Camera,
    Lens,
    Microbolometer,
    Processing,
    Sensor,
    Toning,
)
from seascape.model import Model
from seascape.outputs.calibration import (
    CameraCalibration,
    Matrix4,
    matrix4,
    write_json,
)
from seascape.physics import earth, fisheye

FILENAME = "labels.json"

# By hand: the horizon bows f dip (sec(hfov / 2) - 1) off its chord, and a segment's bow
# falls with the square of its length: 16 segments leave 1/256 of it.
HORIZON_POINTS = 17

# Judgement: the excess below which a viewer stops seeing a target.
MIN_EXCESS_DE = 1.0
# Judgement: the narrowest flank, enough of a row for its median to outvote a wave.
FLANK_PX = 8
# Judgement: a target's own glare, blur and jpg ringing reach about this far.
FLANK_GAP_PX = 4


class Target(NamedTuple):
    """A target as the object-index pass and the world see it.

    Attributes:
        centre_m: World east, north.
        waterline_m: (N, 2) world east, north along the hull's waterline.
        topsides_m: (N, 3) world, points bounding the hull from its waterline up.
        heading_deg: Clockwise from world +Y.
        dims_m: Length, beam, height above the waterline.
        engine_off_min: 0 is running.
    """

    pass_index: int
    name: str
    category_id: int
    category: str
    supercategory: str
    centre_m: tuple[float, float]
    waterline_m: np.ndarray
    topsides_m: np.ndarray
    heading_deg: float
    dims_m: tuple[float, float, float]
    engine_off_min: float = 0.0


class Image(Model):
    """A COCO image, with the camera and instant that took it.

    Attributes:
        sensor: The camera as drawn, None where the image did not go through it.
    """

    id: int
    file_name: str
    width: int
    height: int
    camera: str
    band: str
    hfov_deg: float
    time_s: float
    horizon_px: list[tuple[float, float]]
    sensor: Sensor | None = None
    lens: Lens | None = None
    processing: Processing | None = None
    microbolometer: Microbolometer | None = None
    agc: Toning | None = None


class Category(Model):
    """A COCO category."""

    id: int
    name: str
    supercategory: str


class RunLengths(Model):
    """COCO's uncompressed run-length encoding of a mask.

    Attributes:
        size: Height, width.
        counts: Alternating runs, background first, counted down each column.
    """

    size: tuple[int, int]
    counts: list[int]


class Annotation(Model):
    """A COCO annotation: one target in one image.

    Attributes:
        bbox: x, y, width and height.
        segmentation: RLE under iscrowd 0, which COCO otherwise gives to polygons.
        area: Pixels the target covers.
        track_id: The target's, the same in every image and instant of a render; None in
            a file from before it.
        range_m: From the camera, over the sea: to the hull's centre, and to its nearest
            waterline, which is what a range from the horizon measures.
        bearing_deg: Clockwise from world +Y, in [0, 360).
        heading_deg: Clockwise from world +Y, in [0, 360).
        dims_m: Length, beam, height above the waterline, as floated.
        truncated: The box touches the frame's edge.
        in_frame_share: The share of the box around the whole target, hidden parts too,
            that the frame holds. None where the target reaches behind the camera, so
            that no box holds it, and in a file from before it.
        engine_off_min: 0 is running.
    """

    id: int
    image_id: int
    category_id: int
    bbox: tuple[int, int, int, int]
    segmentation: RunLengths
    area: int
    iscrowd: int = 0
    track_id: int | None = None
    name: str
    range_m: float
    waterline_range_m: float
    bearing_deg: float
    heading_deg: float
    dims_m: tuple[float, float, float]
    truncated: bool
    in_frame_share: float | None = None
    engine_off_min: float = 0.0


class Dropped(Model):
    """A target of the scenario that an image carries no annotation for, and why.

    Attributes:
        track_id: As an annotation's.
        bearing_deg: Clockwise from world +Y, in [0, 360).
        in_frame_share: As an annotation's.
        excess_de: For "low_contrast" only; bbox and area as an annotation's.
    """

    image_id: int
    track_id: int | None = None
    name: str
    range_m: float
    bearing_deg: float
    in_frame_share: float | None = None
    reason: Literal["no_pixels", "low_contrast"]
    excess_de: float | None = None
    bbox: tuple[int, int, int, int] | None = None
    area: int | None = None


class Sighting(Model):
    """A target from a rig's head, whether or not a camera sees it: ranges and angles
    are from the head's origin, elevations up from world's horizontal plane.

    Attributes:
        position_m: World east, north of the hull's centre.
        heading_deg: Clockwise from world +Y, in [0, 360).
        dims_m: As an annotation's.
        range_m: To the hull's centre, over the sea.
        waterline_range_m: To its nearest waterline, over the sea.
        bearing_deg: Of the centre, clockwise from world +Y, in [0, 360).
        left_deg: The box around the whole target from its waterline up, as if nothing
            hid it: bearings of its left and right edges, right < left when it spans
            north, and elevations of its bottom and top.
    """

    track_id: int
    name: str
    category: str
    position_m: tuple[float, float]
    heading_deg: float
    dims_m: tuple[float, float, float]
    range_m: float
    waterline_range_m: float
    bearing_deg: float
    left_deg: float
    right_deg: float
    bottom_deg: float
    top_deg: float


class Instant(Model):
    """Every target at one time from one rig, seen or not.

    Attributes:
        image_ids: The images the rig took then.
        horizon_deg: The sea horizon's elevation from the head, below 0; None with the
            head below the sea's mean level, in a trough. Limitation: up from level at
            the head, which tilts off world's horizontal by the distance from world's
            origin over the radius.
    """

    time_s: float
    rig: str
    image_ids: list[int]
    T_world_ownship: Matrix4
    T_world_head: Matrix4
    horizon_deg: float | None
    targets: list[Sighting]


class Labels(Model):
    """A COCO dataset, with the targets it drops and each instant's whole truth."""

    info: dict[str, Any] = Field(default_factory=dict)
    images: list[Image] = Field(default_factory=list)
    annotations: list[Annotation] = Field(default_factory=list)
    dropped: list[Dropped] = Field(default_factory=list)
    categories: list[Category] = Field(default_factory=list)
    instants: list[Instant] = Field(default_factory=list)

    def add(
        self,
        camera: CameraCalibration,
        time_s: float,
        index: np.ndarray,
        frame: np.ndarray,
        targets: Sequence[Target],
        radius_m: float,
        settings: Camera | None = None,
        *,
        faint: Mapping[str, float],
    ) -> int:
        """Label one frame; its image's id.

        Args:
            camera: The calibration the frame was taken with.
            time_s: When the frame was taken.
            index: Each pixel's object pass index, 0 for none, (height, width), top
                row first.
            frame: The image as written, top row first.
            targets: The targets to box, each found in `index` by its pass index.
            radius_m: The earth's radius as refraction bends a ray, R / (1 - k), so
                the horizon line falls where a camera sees it.
            settings: The scenario's camera, or None. A uint8 EO frame records its
                sensor, lens and processing; an integer LWIR one, its lens,
                microbolometer and AGC. Any other frame records none of them.
            faint: The targets to drop, by name, each with its excess ΔE*ab.
        """
        grade = (
            settings is not None and settings.band == "eo" and frame.dtype == np.uint8
        )
        thermal = (
            settings is not None
            and settings.band == "ir"
            and np.issubdtype(frame.dtype, np.integer)
        )
        image = Image(
            id=len(self.images) + 1,
            file_name=camera.image,
            width=camera.width_px,
            height=camera.height_px,
            camera=camera.name,
            band=camera.band,
            hfov_deg=camera.hfov_deg,
            time_s=time_s,
            horizon_px=horizon_px(camera, radius_m),
            sensor=settings.sensor if grade else None,
            lens=settings.lens if grade or thermal else None,
            processing=settings.processing if grade else None,
            microbolometer=settings.microbolometer if thermal else None,
            agc=settings.agc if thermal else None,
        )
        self.images.append(image)
        at = np.array(camera.extrinsics["world"])[:2, 3]
        for target, ys, xs in _pixels(index, targets):
            range_m, bearing_deg = _to_centre(target, at)
            where: dict[str, Any] = {
                "image_id": image.id,
                "track_id": target.pass_index,
                "name": target.name,
                "range_m": range_m,
                "bearing_deg": bearing_deg,
                "in_frame_share": _in_frame_share(camera, target.topsides_m),
            }
            if not len(xs):
                self.dropped.append(Dropped(**where, reason="no_pixels"))
                continue
            x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
            bbox = (x0, y0, x1 - x0 + 1, y1 - y0 + 1)
            if target.name in faint:
                self.dropped.append(
                    Dropped(
                        **where,
                        reason="low_contrast",
                        excess_de=faint[target.name],
                        bbox=bbox,
                        area=len(xs),
                    )
                )
                continue
            self.annotations.append(
                Annotation(
                    id=len(self.annotations) + 1,
                    **where,
                    category_id=self._category(target),
                    bbox=bbox,
                    segmentation=_run_lengths(index == target.pass_index),
                    area=len(xs),
                    waterline_range_m=_waterline_range_m(target, at),
                    heading_deg=target.heading_deg,
                    dims_m=target.dims_m,
                    engine_off_min=target.engine_off_min,
                    truncated=x0 == 0
                    or y0 == 0
                    or x1 == image.width - 1
                    or y1 == image.height - 1,
                )
            )
        return image.id

    def add_instant(
        self,
        rig: str,
        time_s: float,
        image_ids: list[int],
        T_world_ownship: np.ndarray,
        T_world_head: np.ndarray,
        targets: Sequence[Target],
        radius_m: float,
    ) -> None:
        """Record every target as `rig` has it at `time_s`.

        Args:
            rig: The rig, by name.
            time_s: When the frames were taken.
            image_ids: What `add` returned for each frame the rig took then.
            T_world_ownship: (4, 4), the ownship's pose then.
            T_world_head: (4, 4), the rig's head's pose then.
            targets: Every target, in any camera's view or none.
            radius_m: As `add`'s.
        """
        head = T_world_head[:3, 3]
        height_m = head[2] - earth.sea_z_m(head[0], head[1], radius_m)
        self.instants.append(
            Instant(
                time_s=time_s,
                rig=rig,
                image_ids=image_ids,
                T_world_ownship=matrix4(T_world_ownship),
                T_world_head=matrix4(T_world_head),
                horizon_deg=earth.horizon_elevation_deg(height_m, radius_m),
                targets=[_sighted(target, head) for target in targets],
            )
        )

    def _category(self, target: Target) -> int:
        if all(c.id != target.category_id for c in self.categories):
            self.categories.append(
                Category(
                    id=target.category_id,
                    name=target.category,
                    supercategory=target.supercategory,
                )
            )
        return target.category_id

    def write(self, folder: Path) -> Path:
        """Write to `folder`; the file written."""
        return write_json(self, folder / FILENAME)

    @classmethod
    def read(cls, folder: Path) -> "Labels":
        """The labels in `folder`."""
        return cls.model_validate_json((folder / FILENAME).read_text())


def cameras(run: Path) -> dict[str, list[Image]]:
    """Each camera's frames in a render, in time order."""
    found: dict[str, list[Image]] = {}
    for image in sorted(Labels.read(run).images, key=lambda image: image.time_s):
        found.setdefault(image.camera, []).append(image)
    return found


def merge(root: Path, folders: Sequence[Path]) -> Labels:
    """The labels in `folders` as one set for `root`."""
    merged = Labels()
    scenarios: dict[str, Any] = {}
    for folder in folders:
        part = Labels.read(folder)
        prefix = folder.relative_to(root).as_posix()
        merged.info = merged.info or part.info
        scenarios[prefix] = part.info["scenario"]
        _append(merged, part, f"{prefix}/", folder)
    merged.info = {k: v for k, v in merged.info.items() if k != "scenario"}
    merged.info["scenarios"] = scenarios
    return merged


def concat(parts: Mapping[str, Labels]) -> Labels:
    """Join `parts`, one scene's band renders keyed by part name, renumbered in order
    as one render numbers its frames; info from the first part. An error names its
    part.
    """
    first = next(iter(parts.values()), None)
    whole = Labels(info=dict(first.info) if first else {})
    for name, part in parts.items():
        _append(whole, part, "", name)
    whole.instants = joined(whole.instants)
    return whole


def joined(instants: Iterable[Instant]) -> list[Instant]:
    """`instants` with one per rig and time: a render's bands each record the same
    scene, so the first holds for all, with every band's images.
    """
    found: dict[tuple[str, float], Instant] = {}
    for instant in instants:
        key = (instant.rig, instant.time_s)
        if (first := found.get(key)) is None:
            found[key] = instant
        else:
            ids = first.image_ids + instant.image_ids
            found[key] = first.model_copy(update={"image_ids": ids})
    return list(found.values())


def _append(into: Labels, part: Labels, prefix: str, source: Path | str) -> None:
    """Add `part`'s labels to `into`, renumbered after it, each file name under
    `prefix`; `source` names `part` in errors.
    """
    ids: dict[int, int] = {}
    for image in part.images:
        ids[image.id] = len(into.images) + 1
        into.images.append(
            image.model_copy(
                update={"id": ids[image.id], "file_name": prefix + image.file_name}
            )
        )
    for annotation in part.annotations:
        into.annotations.append(
            annotation.model_copy(
                update={
                    "id": len(into.annotations) + 1,
                    "image_id": ids[annotation.image_id],
                }
            )
        )
    for gone in part.dropped:
        into.dropped.append(gone.model_copy(update={"image_id": ids[gone.image_id]}))
    for instant in part.instants:
        taken = [ids[i] for i in instant.image_ids]
        into.instants.append(instant.model_copy(update={"image_ids": taken}))
    for category in part.categories:
        known = next((c for c in into.categories if c.id == category.id), None)
        if known is None:
            into.categories.append(category)
        elif known != category:
            raise ValueError(f"{source}: category {category.id} is {known.name}")


def _in_frame_share(camera: CameraCalibration, points: np.ndarray) -> float | None:
    """The share of the box around world `points`, (N, 3), that `camera`'s frame
    holds: 0 when they are all behind it, None when only some are.
    """
    seen = camera.pixels(points)
    if not len(seen):
        return 0.0
    if len(seen) < len(points):
        return None
    low, high = seen.min(axis=0) + 0.5, seen.max(axis=0) + 0.5
    size = (camera.width_px, camera.height_px)
    held = np.minimum(high, size) - np.maximum(low, 0.0)
    return float(np.prod(held.clip(0.0) / (high - low)))


def _to_centre(target: Target, at: np.ndarray) -> tuple[float, float]:
    """The range over the sea and the bearing, in [0, 360), from `at`, world east and
    north, to the target's centre.
    """
    east, north = np.subtract(target.centre_m, at)
    return math.hypot(east, north), angles.bearing_deg(east, north) % 360.0


def _waterline_range_m(target: Target, at: np.ndarray) -> float:
    """Over the sea from `at`, world east and north, to the target's waterline."""
    return float(np.linalg.norm(target.waterline_m - at, axis=1).min())


def _sighted(target: Target, head: np.ndarray) -> Sighting:
    """`target` from `head`, (3,) in world.

    Off the centre's bearing, so a target due south does not span the wrap.
    """
    range_m, bearing = _to_centre(target, head[:2])
    toward = target.topsides_m - head
    off = angles.wrapped_deg(angles.bearing_deg(toward[:, 0], toward[:, 1]) - bearing)
    up = np.degrees(np.arctan2(toward[:, 2], np.hypot(toward[:, 0], toward[:, 1])))
    return Sighting(
        track_id=target.pass_index,
        name=target.name,
        category=target.category,
        position_m=target.centre_m,
        heading_deg=target.heading_deg,
        dims_m=target.dims_m,
        range_m=range_m,
        waterline_range_m=_waterline_range_m(target, head[:2]),
        bearing_deg=bearing,
        left_deg=(bearing + off.min()) % 360.0,
        right_deg=(bearing + off.max()) % 360.0,
        bottom_deg=up.min(),
        top_deg=up.max(),
    )


def _run_lengths(mask: np.ndarray) -> RunLengths:
    column_major = mask.ravel(order="F")
    flips = np.flatnonzero(np.diff(column_major)) + 1
    runs = np.diff(flips, prepend=0, append=len(column_major)).tolist()
    return RunLengths(size=mask.shape, counts=[0, *runs] if column_major[0] else runs)


def _pixels(
    index: np.ndarray, targets: Sequence[Target]
) -> Iterator[tuple[Target, np.ndarray, np.ndarray]]:
    """Each of `targets` with the rows and columns of its pixels in `index`, in
    raster order; one pass over the frame for all of them.

    `index` is (H, W) integer pass indices, 0 for sky and sea; the rows and columns
    are (K,) int64.
    """
    rows, columns = np.nonzero(index)
    seen = index[rows, columns]
    for target in targets:
        mine = seen == target.pass_index
        yield target, rows[mine], columns[mine]


def present(index: np.ndarray, targets: Sequence[Target]) -> set[str]:
    """The targets with a pixel in the pass index image `index`."""
    return {target.name for target, _, xs in _pixels(index, targets) if len(xs)}


def agreed(
    faints: Sequence[Mapping[str, float]], presents: Sequence[set[str]]
) -> list[dict[str, float]]:
    """Each camera's faint targets, less those any camera of the same instant sees."""
    seen = set().union(
        *(names - low.keys() for low, names in zip(faints, presents, strict=True))
    )
    return [{n: e for n, e in low.items() if n not in seen} for low in faints]


def faint(
    index: np.ndarray, frame: np.ndarray, targets: Sequence[Target]
) -> dict[str, float]:
    """The excess ΔE*ab of each target in an 8-bit frame that falls short of
    MIN_EXCESS_DE. A deeper frame never went through a camera, so nothing is faint.
    """
    if frame.dtype != np.uint8:
        return {}
    low = {}
    for target, ys, xs in _pixels(index, targets):
        if not len(xs):
            continue
        reach = FLANK_GAP_PX + flank_px(xs.max() - xs.min() + 1)
        window = np.s_[
            ys.min() : ys.max() + 1, max(xs.min() - reach, 0) : xs.max() + 1 + reach
        ]
        excess = excess_de(index[window], frame[window], target.pass_index)
        if excess is not None and excess < MIN_EXCESS_DE:
            low[target.name] = excess
    return low


def excess_de(index: np.ndarray, frame: np.ndarray, pass_index: int) -> float | None:
    """The target's mean ΔE*ab from its background, less its flanks' mean from the
    same background; None if no row of the target has a flank. A local target-to-
    clutter contrast (Schmieder & Weathersby 1983).
    """
    lab = cielab(frame)
    mask = index == pass_index
    beside = flanks(index, pass_index)
    behind = background(lab, mask, beside)
    if behind is None:
        return None
    delta_e = np.linalg.norm(lab - behind, axis=2)
    return float(delta_e[mask].mean() - delta_e[beside].mean())


def cielab(frame: np.ndarray) -> np.ndarray:
    """An 8-bit RGB or grey frame in CIE 1976 L*a*b* (ISO/CIE 11664-4).

    Float, as 8-bit Lab is rescaled to 0 to 255. OpenCV's D65 leaves grey a chroma of
    about 0.01 that bends with L*.
    """
    grey = frame.ndim == 2
    if grey:
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
    lab = cv2.cvtColor(frame.astype(np.float32) / 255, cv2.COLOR_RGB2Lab)
    if grey:
        lab[..., 1:] = 0
    return lab


def flank_px(span_px: int) -> int:
    """Each flank's width beside a row of target: half the span, so flank and target
    pixels number about the same, and never under FLANK_PX.

    Args:
        span_px: The target's first pixel on the row to its last, gaps included.
    """
    return max(FLANK_PX, -(-span_px // 2))


def flanks(index: np.ndarray, pass_index: int) -> np.ndarray:
    """The pixels beside the target on each of its rows, past FLANK_GAP_PX of it in any
    direction, that no object, the ownship included, covers.
    """
    mask = index == pass_index
    beside = np.zeros_like(mask)
    for y in np.flatnonzero(mask.any(axis=1)):
        xs = np.flatnonzero(mask[y])
        reach = FLANK_GAP_PX + flank_px(xs[-1] - xs[0] + 1)
        beside[y, max(xs[0] - reach, 0) : xs[0]] = True
        beside[y, xs[-1] + 1 : xs[-1] + 1 + reach] = True
    gap = np.ones((2 * FLANK_GAP_PX + 1,) * 2, np.uint8)
    near = cv2.dilate(mask.astype(np.uint8), gap).astype(bool)
    return beside & (index == 0) & ~near


def background(
    lab: np.ndarray, mask: np.ndarray, beside: np.ndarray
) -> np.ndarray | None:
    """At a target's pixels and its flanks, each row's `_line`, or the nearest row's
    that has a flank; NaN elsewhere. None if no row has a flank.

    Args:
        lab: The frame in L*a*b*.
        mask: The target's pixels.
        beside: The target's flanks.
    """
    rows = np.flatnonzero(mask.any(axis=1))
    lines = {y: _line(lab[y], mask[y], beside[y]) for y in rows if beside[y].any()}
    if not lines:
        return None
    measured = np.array(list(lines))
    behind = np.full(lab.shape, np.nan, np.float32)
    for y in rows:
        points = lines[measured[np.abs(measured - y).argmin()]]
        where = np.flatnonzero(mask[y] | beside[y])
        if len(points) == 1:
            behind[y, where] = points[0][1]
            continue
        (xl, left), (xr, right) = points
        t = (where - xl) / (xr - xl)
        if y not in lines:
            t = t.clip(0, 1)
        behind[y, where] = left + np.outer(t, right - left)
    return behind


def _line(
    lab: np.ndarray, mask: np.ndarray, beside: np.ndarray
) -> list[tuple[float, np.ndarray]]:
    """Each flank of a row as (mean column, median L*a*b*)."""
    x0 = np.flatnonzero(mask)[0]
    xs = np.flatnonzero(beside)
    sides = [xs[xs < x0], xs[xs > x0]]
    return [(s.mean(), np.median(lab[s], axis=0)) for s in sides if len(s)]


def horizon_px(camera: CameraCalibration, radius_m: float) -> list[tuple[float, float]]:
    """Where rays from the camera graze the sea, at evenly spaced columns.

    The sea is z = -(x^2 + y^2) / 2R. A ray C + t d meets it where a t^2 + b t + c = 0,
    with a = (dx^2 + dy^2) / 2R, b = dz + (cx dx + cy dy) / R and
    c = cz + (cx^2 + cy^2) / 2R, and grazes it where b^2 = 4 a c. Down a column d is
    linear in the row, so grazing is a quadratic in the row; its root with b < 0
    grazes in front of the camera.
    """
    if camera.distortion is not None:
        return _fisheye_horizon(camera, radius_m)
    T_world_camera = np.array(camera.extrinsics["world"])
    R_world_camera, (cx, cy, cz) = T_world_camera[:3, :3], T_world_camera[:3, 3]
    k_inv = np.linalg.inv(camera.K)
    u = np.linspace(0.0, camera.width_px, HORIZON_POINTS)
    p = R_world_camera @ k_inv @ np.stack([u - 0.5, np.zeros_like(u), np.ones_like(u)])
    q = R_world_camera @ k_inv @ np.array([0.0, 1.0, 0.0])
    b0 = p[2] + (cx * p[0] + cy * p[1]) / radius_m
    b1 = q[2] + (cx * q[0] + cy * q[1]) / radius_m
    s = 2 * (cz + (cx * cx + cy * cy) / (2 * radius_m)) / radius_m
    qa = b1 * b1 - s * (q[0] ** 2 + q[1] ** 2)
    qb = 2 * b0 * b1 - 2 * s * (p[0] * q[0] + p[1] * q[1])
    qc = b0 * b0 - s * (p[0] ** 2 + p[1] ** 2)
    with np.errstate(invalid="ignore"):
        root = np.sqrt(qb * qb - 4 * qa * qc)
    roots = (-qb + np.stack([root, -root])) / (2 * qa)
    v = np.where(b0 + roots[0] * b1 < 0, roots[0], roots[1]) + 0.5
    keep = (v >= 0) & (v <= camera.height_px)
    return [(float(x), float(y)) for x, y in zip(u[keep], v[keep], strict=True)]


def _fisheye_horizon(
    camera: CameraCalibration, radius_m: float
) -> list[tuple[float, float]]:
    """`horizon_px` for a fisheye, whose rays are not linear down a column: each column
    is walked a row at a time, and the graze is where b^2 - 4 a c changes sign.
    """
    T_world_camera = np.array(camera.extrinsics["world"])
    R_world_camera, (cx, cy, cz) = T_world_camera[:3, :3], T_world_camera[:3, 3]
    assert camera.distortion is not None
    u = np.linspace(0.0, camera.width_px, HORIZON_POINTS)
    v = np.arange(camera.height_px + 1, dtype=float)
    columns, rows = np.meshgrid(u, v)
    right, down = columns - 0.5 - camera.K[0][2], rows - 0.5 - camera.K[1][2]
    ray = fisheye.direction(right, down, camera.distortion, camera.K[0][0])
    d = ray @ R_world_camera.T
    a = (d[..., 0] ** 2 + d[..., 1] ** 2) / (2 * radius_m)
    b = d[..., 2] + (cx * d[..., 0] + cy * d[..., 1]) / radius_m
    c = cz + (cx * cx + cy * cy) / (2 * radius_m)
    graze = b * b - 4 * a * c
    crossing = (graze[:-1] * graze[1:] < 0) & (b[:-1] < 0)
    found = []
    for x, flips, column in zip(u, crossing.T, graze.T, strict=True):
        crossings = np.flatnonzero(flips)
        if crossings.size:
            i = int(crossings[0])
            found.append((float(x), float(i + column[i] / (column[i] - column[i + 1]))))
    return found


def agcs(folder: Path) -> dict[str, Toning]:
    """Each camera's AGC, by name, as its thermal frames record it, the default for a
    camera with none, or for every camera in a folder without labels. A merged set is
    refused.

    Args:
        folder: One seed's render output, whose labels record each frame's AGC.
    """
    found: dict[str, Toning] = defaultdict(Agc)
    path = folder / FILENAME
    if not path.exists():
        return found
    labels = Labels.model_validate_json(path.read_text())
    if "scenarios" in labels.info:
        raise ValueError(f"{folder}: a merged set; use each seed's folder on its own")
    found.update((i.camera, i.agc) for i in labels.images if i.agc is not None)
    return found
