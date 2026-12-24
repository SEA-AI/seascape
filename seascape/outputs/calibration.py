"""The geometry a render was made with, written beside its images.

Imports no Blender, so a consumer reads it without the bpy wheel.
"""

import math
from pathlib import Path
from typing import Literal, cast

import numpy as np
from pydantic import ConfigDict, Field

from seascape import atomic
from seascape.config import Band, Camera, Crop
from seascape.model import Model
from seascape.physics import fisheye

FILENAME = "calibration.json"

type Row3 = tuple[float, float, float]
type Row4 = tuple[float, float, float, float]
type Matrix3 = tuple[Row3, Row3, Row3]
type Matrix4 = tuple[Row4, Row4, Row4, Row4]
type Frame = Literal["world", "ownship", "head"]


def intrinsics(camera: Camera) -> Matrix3:
    """`camera`'s K. Blender's frame spans pixel edges, so its centre is half a pixel
    past OpenCV's.
    """
    f, w, h = camera.focal_px, camera.width_px, camera.height_px
    return (f, 0.0, (w - 1) / 2), (0.0, f, (h - 1) / 2), (0.0, 0.0, 1.0)


def write_json(model: Model, path: Path) -> Path:
    """`model` as JSON at `path`, whole or not at all: a reader never sees half."""
    with atomic.replacing(path) as partial:
        partial.write_text(model.model_dump_json(indent=2) + "\n")
    return path


def matrix4(m: np.ndarray) -> Matrix4:
    """A (4, 4) array as the rows a calibration stores."""
    return cast(Matrix4, tuple(map(tuple, m.tolist())))


class _Record(Model):
    # Another writer's file, or a newer one, carries fields this reader has no use for.
    model_config = ConfigDict(extra="ignore")


class CameraCalibration(_Record):
    """A pinhole, or with `distortion` a fisheye, in OpenCV's conventions.

    Camera frame: +X right, +Y down, +Z along the optical axis. Pixel centres sit at
    integer coordinates.
    """

    name: str
    band: Band
    image: str = Field(description="relative to the calibration file's folder")
    rig: str
    model: str | None = None
    pitch_um: float | None = Field(
        default=None, gt=0.0, description="Pixel pitch, where the camera sets one."
    )
    width_px: int = Field(gt=0)
    height_px: int = Field(gt=0)
    K: Matrix3
    distortion: tuple[float, float, float, float] | None = Field(
        default=None,
        description="OpenCV's fisheye k1..k4, with K's fx the scale of the distorted "
        "angle. Unset, a pinhole.",
    )
    extrinsics: dict[str, Matrix4] = Field(
        min_length=1,
        description=(
            "camera to each named frame: world (+X east, +Y north, +Z up, at sea "
            "level under the ownship's start), ownship (+X starboard, +Y bow, +Z up, "
            "moving with the hull) and head (+Y along its axis, panned and tilted)"
        ),
    )

    @property
    def hfov_deg(self) -> float:
        """The field angle across the image width."""
        (fx, _, cx), _, _ = self.K
        # A crop can put the principal point off centre.
        reach = np.array([cx + 0.5, self.width_px - 0.5 - cx])
        if self.distortion is None:
            return math.degrees(np.arctan(reach / fx).sum())
        angles = fisheye.theta(reach, self.distortion, fx)
        return math.degrees(angles.sum())

    @classmethod
    def planned(cls, name: str, camera: Camera, rig: str) -> "CameraCalibration":
        """`camera` as a render of rig `rig` calibrates it, in that rig's head's frame
        only: what a video's footprint needs before anything is built.
        """
        T_head_camera = matrix4(camera.pose())
        return cls(
            name=name,
            band=camera.band,
            image="",
            rig=rig,
            width_px=camera.width_px,
            height_px=camera.height_px,
            K=intrinsics(camera),
            distortion=camera.lens.fisheye,
            extrinsics={"head": T_head_camera},
        )

    def pixels(self, points: np.ndarray) -> np.ndarray:
        """Where the camera images world `points`, (N, 3): (M, 2) columns and rows,
        off the frame included, of the M ahead of it.

        Limitation: a fisheye whose k turn the image radius back before 90 deg images
        a point past there inside the frame.
        """
        T_world_camera = np.array(self.extrinsics["world"])
        # Row vectors, so this is R_camera_world.
        seen = (points - T_world_camera[:3, 3]) @ T_world_camera[:3, :3]
        seen = seen[seen[:, 2] > 0.0]
        ahead = seen[:, :2] / seen[:, 2:]
        if self.distortion is not None:
            return fisheye.project(ahead, self.distortion, np.array(self.K))
        (fx, _, cx), (_, fy, cy), _ = self.K
        return ahead * (fx, fy) + (cx, cy)

    def cropped(self, crop: Crop) -> "CameraCalibration":
        """The camera that sees what `crop` leaves of this one's frame."""
        (fx, _, cx), (_, fy, cy), _ = self.K
        return self.model_copy(
            update={
                "width_px": self.width_px - crop.left_px - crop.right_px,
                "height_px": self.height_px - crop.top_px - crop.bottom_px,
                "K": (
                    (fx, 0.0, cx - crop.left_px),
                    (0.0, fy, cy - crop.top_px),
                    (0.0, 0.0, 1.0),
                ),
            }
        )


class Calibration(_Record):
    """Every camera of a render, as `FILENAME` in its folder."""

    cameras: list[CameraCalibration] = Field(min_length=1)
    raw: list[CameraCalibration] = Field(
        default_factory=list,
        description="The cameras a rig's videos were made from, as they rendered.",
    )

    def write(self, folder: Path) -> Path:
        """Write to `folder`; the file written."""
        return write_json(self, folder / FILENAME)

    @classmethod
    def read(cls, folder: Path) -> "Calibration":
        """The calibration in `folder`."""
        return cls.model_validate_json((folder / FILENAME).read_text())
