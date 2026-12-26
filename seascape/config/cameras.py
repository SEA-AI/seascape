"""Cameras, and the rigs that carry them."""

import math
from typing import Annotated, Literal, NamedTuple, get_args

import numpy as np
from pydantic import (
    Discriminator,
    Field,
    Tag,
    model_validator,
)

from seascape import angles
from seascape.model import Model
from seascape.physics import fisheye
from seascape.physics.colour import Tone

type Band = Literal["eo", "ir"]
BANDS: tuple[Band, ...] = get_args(Band.__value__)


type Name = Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]+$")]


class Sensor(Model):
    """What a pixel does with the light that reaches it, in EMVA 1288's terms. Without
    a full well the camera is ideal.
    """

    full_well_e: float | None = Field(
        default=None, gt=0.0, description="Saturation capacity."
    )
    dark_noise_e: float = Field(default=0.0, ge=0.0, description="Temporal dark noise.")
    gain_db: float = Field(
        default=0.0, ge=0.0, description="Analogue gain: fewer electrons fill the ADC."
    )
    adc_bits: int = Field(default=12, ge=8, le=16, description="Bits per read.")
    pitch_um: float | None = Field(
        default=None, gt=0.0, description="Pixel pitch, for the lens's diffraction."
    )
    width_px: int | None = Field(
        default=None,
        gt=0,
        description="Its columns, if more than the image's. At twice or more, the "
        "ISP demosaics and scales down, so each pixel averages its sites; below, the "
        "sensor reads at the image's pitch.",
    )
    hdr_ratio: float = Field(
        default=1.0,
        ge=1.0,
        description="1 takes one exposure, which clips; above it, a second one this "
        "many times shorter, merged and tone-mapped.",
    )

    @model_validator(mode="after")
    def _a_pixel_needs_a_full_well(self) -> "Sensor":
        changed = [
            name
            for name, field in Sensor.model_fields.items()
            if getattr(self, name) != field.default
        ]
        if self.full_well_e is None and changed:
            raise ValueError("a sensor's settings need its full_well_e")
        return self


class Lens(Model):
    """What the optics do beyond the pinhole."""

    vignetting: bool = Field(
        default=False, description="Natural falloff, cos^4 of the field angle."
    )
    # After ISO 9358's veiling glare index. Judgement: the default, for a clean lens.
    veiling_glare: float = Field(
        default=0.02,
        ge=0.0,
        lt=1.0,
        description="The share of the light the lens scatters across the frame. Only "
        "an 8-bit EO frame takes it.",
    )
    f_number: float | None = Field(
        default=None,
        gt=0.0,
        description="The lens's f-number, which blurs each colour by its diffraction "
        "pattern. It needs sensor.pitch_um. Only png and jpg output use it. An LWIR "
        "camera sets microbolometer.f_number instead.",
    )
    fisheye: tuple[float, float, float, float] | None = Field(
        default=None,
        description="OpenCV's fisheye k1..k4, all 0 for an equidistant lens. Unset, "
        "a pinhole. hfov_deg is then the field angle across the image width.",
    )


class Microbolometer(Model):
    """An uncooled LWIR camera's focal plane and lens aperture. Unset, it is ideal."""

    lag_tau_s: float = Field(
        default=0.0,
        ge=0.0,
        description="Time constant of the pixel's lag, which smears a turning camera's "
        "picture: exp(-t / tau) of what a pixel saw is left after t. A still has none.",
    )
    filter_keep: float = Field(
        default=0.0,
        ge=0.0,
        lt=1.0,
        description="Share of its last output the camera's frame-to-frame filter keeps "
        "in the next, at filter_hz. It adds to the smear of lag_tau_s. The noise is "
        "given as filtered: see noise_tau_s.",
    )
    filter_hz: float | None = Field(
        default=None,
        gt=0.0,
        description="The rate the camera's filter runs at, its own frame rate.",
    )
    row_readout_s: float = Field(
        default=0.0,
        ge=0.0,
        description="Time from one row's readout to the next's, top to bottom, which "
        "shears a turning camera's picture. The middle row is read at the frame's "
        "time. A still has none.",
    )
    netd_k: float = Field(
        default=0.0,
        ge=0.0,
        description="Temporal noise: one standard deviation against a 30 C scene.",
    )
    noise_tau_s: float = Field(
        default=0.0,
        ge=0.0,
        description="Time constant of the temporal noise, as a camera's temporal "
        "filter gives it: exp(-t / tau) of it is left after t. At 0, each frame draws "
        "its own.",
    )
    fixed_pattern: float = Field(
        default=0.0,
        ge=0.0,
        description="Noise that keeps its place over a sequence: its standard "
        "deviation as a multiple of netd_k.",
    )
    pitch_um: float | None = Field(default=None, gt=0.0, description="Pixel pitch.")
    f_number: float | None = Field(
        default=None, gt=0.0, description="The lens's f-number, for its diffraction."
    )

    @model_validator(mode="after")
    def _f_number_and_pitch_go_together(self) -> "Microbolometer":
        if (self.f_number is None) != (self.pitch_um is None):
            raise ValueError("f_number and pitch_um go together")
        return self


class Agc(Model):
    """FLIR's AGC: one equalisation, with or without its information-based mode, and
    a share of linear ramp. Defaults are a Boson+'s factory settings, Product
    Datasheet 102-2013-45 Rev 100 §6.8; the presets in `presets/agc`, but
    `clahe`, are FLIR's for its Boson-based M364C LR.
    """

    information_based: bool = Field(
        default=True,
        description="Weight detail up in the histogram and add it back on top, so a "
        "hull's edges take greys a smooth sea or sky would; off, plain plateau "
        "equalisation.",
    )
    plateau: float = Field(
        default=0.07,
        gt=0.0,
        le=1.0,
        description="The most one histogram bin counts, as a fraction of the frame's "
        "pixels, or of its detail when information-based.",
    )
    # A power 1 / ace: datasheet Rev 114, Figure 28.
    ace: float = Field(
        default=0.97,
        ge=0.5,
        le=4.0,
        description="Below 1 darkens the frame for more contrast in hot content, "
        "above 1 brightens it for the cold.",
    )
    linear_fraction: float = Field(
        default=0.20,
        ge=0.0,
        le=1.0,
        description="The share of the grey range spread evenly over the frame's "
        "temperatures; the rest follows its histogram. 1 is a linear stretch.",
    )
    max_gain: float = Field(
        default=1.38,
        gt=0.0,
        description="The steepest the transfer curve may be before ACE bends it, in "
        "grey levels per 4 centikelvin, a 14-bit count, so noise on a bland frame "
        "stays faint.",
    )
    # Datasheet §6.8.10 keeps 85 % of the curve each frame, and §5.1 runs at 60 Hz.
    tau_s: float = Field(
        default=-1 / 60 / math.log(0.85),
        gt=0.0,
        description="How fast the curve follows the frame.",
    )
    level_rate_k_s: float | None = Field(
        default=None,
        gt=0.0,
        description="The fastest the curve may slide along the temperatures, so a "
        "hot target entering darkens the rest slowly; unset, only tau_s holds it.",
    )
    # Judgement: FLIR's SigmaR, which it gives no unit, in centikelvin.
    smoothing: float = Field(
        default=1250.0,
        gt=0.0,
        description="Information-based only: the edge-preserving filter's range "
        "sigma, in centikelvin; a step well past it stays background rather than "
        "detail.",
    )
    # Judgement: the M364C LR's Day preset, as the datasheet gives no default.
    detail_headroom: int = Field(
        default=25,
        ge=0,
        le=127,
        description="Information-based only: grey levels kept free at each end for "
        "the detail, so a sharpened edge does not clip.",
    )
    dde: float = Field(
        default=0.95,
        ge=0.0,
        description="Information-based only: gain on the detail, below 1 smoothing, "
        "above 1 sharpening.",
    )


class Clahe(Model):
    """Contrast-limited adaptive histogram equalisation (Zuiderveld, Graphics Gems IV,
    1994, ch. VIII.5) of the raw counts. Each tile takes its own curve, so a temperature
    is not one grey over the frame.
    """

    kind: Literal["clahe"] = Field(description="In place of FLIR's AGC.")


def _toning(value: object) -> str:
    """FLIR's takes no `kind`."""
    if isinstance(value, dict):
        return "clahe" if "kind" in value else "flir"
    return "clahe" if isinstance(value, Clahe) else "flir"


type Toning = Annotated[
    Annotated[Agc, Tag("flir")] | Annotated[Clahe, Tag("clahe")],
    Discriminator(_toning),
]


class Processing(Model):
    """The camera's ISP. All but exposure_ev and tone need a sensor."""

    # 2^±126 stays a normal float32 (IEEE 754), as the compositor computes.
    exposure_ev: float = Field(
        default=0.0,
        ge=-126.0,
        le=126.0,
        description="Stops over auto-exposure, on top of "
        "outputs.exposure_compensation_ev.",
    )
    exposure_target: float | None = Field(
        default=None,
        gt=0.0,
        lt=1.0,
        description="The mean, before tone, that auto-exposure brings the "
        "sensor's output to, clipped or, with HDR, tone-mapped. Unset, it puts the "
        "frame's log-average at ISO 12232's mid-grey.",
    )
    white_balance: Literal["fixed", "grey_world"] = Field(
        default="fixed",
        description="fixed balances by white_balance_k. grey_world has the ISP "
        "balance each frame so the mean of its unsaturated pixels is grey "
        "(Buchsbaum 1980).",
    )
    # D65 plus this stays inside Kim et al.'s cubic, 1667-25000 K (US 7,024,034), and,
    # a judgement, above 2500 K, where the locus's sRGB blue nears 0.
    white_balance_k: float = Field(
        default=0.0,
        ge=-4000.0,
        le=18000.0,
        description="How far the camera's guess of the light misses D65's 6504 K, "
        "along the Planckian locus. Positive guesses bluer light, so the frame "
        "comes out warmer. Only the fixed white balance uses it.",
    )
    sharpen: float = Field(
        default=0.0, ge=0.0, le=4.0, description="Unsharp mask amount."
    )
    tone: Tone | Literal["none"] = Field(
        default="none",
        description="The curve the ISP encodes with, in place of sRGB's: bt709 is "
        "BT.709's OETF, emor the mean response of 201 cameras and films (Grossberg "
        "& Nayar 2004). Both darken shadows and midtones. Only png and jpg output "
        "use it.",
    )


class Camera(Model):
    """One camera on a rig."""

    band: Band = Field(description="The band it sees in: eo visible, ir LWIR.")
    yaw_deg: float = Field(
        default=0.0, description="Relative to its rig's head, positive to starboard."
    )
    pitch_deg: float = Field(
        default=0.0,
        gt=-90.0,
        lt=90.0,
        description="Relative to its rig's head, negative is down.",
    )
    hfov_deg: float = Field(
        gt=0.0,
        lt=180.0,
        description="Measured across the image width, even in portrait.",
    )
    width_px: int = Field(gt=0, description="Image width.")
    height_px: int = Field(gt=0, description="Image height.")
    sensor: Sensor = Field(default_factory=Sensor)
    lens: Lens = Field(default_factory=Lens)
    processing: Processing = Field(default_factory=Processing)
    microbolometer: Microbolometer = Field(default_factory=Microbolometer)
    agc: Toning = Field(
        default_factory=Agc,
        description="How an ir jpg, and the montage, panorama and video of an ir "
        "png, turn temperature into grey.",
    )

    @model_validator(mode="after")
    def _each_band_takes_its_own_camera(self) -> "Camera":
        if self.band == "ir" and (
            (self.sensor, self.processing) != (Sensor(), Processing())
            or self.lens.f_number is not None
        ):
            raise ValueError(
                "an ir camera takes no sensor, processing or lens.f_number"
            )
        if self.band == "eo" and (self.microbolometer, self.agc) != (
            Microbolometer(),
            Agc(),
        ):
            raise ValueError("an eo camera takes no microbolometer or agc")
        bolometer = self.microbolometer
        if bolometer.filter_keep and not (bolometer.filter_hz and bolometer.lag_tau_s):
            raise ValueError("filter_keep needs a filter_hz and a lag_tau_s")
        if (
            bolometer.lag_tau_s or bolometer.row_readout_s
        ) and self.lens.fisheye is not None:
            raise ValueError("lag_tau_s and row_readout_s take a pinhole, no fisheye")
        isp = self.processing.model_copy(update={"exposure_ev": 0.0, "tone": "none"})
        if self.sensor.width_px is not None and self.sensor.width_px < self.width_px:
            raise ValueError("sensor.width_px is narrower than the image")
        if self.lens.f_number is not None and self.sensor.pitch_um is None:
            raise ValueError("lens.f_number needs a sensor.pitch_um")
        if self.sensor.full_well_e is None and isp != Processing():
            raise ValueError(
                "processing but exposure_ev and tone need a sensor.full_well_e"
            )
        if (k := self.lens.fisheye) is not None:
            if self.lens.vignetting:
                raise ValueError("lens.vignetting needs a pinhole camera")
            fisheye.polynomial(
                k, self.fisheye_focal_px, self.width_px, self.height_px, 1.0
            )
        return self

    @property
    def pitch_um(self) -> float | None:
        """An image pixel's pitch where the camera sets one: a microbolometer's, or a
        sensor's times the sites each image pixel averages.
        """
        if self.band == "ir":
            return self.microbolometer.pitch_um
        if self.sensor.pitch_um is None:
            return None
        sites_per_px = (self.sensor.width_px or self.width_px) / self.width_px
        return self.sensor.pitch_um * sites_per_px

    @property
    def focal_px(self) -> float:
        """Its `fx`: a pinhole's, or a fisheye's scale of its distorted angle."""
        if self.lens.fisheye is not None:
            return self.fisheye_focal_px
        return self.width_px / (2.0 * math.tan(math.radians(self.hfov_deg) / 2.0))

    def rays(self, x_px: np.ndarray, y_px: np.ndarray) -> np.ndarray:
        """Rays through pixels, in OpenCV's camera axes.

        Args:
            x_px: Pixels right of the image's centre, shape (n,).
            y_px: Pixels down from it, shape (n,).

        Returns:
            (n, 3) rays; a pinhole's at unit depth, a fisheye's of unit length.
        """
        if self.lens.fisheye is not None:
            k, fx = self.lens.fisheye, self.fisheye_focal_px
            return fisheye.direction(x_px, y_px, k, fx)
        return np.column_stack([x_px, y_px, np.ones_like(x_px)]) / (
            self.focal_px,
            self.focal_px,
            1.0,
        )

    def pose(self) -> np.ndarray:
        """(4, 4) `T_head_camera`, in OpenCV's axes: yawed, then pitched about its own
        transverse axis, at the head's origin.
        """
        pose = np.eye(4)
        pose[:3, :3] = angles.turned(self.yaw_deg, self.pitch_deg) @ angles.TO_CV.T
        return pose

    @property
    def fisheye_focal_px(self) -> float:
        """A fisheye's `fx`, the scale of its distorted angle in pixels."""
        assert self.lens.fisheye is not None
        return fisheye.focal_px(
            math.radians(self.hfov_deg), self.width_px, self.lens.fisheye
        )


class Identity(Model):
    """A camera's frames as they are."""

    kind: Literal["identity"] = Field(description="The video is the camera's frames.")
    camera: Name = Field(description="The rig's camera it records.")


class Crop(Model):
    """A camera's frames less rows and columns at their edges."""

    kind: Literal["crop"] = Field(description="The video is a part of each frame.")
    camera: Name = Field(description="The rig's camera it records.")
    left_px: int = Field(default=0, ge=0, description="Columns cut at the left.")
    right_px: int = Field(default=0, ge=0, description="Columns cut at the right.")
    top_px: int = Field(default=0, ge=0, description="Rows cut at the top.")
    bottom_px: int = Field(default=0, ge=0, description="Rows cut at the bottom.")


class Undistortion(Model):
    """A fisheye's frames as the pinhole its recorder dewarps them to."""

    kind: Literal["undistortion"] = Field(
        description="The video is what a pinhole in the camera's place sees."
    )
    camera: Name = Field(description="The rig's camera it records.")
    hfov_deg: float = Field(
        gt=0.0, lt=180.0, description="The pinhole's, edge to edge."
    )
    vfov_deg: float = Field(
        gt=0.0, lt=180.0, description="The pinhole's; with hfov_deg, its frame's shape."
    )
    downscale: int = Field(
        default=1, ge=1, description="The camera's rows per video row."
    )
    method: Literal["render"] = Field(
        default="render",
        description="render: Blender draws the pinhole, so no dewarp resamples it.",
    )

    def pinhole(self, camera: Camera) -> Camera:
        """The pinhole rendered in `camera`'s place, sized as the recorder's
        `Camera.undistort` sizes it: square pixels, rows over `downscale`, each side
        rounded down to even.
        """
        ratio = math.tan(math.radians(self.hfov_deg) / 2) / math.tan(
            math.radians(self.vfov_deg) / 2
        )
        width = int(int(camera.height_px * ratio) / self.downscale)
        height = int(camera.height_px / self.downscale)
        lens = camera.lens.model_dump() | {"fisheye": None}
        return Camera.model_validate(
            camera.model_dump()
            | {
                "hfov_deg": self.hfov_deg,
                "width_px": width - width % 2,
                "height_px": height - height % 2,
                "lens": lens,
            }
        )


class Stitch(Model):
    """Two cameras' frames side by side, as the pinhole between them sees them."""

    kind: Literal["horizontal_stitching"] = Field(
        description="The video is two pinholes' frames stitched into one."
    )
    cameras: tuple[Name, Name] = Field(
        description="The rig's cameras it records, left then right: pinholes of one "
        "band and size."
    )


type Video = Annotated[
    Identity | Crop | Undistortion | Stitch, Field(discriminator="kind")
]


def sources(video: Video) -> tuple[Name, ...]:
    """The rig's cameras `video` records."""
    return video.cameras if isinstance(video, Stitch) else (video.camera,)


PTU_ELEVATION_DEG = (-20.0, 20.0)


class Ptu(Model):
    """A pan-tilt unit: it holds its head's pitch, within the range a Sentry's own
    setting takes, and pans in a turn by the ptu.
    """

    elevation_deg: float = Field(
        default=0.0,
        ge=PTU_ELEVATION_DEG[0],
        le=PTU_ELEVATION_DEG[1],
        description="The pitch it holds its head at, above the horizon, the rig's "
        "`pitch_deg` included. Negative is down.",
    )


class Rig(Model):
    """One installed product: the frame its cameras sit in, at one mount point.

    Rigs a beam apart overlap in angle before they overlap in space, which leaves a
    blind wedge over the bow; coincident cameras would hide it.
    """

    model: str | None = Field(
        default=None, description="The product, such as Pod. A recording needs it."
    )
    hardware_version: str | None = Field(
        default=None,
        description="The unit's hardware version, such as Oscar_V10_1280_Gen_1, which "
        "picks the recorder's profile when a recording is replayed.",
    )
    height_m: float = Field(
        gt=0.0,
        description="Above the ownship's origin: its asset's design waterline, or "
        "the sea under a bare ownship.",
    )
    yaw_deg: float = Field(
        default=0.0,
        description="Its base's turn from the bow, where its pan reads zero; "
        "positive to starboard.",
    )
    pitch_deg: float = Field(
        default=0.0,
        gt=-90.0,
        lt=90.0,
        description="Its head's pitch before any tilt: after the pan, before its "
        "cameras' pitch. A pan-tilt unit's tilt axis holds it, so a recording's tilt "
        "counts it. Negative is down.",
    )
    ptu: Ptu | None = Field(default=None, description="What it sits on, if anything.")
    offset_x_m: float = Field(
        default=0.0, description="From the centreline, positive to starboard."
    )
    offset_y_m: float = Field(
        default=0.0, description="From the ownship's origin, positive forward."
    )
    cameras: dict[Name, Camera] = Field(
        min_length=1, description="Its cameras, by name."
    )
    videos: dict[Name, Video] = Field(
        default_factory=dict,
        description="What it records, by name, each from one camera or a stitch's "
        "two, which then go unlabelled. Unset, it records each camera whole. An exr "
        "ignores it.",
    )

    def azimuth_deg(self, off_deg: float = 0.0) -> float:
        """The azimuth `off_deg` clockwise of its base, from the bow: a pan, or a
        camera's or a buoy's azimuth off the base. Unwrapped, so a turn's sweep reads
        off the difference of two.
        """
        return self.yaw_deg + off_deg

    def pose(self, pan_deg: float = 0.0, tilt_deg: float = 0.0) -> np.ndarray:
        """(4, 4) `T_ownship_head`: at `(offset_x_m, offset_y_m, height_m)`, yawed and
        panned, then pitched
        and tilted about its own transverse axis, so a pitched head rolls its
        off-axis cameras.
        """
        pose = np.eye(4)
        pose[:3, :3] = angles.turned(
            self.azimuth_deg(pan_deg), self.pitch_deg + tilt_deg
        )
        pose[:3, 3] = self.offset_x_m, self.offset_y_m, self.height_m
        return pose

    @model_validator(mode="after")
    def _each_video_records_a_camera(self) -> "Rig":
        if clash := sorted(self.videos.keys() & self.cameras.keys()):
            raise ValueError(f"videos {clash} are named as cameras")
        recorded = [c for video in self.videos.values() for c in sources(video)]
        if missing := sorted(set(recorded) - self.cameras.keys()):
            raise ValueError(f"videos record no camera {missing}")
        if twice := sorted({c for c in recorded if recorded.count(c) > 1}):
            raise ValueError(f"cameras {twice} are in more than one video")
        if self.videos and (idle := sorted(self.cameras.keys() - set(recorded))):
            raise ValueError(f"cameras {idle} are in no video, so are not recorded")
        for name, video in self.videos.items():
            if isinstance(video, Stitch):
                left, right = (self.cameras[c] for c in video.cameras)
                shape = [(c.band, c.width_px, c.height_px) for c in (left, right)]
                if shape[0] != shape[1] or left.lens.fisheye or right.lens.fisheye:
                    raise ValueError(f"video {name} stitches unlike or fisheye cameras")
                continue
            camera = self.cameras[video.camera]
            if isinstance(video, Crop) and camera.band == "ir":
                raise ValueError(f"video {name} crops ir camera {video.camera}")
            if isinstance(video, Crop) and (
                video.left_px + video.right_px >= camera.width_px
                or video.top_px + video.bottom_px >= camera.height_px
            ):
                raise ValueError(f"video {name} crops all of {video.camera}")
        return self

    @property
    def rendered(self) -> dict[Name, Camera]:
        """Its cameras, an undistortion's as its pinhole."""
        cameras = dict(self.cameras)
        for video in self.videos.values():
            if isinstance(video, Undistortion):
                cameras[video.camera] = video.pinhole(cameras[video.camera])
        return cameras


def recorded_name(rig_name: str, name: str) -> str:
    """The name a rig's camera or video is recorded and labelled under."""
    return f"{rig_name}_{name}"


class Mount(NamedTuple):
    """A camera and the rig carrying it."""

    rig_name: str
    rig: Rig
    camera_name: str
    camera: Camera

    @property
    def name(self) -> str:
        """The camera's name, unique in the scenario."""
        return recorded_name(self.rig_name, self.camera_name)

    @property
    def video(self) -> tuple[str, Video] | None:
        """The rig's video of this camera, by the name it is recorded under, if one
        records it.
        """
        for name, video in self.rig.videos.items():
            if self.camera_name in sources(video):
                return recorded_name(self.rig_name, name), video
        return None

    @property
    def nominal_azimuth_deg(self) -> float:
        """Not the achieved boresight: the rig's pitch sits between the two yaws, so
        an off-axis camera points elsewhere. `rigs.boresight_deg` measures the
        built camera.
        """
        return self.rig.azimuth_deg(self.camera.yaw_deg)
