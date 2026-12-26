"""Asset manifest: where a mesh comes from, and the download cache."""

import hashlib
import math
import os
import re
import shutil
import tomllib
import urllib.error
import urllib.request
from abc import abstractmethod
from collections import Counter
from functools import cache
from http import HTTPStatus
from importlib import resources
from pathlib import Path, PurePosixPath
from typing import IO, Annotated, ClassVar, Literal, override
from urllib.parse import urlsplit

from pydantic import Field, TypeAdapter, field_validator, model_validator

from seascape import atomic
from seascape.model import FrozenModel
from seascape.physics.thermal import ZoneName

_XDG = os.environ.get("XDG_CACHE_HOME", "")
CACHE = (Path(_XDG) if _XDG.startswith("/") else Path.home() / ".cache") / "seascape"
HUB = "huggingface.co"
# Python's own default is none, so a server that stops sending hangs the build:
# https://docs.python.org/3/library/socket.html#socket.setdefaulttimeout.
TIMEOUT_S = 30.0
_REFUSED = (HTTPStatus.UNAUTHORIZED, HTTPStatus.FORBIDDEN, HTTPStatus.NOT_FOUND)
MANIFEST = resources.files("seascape.assets") / "assets.toml"


SHA256 = r"^[0-9a-f]{64}$"
ISLAND_ID = r"^(0|[1-9][0-9]*)$"


class File(FrozenModel):
    """A file fetched from `url` and checked against `sha256`: one a mesh reads beside
    itself, such as a glTF's buffer or a texture, or a sky photo.
    """

    url: str
    sha256: str = Field(pattern=SHA256)


Range = Annotated[tuple[float, float], Field(description="Lowest and highest, 0-1.")]


class Rule(FrozenModel):
    """A zone for the islands of one material whose means of its Principled BSDF
    inputs all fall in the given ranges. Scoped to a material, since a map one slot
    gets right another may not.
    """

    material: str
    zone: ZoneName
    metallic: Range | None = None
    roughness: Range | None = None
    alpha: Range | None = None

    @model_validator(mode="after")
    def _bounded(self) -> "Rule":
        if not self.ranges:
            raise ValueError("a rule needs a range")
        if any(not 0.0 <= lo <= hi <= 1.0 for lo, hi in self.ranges.values()):
            raise ValueError("a range runs low to high within 0-1")
        return self

    @property
    def ranges(self) -> dict[str, tuple[float, float]]:
        """Each input's range, for those the rule bounds."""
        channels = ("metallic", "roughness", "alpha")
        return {k: v for k in channels if (v := getattr(self, k)) is not None}


class Zones(FrozenModel):
    """Each material's zone, and the islands that differ from their material's: those
    listed, then those the first matching rule names.

    An island is the faces of one material in one object that touch at a vertex, and at
    a UV where the material is textured, numbered by object name, then first face, as
    `zones.parts` imports them.

    Attributes:
        island_count: The import's island count and `Parts.island_digest`: an importer
            that adds, drops or reorders faces renumbers the islands, and fails the
            check.
    """

    materials: dict[str, ZoneName] = Field(min_length=1)
    island_count: int | None = Field(default=None, ge=1)
    island_digest: str | None = Field(default=None, pattern=r"^[0-9a-f]{16}$")
    islands: dict[int, ZoneName] = Field(default_factory=dict)
    rules: list[Rule] = Field(default_factory=list)

    @field_validator("islands", mode="before")
    @classmethod
    def _canonical(cls, islands: object) -> object:
        """Refuses ids such as "00" and "+1", which coerce to one that reads as another
        key.
        """
        if isinstance(islands, dict) and any(
            not isinstance(k, str) or not re.fullmatch(ISLAND_ID, k) for k in islands
        ):
            raise ValueError(f"island ids are written {ISLAND_ID}")
        return islands

    @model_validator(mode="after")
    def _counted(self) -> "Zones":
        fingerprint = (self.island_count, self.island_digest)
        if self.islands and None in fingerprint:
            raise ValueError("islands need island_count and island_digest")
        if not self.islands and fingerprint != (None, None):
            raise ValueError("island_count and island_digest need islands")
        if self.island_count is not None and any(
            not 0 <= i < self.island_count for i in self.islands
        ):
            raise ValueError(f"an island id is outside 0-{self.island_count - 1}")
        if unknown := {r.material for r in self.rules} - set(self.materials):
            raise ValueError(f"a rule names no material of these: {sorted(unknown)}")
        return self


Material = Literal["steel", "grp", "rubber", "wood", "polyethylene"]


class _Mesh(FrozenModel):
    """What every asset's mesh is, whatever its kind.

    Attributes:
        draught_m: Required: a default of zero floats the hull and looks almost right.
        weathered: Textures already show wear: they are its wear in both bands, and
            `wear` does nothing to it.
    """

    kind: str
    supercategory: ClassVar[str]
    still: ClassVar[bool] = True

    description: str = Field(min_length=1)
    material: Material
    category: str = Field(min_length=1)
    category_id: int = Field(ge=1)
    url: str
    sha256: str = Field(pattern=SHA256)
    files: dict[str, File] = Field(default_factory=dict)
    draught_m: float = Field(ge=0.0)
    draught_range_m: tuple[float, float] | None = None
    triangles: int = Field(gt=0)
    texture_px: tuple[int, ...]
    licence: str = Field(min_length=1)
    attribution: str = Field(min_length=1)
    zones: Zones | None = None
    weathered: bool = False
    colours: dict[str, Annotated[str, Field(pattern=r"^#[0-9A-Fa-f]{6}$")]] = Field(
        default_factory=dict
    )
    colour: str | None = None

    @model_validator(mode="after")
    def _paintable(self) -> "_Mesh":
        if self.colours and not self.paint_hull:
            raise ValueError("colours need a material zoned paint_hull to cover")
        if self.colour in self.colours:
            raise ValueError(f"{self.colour} is its own colour, not another")
        return self

    @property
    def sold_in(self) -> set[str]:
        """Every colour an object of it may ask for: its own, if named, and the
        others.
        """
        return set(self.colours) | ({self.colour} if self.colour else set())

    @property
    def paint_hull(self) -> set[str]:
        """The materials its colours cover."""
        zoned = {} if self.zones is None else self.zones.materials
        return {m for m, zone in zoned.items() if zone == "paint_hull"}

    @abstractmethod
    def scale(self, size: tuple[float, float, float]) -> float:
        """Metres per mesh unit, from the mesh's extent along x, y and z."""

    def centre(
        self, low: tuple[float, float, float], high: tuple[float, float, float]
    ) -> tuple[float, float]:
        """Where the root goes in x and y, from the fitted box's corners."""
        return (low[0] + high[0]) / 2, (low[1] + high[1]) / 2

    @property
    @abstractmethod
    def size(self) -> str:
        """How big it is, in words."""

    @property
    def textures(self) -> str:
        sizes = Counter(self.texture_px)
        return ", ".join(f"{n} x {px} px" for px, n in sizes.items()) or "-"

    def row(self) -> tuple[str, ...]:
        return (
            self.kind,
            self.category,
            self.size,
            f"{self.triangles:,}",
            self.textures,
            self.licence,
        )

    @model_validator(mode="after")
    def _draught_in_range(self) -> "_Mesh":
        if self.draught_range_m is None:
            return self
        lightest_m, deepest_m = self.draught_range_m
        if not 0.0 <= lightest_m <= self.draught_m <= deepest_m:
            raise ValueError(
                f"draught_m {self.draught_m} is outside draught_range_m "
                f"{self.draught_range_m}"
            )
        return self

    @field_validator("files")
    @classmethod
    def _beside_the_mesh(cls, files: dict[str, File]) -> dict[str, File]:
        for path in map(PurePosixPath, files):
            if path.is_absolute() or ".." in path.parts:
                raise ValueError(f"{path} is outside the mesh's folder")
        return files


class Hull(_Mesh):
    """A vessel, fitted bow to stern.

    Attributes:
        bow_deg: Bearing of the mesh's bow as authored. The build turns it to +Y.
    """

    kind: Literal["hull"]
    supercategory: ClassVar[str] = "vessel"
    still: ClassVar[bool] = False
    length_m: float = Field(gt=0.0)
    bow_deg: float = 0.0

    @override
    def scale(self, size: tuple[float, float, float]) -> float:
        return self.length_m / size[1]

    @property
    @override
    def size(self) -> str:
        return f"{self.length_m:.3g} m long"


class Buoy(_Mesh):
    """A float with no bow, fitted keel to top."""

    kind: Literal["buoy"]
    supercategory: ClassVar[str] = "buoy"
    height_m: float = Field(gt=0.0)
    bow_deg: ClassVar[float] = 0.0

    @override
    def scale(self, size: tuple[float, float, float]) -> float:
        return self.height_m / size[2]

    @property
    @override
    def size(self) -> str:
        return f"{self.height_m:.3g} m tall"


class Debris(_Mesh):
    """Something adrift with no bow, fitted along its longest side."""

    kind: Literal["debris"]
    supercategory: ClassVar[str] = "debris"
    length_m: float = Field(gt=0.0)
    bow_deg: ClassVar[float] = 0.0

    @override
    def scale(self, size: tuple[float, float, float]) -> float:
        return self.length_m / max(size[0], size[1])

    @property
    @override
    def size(self) -> str:
        return f"{self.length_m:.3g} m long"


class Rotor(FrozenModel):
    """A turbine's hub and blades, and the speed its controller turns them at.

    Attributes:
        node: An empty at the hub whose +Y is the shaft, pointing upwind; hub and blades
            under it. Unique across the manifest's files, so an import never renames it.
        hub_height_m: Above the waterline.
    """

    node: str = Field(min_length=1)
    diameter_m: float = Field(gt=0.0)
    hub_height_m: float = Field(gt=0.0)
    blades: int = Field(gt=0)
    tip_speed_ratio: float = Field(gt=0.0)
    min_rpm: float = Field(ge=0.0)
    rated_rpm: float = Field(gt=0.0)
    cut_in_mps: float = Field(ge=0.0)
    cut_out_mps: float = Field(gt=0.0)

    @model_validator(mode="after")
    def _ordered(self) -> "Rotor":
        if self.min_rpm > self.rated_rpm or self.cut_in_mps >= self.cut_out_mps:
            raise ValueError(f"{self.node}: min_rpm > rated_rpm or cut_in >= cut_out")
        return self

    def rpm(self, hub_mps: float) -> float:
        """At the hub's wind: parked outside cut-in and cut-out, else the speed that
        holds the tip-speed ratio, between minimum and rated.
        """
        if not self.cut_in_mps <= hub_mps <= self.cut_out_mps:
            return 0.0
        tracking = 60.0 * self.tip_speed_ratio * hub_mps / (math.pi * self.diameter_m)
        return min(max(tracking, self.min_rpm), self.rated_rpm)

    @property
    def symmetry_rad(self) -> float:
        """The turn that carries each blade onto the next one's place."""
        return 2.0 * math.pi / self.blades

    def symmetry_period_s(self, rpm: float) -> float:
        """Seconds per `symmetry_rad` at `rpm`."""
        return 60.0 / (self.blades * rpm)


class Turbine(_Mesh):
    """A wind turbine on its foundation, fitted keel to blade tip, rotor to +Y.

    Stands where a farm puts it, yawed into the wind; only its rotor turns.
    """

    kind: Literal["turbine"]
    supercategory: ClassVar[str] = "structure"
    height_m: float = Field(gt=0.0)
    bow_deg: float = 0.0
    rotor: Rotor

    @override
    def scale(self, size: tuple[float, float, float]) -> float:
        return self.height_m / size[2]

    @override
    def centre(
        self, low: tuple[float, float, float], high: tuple[float, float, float]
    ) -> tuple[float, float]:
        return 0.0, 0.0

    @property
    @override
    def size(self) -> str:
        return f"{self.rotor.diameter_m:.3g} m rotor"


type Asset = Annotated[Hull | Buoy | Debris | Turbine, Field(discriminator="kind")]


@cache
def manifest() -> dict[str, Asset]:
    """Every mesh in the manifest, by name."""
    with MANIFEST.open("rb") as handle:
        body = tomllib.load(handle)
    return TypeAdapter(dict[str, Asset]).validate_python(body)


def digest(path: Path) -> str:
    """`path`'s SHA-256, as the manifest records it."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def fetch(name: str) -> Path:
    """The cached mesh for `name`, and the files it reads, downloaded once."""
    asset = manifest()[name]
    for path, file in asset.files.items():
        _get(local(name).parent / path, file.url, file.sha256)
    return _get(local(name), asset.url, asset.sha256)


def cached(name: str) -> bool:
    """Whether `fetch` would download nothing."""
    files = [local(name).parent / path for path in manifest()[name].files]
    return all(path.exists() for path in [local(name), *files])


def local(name: str) -> Path:
    """Where `fetch` keeps the mesh for `name`."""
    asset = manifest()[name]
    if asset.files:
        return CACHE / name / PurePosixPath(asset.url).name
    return cache_path(name, asset.url)


def cache_path(name: str, url: str) -> Path:
    """Where the cache keeps `name`, with the suffix its download carries."""
    return CACHE / f"{name}{PurePosixPath(url).suffix}"


def download(name: str, url: str, sha256: str) -> Path:
    """The cached file for `name`, downloaded again whenever it misses `sha256`."""
    return _get(cache_path(name, url), url, sha256)


def _hub_token() -> str | None:
    """The Hugging Face login its own tools keep, where they keep it:
    https://huggingface.co/docs/huggingface_hub/package_reference/environment_variables.
    """
    # A header with the newline a secret file ends in raises an error that quotes it:
    # test_a_token_s_newline_is_dropped.
    if token := os.environ.get("HF_TOKEN", "").strip():
        return token
    cache = os.environ.get("XDG_CACHE_HOME") or "~/.cache"
    home = os.environ.get("HF_HOME") or f"{cache}/huggingface"
    kept = Path(os.environ.get("HF_TOKEN_PATH") or f"{home}/token").expanduser()
    return kept.read_text().strip() or None if kept.exists() else None


def _open(url: str) -> IO[bytes]:
    """`url`'s body, logged in to Hugging Face only where it asks for that.

    The token stays off the redirect to the store that serves the file.
    """
    try:
        return urllib.request.urlopen(url, timeout=TIMEOUT_S)
    except urllib.error.HTTPError as error:
        if error.code != HTTPStatus.UNAUTHORIZED or urlsplit(url).hostname != HUB:
            raise
    request = urllib.request.Request(url)
    if token := _hub_token():
        request.add_unredirected_header("Authorization", f"Bearer {token}")
        try:
            return urllib.request.urlopen(request, timeout=TIMEOUT_S)
        except urllib.error.HTTPError as error:
            if error.code not in _REFUSED:
                raise
    raise PermissionError(
        f"{url} is private: log in to Hugging Face with an account that can read it,"
        " by `uvx hf auth login` or HF_TOKEN"
    )


def _get(path: Path, url: str, sha256: str) -> Path:
    if path.exists() and digest(path) == sha256:
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic.replacing(path) as part:
        with _open(url) as response, part.open("wb") as out:
            shutil.copyfileobj(response, out)
        if (got := digest(part)) != sha256:
            raise ValueError(f"{url}: sha256 {got}, manifest says {sha256}")
    return path
