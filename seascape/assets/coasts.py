"""Real coasts, from open map data."""

import tomllib
from functools import cache
from importlib import resources
from itertools import pairwise
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from pydantic import Field, field_validator

from seascape.assets import File, cache_path, download
from seascape.model import FrozenModel
from seascape.physics.buildings import Style
from seascape.physics.coasts import Chart, Relief, Structure, steepled
from seascape.physics.lighthouses import Tower
from seascape.physics.palms import PalmName
from seascape.physics.terrain import Shore
from seascape.physics.thermal import ZoneName
from seascape.physics.trees import WoodsName

LIBRARY = resources.files("seascape.assets") / "coasts.toml"
# The words each source asks for: https://www.openstreetmap.org/copyright, article 6 of
# https://documentation.dataspace.copernicus.eu/APIs/SentinelHub/Data/DEM/resources/license/License-COPDEM-30.pdf
# and https://esa-worldcover.org/en/data-access.
MAP_CREDIT = "© OpenStreetMap contributors, ODbL 1.0"
TERRAIN_CREDIT = (
    "Produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence "
    "and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; "
    "all rights reserved. The organisations in charge of the Copernicus programme by "
    "law or by delegation do not incur any liability for any use of the Copernicus "
    "WorldDEM-30. © ESA WorldCover project 2021 / Contains modified Copernicus "
    "Sentinel data (2021) processed by ESA WorldCover consortium, CC BY 4.0"
)


class _Standing(FrozenModel):
    """A building a place is known by, and where it stands.

    Attributes:
        east_m: From the chart's middle, as `north_m`.
        facing_deg: Where its front looks, clockwise from the chart's north.
    """

    description: str = Field(min_length=1)
    east_m: float
    north_m: float
    facing_deg: float = Field(ge=0.0, lt=360.0)


class Modelled(_Standing, File):
    """A landmark modelled whole: metres, its foot at the origin and its front to the
    glTF's +Z.

    Attributes:
        zones: What each of its materials is in LWIR.
    """

    kind: Literal["model"]
    licence: str = Field(min_length=1)
    attribution: str = Field(min_length=1)
    zones: dict[str, ZoneName] = Field(min_length=1)

    @property
    def credit(self) -> str:
        """What it is, whose model it is and under what licence."""
        return f"{self.description} {self.attribution}, {self.licence}"


class Lighthouse(_Standing):
    """A landmark grown from a few sizes."""

    kind: Literal["lighthouse"]
    tower: Tower

    @property
    def credit(self) -> str:
        """What it is: a tower grown here owes nobody a credit."""
        return self.description

    @field_validator("tower")
    @classmethod
    def _buildable(cls, tower: Tower) -> Tower:
        tops_m = [0.0, *(stage.to_m for stage in tower.stages)]
        tops_m += [tower.glass_m, tower.height_m]
        if any(high <= low for low, high in pairwise(tops_m)):
            raise ValueError(
                f"stages, glass and roof must each top what is under them, got {tops_m}"
            )
        if not tower.stages or tower.lantern_m <= 0.0:
            raise ValueError(f"a tower needs a stage and a lantern, got {tower}")
        for stage in tower.stages:
            if min(stage.foot_m, stage.head_m) <= 0.0:
                raise ValueError(f"widths must be > 0, got {stage}")
            if 0.0 != stage.gallery_m <= stage.head_m:
                raise ValueError(
                    f"a gallery must stand out from its stage, got {stage}"
                )
        top = tower.stages[-1]
        if tower.lantern_m > max(top.head_m, top.gallery_m):
            raise ValueError(f"a lantern must fit on its last stage, got {tower}")
        return tower


type Landmark = Annotated[Modelled | Lighthouse, Field(discriminator="kind")]


class PalmRow(FrozenModel):
    """Palms of one kind along a line, in metres from the chart's middle.

    Attributes:
        line_m: Its corners, (east, north).
        spacing_m: Between two palms.
    """

    kind: PalmName
    line_m: list[tuple[float, float]] = Field(min_length=2)
    spacing_m: float = Field(gt=0.0)


class Coast(FrozenModel):
    """A coast's two files, its landmarks and rows of palms, what its houses, woods and
    shore look like, and how high over its mean sea the tide marks its quays.
    """

    description: str = Field(min_length=1)
    style: Style
    woods: WoodsName
    shore: Shore
    high_water_m: float = Field(ge=0.0)
    map: File
    terrain: File
    landmarks: dict[str, Landmark] = Field(default_factory=dict)
    palms: list[PalmRow] = Field(default_factory=list)

    def cached(self, name: str) -> bool:
        """Whether every file has been downloaded; a build checks them."""
        files = [
            ("map", self.map),
            ("terrain", self.terrain),
            *(
                (which, mark)
                for which, mark in self.landmarks.items()
                if isinstance(mark, File)
            ),
        ]
        return all(
            cache_path(f"{name}_{part}", file.url).exists() for part, file in files
        )


@cache
def library() -> dict[str, Coast]:
    """Every coast in the library, by name."""
    with LIBRARY.open("rb") as handle:
        return {name: Coast(**body) for name, body in tomllib.load(handle).items()}


def _arrays(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as archive:
        return dict(archive)


def landmark(name: str, which: str, file: Modelled) -> Path:
    """The mesh of the landmark `which` on the coast `name`, downloaded once."""
    return download(f"{name}_{which}", file.url, file.sha256)


def load(name: str) -> Chart:
    """The coast `name`, downloaded once."""
    coast = library()[name]
    paths = (
        download(f"{name}_{part}", file.url, file.sha256)
        for part, file in (("map", coast.map), ("terrain", coast.terrain))
    )
    drawn, terrain = map(_arrays, paths)
    corner_m, ring_of = drawn["corner_m"], drawn["ring_of"]
    rings = np.split(corner_m.astype(float), np.cumsum(drawn["corners"])[:-1])
    _, outer = np.unique(ring_of, return_index=True)
    return Chart(
        half_m=float(drawn["half_m"]),
        land=drawn["land"],
        near=Relief(
            float(terrain["near_half_m"]),
            terrain["near_ground_m"],
            terrain["near_cover"],
        ),
        far=Relief(
            float(terrain["far_half_m"]), terrain["far_ground_m"], terrain["far_cover"]
        ),
        structures=steepled(
            [
                Structure(rings[ring], kind, height_m if height_m > 0.0 else None)
                for ring, kind, height_m in zip(
                    outer,
                    drawn["kind"].tolist(),
                    drawn["height_m"].tolist(),
                    strict=True,
                )
            ]
        ),
    )
