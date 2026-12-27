"""Real coasts, from open map data."""

import tomllib
from functools import cache
from importlib import resources
from pathlib import Path

import numpy as np
from pydantic import Field

from seascape.assets import File, cache_path, download
from seascape.model import FrozenModel
from seascape.physics.buildings import Style
from seascape.physics.coasts import Chart, Relief, Structure
from seascape.physics.terrain import Shore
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


class Coast(FrozenModel):
    """A coast's two files, what its houses, woods and shore look like, and how high
    over its mean sea the tide marks its quays.
    """

    description: str = Field(min_length=1)
    style: Style
    woods: WoodsName
    shore: Shore
    high_water_m: float = Field(ge=0.0)
    map: File
    terrain: File

    def cached(self, name: str) -> bool:
        """Whether both files have been downloaded; `load` checks them."""
        files = (("map", self.map), ("terrain", self.terrain))
        return all(cache_path(f"{name}_{part}", f.url).exists() for part, f in files)


@cache
def library() -> dict[str, Coast]:
    """Every coast in the library, by name."""
    with LIBRARY.open("rb") as handle:
        return {name: Coast(**body) for name, body in tomllib.load(handle).items()}


def _arrays(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as archive:
        return dict(archive)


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
        structures=[
            Structure(rings[ring], kind, height_m if height_m > 0.0 else None)
            for ring, kind, height_m in zip(
                outer, drawn["kind"].tolist(), drawn["height_m"].tolist(), strict=True
            )
        ],
    )
