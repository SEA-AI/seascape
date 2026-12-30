"""Real coasts, from open map data."""

import math
import re
import tomllib
from functools import cache
from importlib import resources
from itertools import combinations, pairwise
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from pydantic import Field, field_validator

from seascape.assets import File, cache_path, download
from seascape.model import FrozenModel
from seascape.physics import keeps
from seascape.physics.boats import BoatName
from seascape.physics.buildings import (
    BRICK,
    CREAM,
    FALUN,
    GREY,
    OCHRE,
    PLASTER,
    SLATE,
    STONE,
    WHITE,
    Look,
    Rgb,
    Roof,
    Style,
)
from seascape.physics.coasts import Chart, Relief, Structure, steepled
from seascape.physics.colour import srgb_hex_decode
from seascape.physics.cranes import CraneName
from seascape.physics.keeps import Keep
from seascape.physics.lighthouses import Tower
from seascape.physics.palms import PalmName
from seascape.physics.ships import (
    BOOT_M,
    DAVIT_DOWN_M,
    FRAME_M,
    GAFF_DOWN_M,
    GALLERY_M,
    LINE_M,
    PORT_M,
    RAIL_M,
    Ship,
    ends_m,
)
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
    """What a place is known by, and where it stands.

    Attributes:
        east_m: From the chart's middle, as `north_m`.
        facing_deg: Where its front looks, clockwise from the chart's north.
    """

    description: str = Field(min_length=1)
    east_m: float
    north_m: float
    facing_deg: float = Field(ge=0.0, lt=360.0)

    @property
    def credit(self) -> str:
        """What it is: a body grown here owes nobody a credit."""
        return self.description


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


class MooredShip(_Standing):
    """A square-rigged ship that never sails, its front the bow."""

    kind: Literal["ship"]
    ship: Ship

    @field_validator("ship")
    @classmethod
    def _buildable(cls, ship: Ship) -> Ship:
        if min(ship.long_m, ship.beam_m, ship.sprit_m) <= 0.0:
            raise ValueError(f"a hull's sizes must be > 0, got {ship}")
        # Judgement: a stern's gallery takes up at most a quarter of the hull.
        if ship.long_m < 4 * GALLERY_M:
            raise ValueError(f"a hull must outrun its gallery, got {ship.long_m} m")
        if ship.rail_m <= BOOT_M + LINE_M + RAIL_M:
            raise ValueError(f"a rail must top the paint under it, got {ship.rail_m}")
        if not 0.0 <= ship.rake_deg < 45.0:
            raise ValueError(f"masts lean aft by 0 to 45 deg, got {ship.rake_deg}")
        if min([ship.sprit_up_m, *(f.up_m for f in ship.funnels)]) <= ship.rail_m:
            raise ValueError(f"bowsprit and funnels must rise over the rail: {ship}")
        return ship

    @field_validator("ship")
    @classmethod
    def _rigged(cls, ship: Ship) -> Ship:
        if not ship.masts:
            raise ValueError("a square-rigged ship needs a mast")
        for mast in ship.masts:
            ups_m = [ship.rail_m, mast.top_m, mast.cap_m, mast.trees_m, mast.truck_m]
            if any(high <= low for low, high in pairwise(ups_m)):
                raise ValueError(f"a mast's heights must rise, got {ups_m}")
            jaw_m = mast.top_m - GAFF_DOWN_M
            if mast.gaff_m < 0.0 or (mast.gaff_m and jaw_m <= ship.rail_m):
                raise ValueError(f"a gaff must clear the rail, got {mast}")
            for yard in mast.yards:
                if yard.long_m <= 0.0 or not ship.rail_m < yard.up_m < mast.truck_m:
                    raise ValueError(f"a yard must cross its mast, got {yard}")
        if len({mast.at_m for mast in ship.masts}) < len(ship.masts):
            raise ValueError(f"no two masts share a place, got {ship.masts}")
        for standing in (*ship.masts, *ship.funnels):
            if abs(standing.at_m) >= ship.long_m / 2 or standing.wide_m <= 0.0:
                raise ValueError(f"must stand on the hull, got {standing}")
        return ship

    @field_validator("ship")
    @classmethod
    def _fitted(cls, ship: Ship) -> Ship:
        hung_m = [(at_m, ship.rail_m - DAVIT_DOWN_M) for at_m in ship.davits_m]
        hung_m += [(at_m, ship.rail_m) for at_m in ship.cowls_m]
        if ship.steps_m is not None:
            hung_m.append((ship.steps_m, BOOT_M))
        if ship.ports:
            aft_m, fore_m, count, up_m = ship.ports
            hung_m += [(aft_m, up_m), (fore_m, up_m)]
            reach_m = PORT_M[1] / 2 + FRAME_M
            low_m, high_m = BOOT_M + LINE_M, ship.rail_m - RAIL_M
            if count < 1 or not low_m <= up_m - reach_m < up_m + reach_m <= high_m:
                raise ValueError(f"ports open in the black paint, got {ship.ports}")
        for at_m, up_m in hung_m:
            aft_m, fore_m = ends_m(ship, up_m)
            if not aft_m < at_m < fore_m:
                raise ValueError(f"must stand on the hull, got {at_m}")
        return ship


class Crane(_Standing):
    """A crane on a quay, its front to the water."""

    kind: Literal["crane"]
    crane: CraneName


class StoneKeep(_Standing):
    """A medieval hall or tower grown from a few sizes, its front a long side."""

    kind: Literal["keep"]
    keep: Keep

    @field_validator("keep")
    @classmethod
    def _buildable(cls, keep: Keep) -> Keep:
        room_m = 2 * (keeps.WALL_M + keeps.BLOCK_M)
        if min(keep.long_m, keep.deep_m) <= room_m or keep.wall_m <= keeps.PARAPET_M:
            raise ValueError(f"walls must enclose a room, got {keep}")
        if keep.ridge_m <= keep.wall_m:
            raise ValueError(f"a roof must top its walls, got {keep}")
        walk_m = keep.wall_m - keeps.PARAPET_M
        ledge_m, _ = keeps.LEDGE_M
        if not all(0.0 < up_m < walk_m - ledge_m for up_m in keep.ledges_m):
            raise ValueError(f"a ledge must run round the walls, got {keep.ledges_m}")
        ups_m = sorted(keep.ledges_m)
        if any(high_m - low_m <= ledge_m for low_m, high_m in pairwise(ups_m)):
            raise ValueError(f"ledges must not touch, got {keep.ledges_m}")
        turret = keep.turret
        if turret and not (
            abs(turret.right_m) + turret.wide_m / 2 < keep.long_m / 2 - keeps.WALL_M
            and 0.0 < turret.wide_m < keep.deep_m - 2 * keeps.WALL_M
            and keep.wall_m < turret.wall_m < turret.tip_m
        ):
            raise ValueError(f"a turret must rise from the walk, got {turret}")
        return keep

    @field_validator("keep")
    @classmethod
    def _windows_fit(cls, keep: Keep) -> Keep:
        for row in keep.rows:
            top_m = row.sill_m + row.tall_m
            if min(row.wide_m, row.tall_m) <= 0.0 or row.sill_m < keeps.FRAME_M:
                raise ValueError(f"a window needs a size and a sill, got {row}")
            for count, long_m in ((row.front, keep.long_m), (row.side, keep.deep_m)):
                if count and long_m / count <= row.wide_m + 2 * keeps.FRAME_M:
                    raise ValueError(f"windows must fit side by side, got {row}")
            if row.tall_m < keeps.RISES[keep.stepped] * row.wide_m / 2:
                raise ValueError(f"a window must be taller than its arch, got {row}")
            under_m = keep.wall_m - keeps.PARAPET_M if row.front else math.inf
            if row.side:
                last_m = keep.deep_m * (0.5 - 0.5 / row.side)
                outer_m = last_m + row.wide_m / 2 + keeps.FRAME_M
                under_m = min(under_m, keeps.side_top_m(keep, outer_m))
            if top_m + keeps.FRAME_M > under_m:
                raise ValueError(f"windows must end under the wall's top, got {row}")
        return keep

    @field_validator("keep")
    @classmethod
    def _rows_apart(cls, keep: Keep) -> Keep:
        ledge_m, _ = keeps.LEDGE_M
        for row in keep.rows:
            low_m = row.sill_m - keeps.FRAME_M
            high_m = row.sill_m + row.tall_m + keeps.FRAME_M
            if any(low_m - ledge_m < up_m < high_m for up_m in keep.ledges_m):
                raise ValueError(f"a ledge must miss the windows, got {row}")
        for one, other in combinations(keep.rows, 2):
            low, high = sorted((one, other))
            shared = (low.front and high.front) or (low.side and high.side)
            if shared and low.sill_m + low.tall_m + 2 * keeps.FRAME_M > high.sill_m:
                raise ValueError(f"rows on a wall must not overlap, got {low, high}")
        return keep


class MooredBoat(_Standing):
    """A working boat at its berth, its front the bow."""

    kind: Literal["boat"]
    boat: BoatName


type Landmark = Annotated[
    Modelled | Lighthouse | MooredShip | StoneKeep | Crane | MooredBoat,
    Field(discriminator="kind"),
]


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


# Judgement: how house paint of that name looks, which CSS's own colours are not:
# https://wiki.openstreetmap.org/wiki/Key:building:colour.
PAINTS: dict[str, Rgb] = {
    "white": WHITE,
    "red": FALUN,
    "yellow": OCHRE,
    "orange": (0.4, 0.19, 0.1),
    "brown": (0.16, 0.09, 0.055),
    "beige": CREAM,
    "green": (0.16, 0.22, 0.15),
    "blue": (0.16, 0.24, 0.34),
    "lightgray": (0.5, 0.5, 0.49),
    "gray": GREY,
    "black": (0.05, 0.05, 0.055),
}
# Judgement: whitewash is no brighter.
BRIGHTEST = 0.7
MATERIALS: dict[str, Rgb] = {
    "brick": BRICK,
    "bricks": BRICK,
    "stone": STONE,
    "plaster": PLASTER,
    "slate": SLATE,
}
# https://wiki.openstreetmap.org/wiki/Key:roof:shape. The rest have no like here.
ROOFS: dict[str, Roof] = {
    "flat": "flat",
    "gabled": "gabled",
    "saltbox": "gabled",
    "hipped": "hipped",
    "half-hipped": "hipped",
    "pyramidal": "hipped",
    "mansard": "mansard",
    "gambrel": "mansard",
}


def paint(colour: str, material: str) -> Rgb | None:
    """What a wall or a roof tagged so looks like, None where the tags do not say: wood
    is painted, tiles are red to black, and copper goes from brown to green.
    """
    colour = colour.lower().replace("grey", "gray")
    if re.fullmatch("#[0-9a-f]{6}", colour):
        r, g, b = srgb_hex_decode(colour)
        by = BRIGHTEST / max(r, g, b, BRIGHTEST)
        return r * by, g * by, b * by
    return PAINTS.get(colour) or MATERIALS.get(material)


def _looks(drawn: dict[str, np.ndarray]) -> list[Look]:
    """Each structure's, of the map's tags."""
    tags = ("colour", "material", "roof_colour", "roof_material", "roof_shape")
    rows = zip(*(drawn[tag].tolist() for tag in tags), strict=True)
    return [
        Look(paint(colour, wall), paint(roof_colour, tile), ROOFS.get(shape))
        for colour, wall, roof_colour, tile, shape in rows
    ]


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
    # Four maps have no numbers: https://github.com/SEA-AI/seascape/issues/699.
    buildings = drawn.get("building", np.arange(len(outer)))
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
                Structure(
                    rings[ring],
                    kind,
                    height_m if height_m > 0.0 else None,
                    look=look,
                    building=building,
                )
                for ring, kind, height_m, look, building in zip(
                    outer,
                    drawn["kind"].tolist(),
                    drawn["height_m"].tolist(),
                    _looks(drawn),
                    buildings.tolist(),
                    strict=True,
                )
            ]
        ),
    )
