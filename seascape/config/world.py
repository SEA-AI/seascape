"""The sea, the sky and the land."""

import math
import warnings
from typing import Annotated, Any

import numpy as np
from pydantic import (
    Field,
    WithJsonSchema,
    field_validator,
    model_validator,
)

from seascape import angles
from seascape.assets import coasts, skies
from seascape.model import Model, ScenarioWarning
from seascape.physics import aerosol, lwir, skin, terrain, trees
from seascape.physics.atmosphere import ATMOSPHERE, SURFACE_AIR_K, T_SEA_K, Atmosphere


class Swell(Model):
    """Waves from a distant storm, whatever the local wind."""

    height_m: float = Field(gt=0.0, description="Significant wave height.")
    period_s: float = Field(gt=0.0, description="Seconds between crests.")
    from_deg: float = Field(
        default=0.0,
        description="Where it comes from, clockwise from world +Y: the ownship's bow "
        "at the start.",
    )


class WarmLayer(Model):
    """The sun's heat trapped near the surface on a calm day, Fairall et al.'s warm
    layer. Each value is a mean since it formed; unset, their clear COARE day's.
    """

    hours: float = Field(
        default=skin.CLEAR_DAY_HOURS,
        gt=0.0,
        le=24.0,
        description="How long the sun has heated it, from just after sunrise.",
    )
    solar_w_m2: float = Field(
        default=skin.CLEAR_DAY_SOLAR_W_M2,
        ge=0.0,
        description="Net solar at the surface.",
    )
    cooling_w_m2: float | None = Field(
        default=None,
        description="Net cooling at the surface, longwave, sensible and latent. Unset, "
        "a clear COARE day's at the sea's wind.",
    )

    def rise_k(self, wind_speed_mps: float, t_sea_k: float) -> float:
        """The warm layer's peak warming over the bulk."""
        cooling = self.cooling_w_m2
        if cooling is None:
            cooling = skin.clear_day_cooling_w_m2(wind_speed_mps)
        rise, _ = skin.warm_layer(
            self.solar_w_m2,
            cooling,
            skin.stress_m2_s2(wind_speed_mps, t_sea_k),
            self.hours,
            t_sea_k,
        )
        return rise


class Sea(Model):
    """The temperature bound is the span of the shipped optical-constant table. `lwir`
    clamps to it; here it is an error.
    """

    t_sea_k: float = Field(
        default=T_SEA_K,
        ge=271.0,
        le=311.0,
        description="Bulk sea temperature, under the skin the camera sees. IR only. "
        "Unset, the atmosphere's own.",
    )
    warm_layer: WarmLayer | None = Field(
        default=None,
        description="A day's sun trapped near the surface, warming the skin. IR only. "
        "Opt-in: the sun's elevation does not say how long it has shone.",
    )
    # Elfouhaily et al. 1997 fitted their spectrum up to 21 m/s.
    wind_speed_mps: float = Field(
        default=7.0,
        ge=0.0,
        le=21.0,
        description="Measured 10 m above the sea. Sets the wind sea.",
    )
    wind_from_deg: float = Field(
        default=0.0,
        description="Where the wind blows from, clockwise from world +Y: the "
        "ownship's bow at the start.",
    )
    fetch_km: float | None = Field(
        default=None,
        gt=0.0,
        description="How far the wind has blown over open water: the shorter, the "
        "smaller and shorter its waves. Unset, the open ocean, with no limit.",
    )
    swell: Swell | None = Field(default=None, description="On top of the wind's sea.")
    # Morel & Maritorena 2001: eq. 14 holds from 0.02 mg/m^3, their data reach 30.
    chlorophyll_mg_m3: float = Field(
        default=0.2,
        ge=0.02,
        le=30.0,
        description="Chlorophyll in the water. Sets its colour, from clear blue to a "
        "green bloom.",
    )
    # Wozniak et al. 2011, doi:10.5697/oc.53-3.691, table 1: the most suspended matter
    # in the samples the colour is measured on.
    sediment_g_m3: float = Field(
        default=0.0,
        ge=0.0,
        le=15.7,
        description="Silt and other matter adrift in the water, g/m^3 or mg/l. Turns "
        "it paler and grey-green, as in harbours and estuaries; 0 in the open sea.",
    )
    slick_cover: float = Field(
        default=0.0,
        ge=0.0,
        lt=1.0,
        description="Fraction of the sea under slicks, gathered in windrows. None in "
        "calm air, where slick and clean water are one.",
    )
    # Hirt et al. 2010, https://doi.org/10.1029/2010JD014067: Gauss's coefficient, the
    # standard in surveying. The sea curves at R / (1 - k).
    refraction_k: float = Field(
        default=0.13,
        ge=0.0,
        lt=1.0,
        description="Coefficient of terrestrial refraction; 0 is none.",
    )

    @property
    def fetch_m(self) -> float | None:
        """The fetch; None for the open ocean."""
        return None if self.fetch_km is None else self.fetch_km * 1e3

    def t_skin_k(self, sun_up: bool) -> float:
        """What the camera sees: the bulk under a cool skin, warmed by its warm layer
        if it has one.
        """
        warm = self.warm_layer
        rise = 0.0 if warm is None else warm.rise_k(self.wind_speed_mps, self.t_sea_k)
        return skin.skin_k(self.t_sea_k, rise, sun_up)


# Judgement: 32 km, inside the open ocean's measured spread. OPAC's
# maritime aerosols at 550 nm and 80% humidity (Hess, Koepke & Schult, BAMS 79(5) 831,
# 1998), plus sea-level Rayleigh's 0.012 km^-1 (the MODTRAN 2/3 report, eq. 26): clean,
# 0.090 km^-1, is 29 km; tropical, 0.043 km^-1, is 54 km.
VISIBILITY_KM = 32.0


class Sky(Model):
    """Blender's Sky Texture or a photographed sky in EO, and the downwelling radiance
    the sea reflects in IR.

    Haze is `visibility_km`, in the air between the camera and what it sees, in both
    bands, and overhead. In LWIR, `atmosphere` adds its water vapour, shapes the sky,
    and gives `t_air_k` unless it is set.
    """

    sun_elevation_deg: float | None = Field(
        default=30.0,
        ge=-90.0,
        le=90.0,
        description="Above the horizon; negative is below it. With `hdri`, set from "
        "the photo, and None where its sun shows no disc.",
    )
    sun_bearing_deg: float = Field(
        default=0.0,
        description="Clockwise from world +Y: the ownship's bow at the start.",
    )
    # By hand: dT = a E / (h + 4 eps sigma T^3) in steady state, with a = 0.30 for light
    # marine paint, E = 1000 W m^-2 for a clear sky, and h = 10.45 - v + 10 sqrt(v) = 30
    # W m^-2 K^-1 at 7 m/s. Weakly held: a dark hull absorbs three times what a light
    # one does.
    solar_gain_k: float = Field(
        default=8.5,
        ge=0.0,
        description="How much warmer a sunlit surface is than a shaded one, on a hull "
        "given one `t_k`. IR only.",
    )
    visibility_km: float | None = Field(
        default=VISIBILITY_KM,
        gt=0.0,
        description="Meteorological optical range at 550 nm; None is no aerosol. "
        f"Under {aerosol.FOG_KM:g} km it is fog, in both bands.",
    )
    haze_type: lwir.Haze = Field(
        default=lwir.HAZE,
        description="What the haze is made of: maritime, the open sea's salt droplets, "
        "or rural, air off the land's finer particles, which hide and glow less in "
        "LWIR at the same visibility. EO, and fog under "
        f"{aerosol.FOG_KM:g} km, ignore it.",
    )
    atmosphere: Atmosphere = Field(
        default=ATMOSPHERE,
        description="LOWTRAN 7's model atmosphere, or the North Sea's, for the LWIR "
        "sky and air. EO ignores it. subarctic_winter's horizon partly sees space, so "
        "its horizon sky reads warmer than LOWTRAN's.",
    )
    # Judgement: from an arctic night to a desert noon.
    t_air_k: float = Field(
        default=SURFACE_AIR_K[ATMOSPHERE],
        ge=250.0,
        le=320.0,
        description="Scales the IR sky. EO ignores it. Unset, the atmosphere's own.",
    )

    # Judgement: low cloud, whose base is below 2 km (WMO International Cloud Atlas).
    cloud_base_m: float = Field(
        default=1000.0,
        ge=0.0,
        le=3000.0,
        description="The photo's cloud base, which sets its clouds' temperature in IR "
        "and where their shadows fall in EO. Unset, its cloud genus's; cirrus ignores "
        "it.",
    )

    hdri: (
        Annotated[
            str, WithJsonSchema({"type": "string", "enum": sorted(skies.library())})
        ]
        | None
    ) = Field(
        default=None,
        description="A photographed sky from seascape/assets/skies.toml, in place of "
        "the Sky Texture, which sets `sun_elevation_deg`. LWIR keeps its own clear sky "
        "and takes the photo's sun and clouds, turned to `sun_bearing_deg`.",
    )
    sun_diffuse_fraction: float | None = Field(
        default=None,
        gt=0.0,
        lt=1.0,
        description="Only with an `hdri` whose sun shows no disc. It puts a sun "
        "behind the photo's cloud, at `sun_elevation_deg`. The value is the sky's "
        "share of the light a horizontal surface takes, and the sun's beam is the "
        "rest: about 0.17 clear, 0.7 under thin cloud and near 1 overcast (Erbs, "
        "Klein & Duffie, Solar Energy 28(4) 293, 1982). In LWIR the same beam warms a "
        "hull's zones. A hull given one `t_k` warms only by a `solar_gain_k` the "
        "scenario sets.",
    )

    @model_validator(mode="before")
    @classmethod
    def _sky_follows_the_photo(cls, data: Any) -> Any:
        if not isinstance(data, dict) or not isinstance(data.get("hdri"), str):
            return data
        photos = skies.library()
        if data["hdri"] not in photos:
            raise ValueError(f"no sky {data['hdri']!r} in {sorted(photos)}")
        photo = photos[data["hdri"]]
        elevation = photo.sun_elevation_deg
        if data.get("sun_diffuse_fraction") is None:
            if data.get("sun_elevation_deg", elevation) != elevation:
                warnings.warn(
                    "the hdri sets the sky; sun_elevation_deg is ignored",
                    ScenarioWarning,
                    stacklevel=2,
                )
            data = {**data, "sun_elevation_deg": elevation}
        elif elevation is not None:
            raise ValueError("sun_diffuse_fraction is for an hdri with no disc")
        elif "sun_elevation_deg" not in data:
            raise ValueError("sun_diffuse_fraction needs sun_elevation_deg")
        if (base := lwir.CLOUD_BASE_M.get(photo.cloud_genus)) is not None:
            data.setdefault("cloud_base_m", base)
        if elevation is None:
            data.setdefault("solar_gain_k", 0.0)
        return data

    @model_validator(mode="after")
    def _a_sky_texture_has_a_sun(self) -> "Sky":
        if self.hdri is None and self.sun_elevation_deg is None:
            raise ValueError(
                "sun_elevation_deg is None only for an hdri without a disc"
            )
        return self

    @model_validator(mode="after")
    def _a_hidden_sun_is_up(self) -> "Sky":
        if self.sun_diffuse_fraction is None:
            return self
        if self.hdri is None:
            raise ValueError("sun_diffuse_fraction needs an hdri")
        if self.sun_elevation_deg is None or self.sun_elevation_deg <= 0.0:
            raise ValueError("sun_diffuse_fraction needs a sun above the horizon")
        return self

    @model_validator(mode="before")
    @classmethod
    def _aerosol_density_is_gone(cls, data: Any) -> Any:
        if isinstance(data, dict) and "aerosol_density" in data:
            raise ValueError("aerosol_density is gone: visibility_km is the haze")
        return data

    @model_validator(mode="after")
    def _air_follows_the_atmosphere(self) -> "Sky":
        if "t_air_k" not in self.model_fields_set:
            self.t_air_k = SURFACE_AIR_K[self.atmosphere]
        return self

    @property
    def extinction_per_m(self) -> float:
        """The haze's extinction at the visibility."""
        return aerosol.extinction_per_m(self.visibility_km)

    @property
    def fog_weight(self) -> float:
        """`aerosol.fog_weight` at the visibility."""
        return aerosol.fog_weight(self.visibility_km)

    @property
    def sun_transmittance(self) -> float:
        """What fog leaves of the sun's direct beam; 1 with no sun."""
        if self.sun_elevation_deg is None:
            return 1.0
        return aerosol.sun_transmittance(
            math.radians(self.sun_elevation_deg), self.visibility_km
        )

    @property
    def photo(self) -> skies.Photo:
        """The library's entry for `hdri`."""
        if self.hdri is None:
            raise ValueError("a Sky Texture has no photo")
        return skies.library()[self.hdri]

    @property
    def casts_cloud_shadows(self) -> bool:
        """Whether the photo's clouds shade the scene from its sun: cirrus lets most of
        it through.
        """
        if self.hdri is None or self.photo.sun_elevation_deg is None:
            return False
        return self.photo.cloud_genus not in ("clear", "cirrus")

    @property
    def photo_turn_rad(self) -> float:
        """How far to turn the photo to put its sun at `sun_bearing_deg`. Turning a
        lookup by d carries the image's sun clockwise by d: no negation.
        """
        return math.radians(self.sun_bearing_deg - self.photo.sun_bearing_deg)

    @property
    def sun_up(self) -> bool:
        """A photo's sun with no disc is behind cloud, not set."""
        return self.sun_elevation_deg is None or self.sun_elevation_deg > 0.0

    @property
    def sun_vector(self) -> tuple[float, float, float]:
        """Unit (east, north, up) vector towards the sun."""
        if self.sun_elevation_deg is None:
            raise ValueError("a photographed sun without a disc has no direction")
        east, north, up = angles.direction(self.sun_bearing_deg, self.sun_elevation_deg)
        return float(east), float(north), float(up)


class Land(Model):
    """An island, or a coast when it is wider than the view.

    Its own frame, `land`: +X right and +Y ahead along `bearing_deg`, +Z up, about
    `centre_m` on the sea.
    """

    # Limitation: the wind, the waves and `previs` ignore it:
    # https://github.com/SEA-AI/seascape/issues/628.

    range_m: float = Field(
        gt=0.0,
        description="From the ownship at the start to the nearest its shore can be.",
    )
    bearing_deg: float = Field(
        description="Of its middle, clockwise from world +Y, the ownship's bow at the "
        "start."
    )
    width_m: float = Field(gt=0.0, le=20e3, description="Across the line of sight.")
    depth_m: float = Field(gt=0.0, le=5e3, description="Along the line of sight.")
    height_m: float = Field(
        gt=0.0, le=500.0, description="Of its summit over the sea, trees aside."
    )
    tree_height_m: float = Field(
        default=15.0,
        # FAO, Global Forest Resources Assessment 2020: a forest's trees pass 5 m.
        ge=5.0,
        le=60.0,
        description="Mean height of its trees.",
    )
    woods: trees.WoodsName = Field(
        default="nordic",
        description="Its trees: pine, spruce and birch, or oak, ash and hawthorn.",
    )
    tree_cover: float = Field(
        default=0.8,
        ge=0.0,
        le=1.0,
        description="Share under forest of its ground clear of the sea's spray, before "
        "its houses' clearings.",
    )
    houses: int = Field(
        default=0,
        ge=0,
        le=1000,
        description="How many stand on it, in villages by the shore; fewer where its "
        "dry, level ground runs out.",
    )

    @property
    def tree_places(self) -> float:
        """The places for trees in its forest, were none of it eroded."""
        return self.forest_m2 / (trees.SPACING * self.tree_height_m) ** 2

    @property
    def forest_m2(self) -> float:
        """The most its forest can cover, were none of it eroded."""
        return self.tree_cover * math.pi / 4 * self.width_m * self.depth_m

    @property
    def centre_m(self) -> tuple[float, float]:
        """World east and north."""
        away = self.range_m + self.depth_m / 2
        east, north, _ = away * angles.direction(self.bearing_deg, 0.0)
        return float(east), float(north)

    @property
    def R_world_land(self) -> np.ndarray:
        """(2, 2), in the horizontal plane."""
        return angles.turned(self.bearing_deg, 0.0)[:2, :2]

    def reaches(self, east_m: float, north_m: float, within_m: float) -> bool:
        """Whether its shore can come `within_m` of a point in world; errs to yes."""
        p_land = np.subtract((east_m, north_m), self.centre_m) @ self.R_world_land
        return terrain.offshore_m(p_land, self.width_m, self.depth_m) < within_m


class Coast(Model):
    """A real coast around the ownship. The seed picks which of its shores the ownship
    faces, across open water and clear of every hull.
    """

    chart: Annotated[
        str, WithJsonSchema({"type": "string", "enum": sorted(coasts.library())})
    ] = Field(description="Its map, from seascape/assets/coasts.toml.")
    range_m: float = Field(
        ge=100.0,
        le=3000.0,
        description="From the ownship at the start to the shore it faces.",
    )
    bearing_deg: float = Field(
        default=0.0,
        description="Of that shore, clockwise from world +Y, the ownship's bow at the "
        "start.",
    )
    tree_height_m: float = Field(
        default=15.0,
        # Judgement: lower trees fill a wooded chart with more than memory holds.
        ge=10.0,
        le=60.0,
        description="Mean height of its trees.",
    )
    boulders: float = Field(
        default=0.1,
        ge=0.0,
        le=1.0,
        description="Share of the places for a boulder on its open ground, clear of "
        "any beach, that hold one: none in a harbour to a skerry's many.",
    )

    @field_validator("chart")
    @classmethod
    def _charted(cls, chart: str) -> str:
        if chart not in coasts.library():
            raise ValueError(f"no coast {chart!r}: {sorted(coasts.library())}")
        return chart


class Place(Model):
    """Where the scene is. Its preset also holds the sky, sea and objects typical there,
    for the scenario to leave out or change.
    """

    name: str = Field(min_length=1, description="What the place is called.")
    coast: Coast | None = Field(
        default=None, description="The real land around it; open sea without."
    )
