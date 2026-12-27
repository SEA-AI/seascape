"""Surface temperature of a vessel's thermal zones and of land, from a heat balance.

Each zone is a material with its own LWIR emissivity, solar absorptance and coupling to
the space behind it. A facet of a zone settles where what it absorbs, sun and sky and
sea, leaves as its own emission, as convection to the air and as conduction to the
interior.

The scenario has no history, only the sun where it stands, so the balance is steady.
Limitation: no thermal lag; a hull keeps the morning's cold past sunrise and the
afternoon's heat past sunset, which a transient balance over the day would carry.

Broadband throughout: the balance is energy, so the sky enters as its total longwave
flux, never the 8-14 um band radiance `lwir` gives the sensor.

Sources
-------
Ship zones and their temperatures: Thompson, Vaitekunas & Birk, "IR Signature
Suppression of Modern Naval Ships", ASNE 21st Century Combatant Technology Symposium,
1998 (davis-eng.com/docs/papers/irss_paper.pdf).

Emissivities and solar absorptances, where not cited otherwise: the compilation of total
normal emissivities in Neutrium, "Total Normal Emissivities of Selected Materials"
(https://neutrium.net/articles/heat-transfer/total-normal-emissivities-of-selected-materials/),
after Hottel's tables as carried by the heat-transfer handbooks it lists. A row's name
is given beside each number taken from it.

Direct beam: Meinel & Meinel, Applied Solar Energy, Addison-Wesley, 1976, through air
mass after Kasten & Young, "Revised optical air mass tables and approximation formula",
Applied Optics 28(22) 4735, 1989 (doi:10.1364/AO.28.004735).

Clear-sky longwave: Swinbank, "Long-wave radiation from clear skies", Q. J. R.
Meteorol. Soc. 89(381) 339, 1963 (doi:10.1002/qj.49708938105).

Wind convection: McAdams, Heat Transmission, 3rd ed., McGraw-Hill, 1954, as Duffie &
Beckman, Solar Engineering of Thermal Processes, carry it.

Surface resistances: ISO 6946, Building components and building elements, thermal
resistance and thermal transmittance, Annex A.
"""

import math
from dataclasses import dataclass, replace
from typing import Literal, assert_never, get_args

import numpy as np
import numpy.typing as npt

from seascape.physics import solar
from seascape.physics.atmosphere import ATMOSPHERE, Atmosphere
from seascape.physics.lwir import cloud_window_deficit_w_m2
from seascape.physics.waves.spectrum import VON_KARMAN, wind_at_m

type FloatArray = npt.NDArray[np.float64]

type ZoneName = Literal[
    "paint_hull",
    "paint_superstructure",
    "deck",
    "glass",
    "bare_metal",
    "rubber",
    "fabric",
    "funnel",
    "exhaust",
    "engine_cowl",
    "wood_composite",
]
"""What each zone covers; its numbers are in `ZONES`.

- paint_hull: a painted ship's shell plating, topsides and bottom
- paint_superstructure: painted house, bridge, masts, cranes, buoy bodies
- deck: walking surfaces: steel deck, teak, non-slip
- glass: windows, portholes, windscreens, lamp lenses
- bare_metal: unpainted steel, stainless, aluminium, chrome
- rubber: inflatable tubes, fenders, tyres, hoses
- fabric: canvas, biminis, cushions, sails, rope
- funnel: a ship's stack casing
- exhaust: the hot outlet in or atop a funnel, an exhaust pipe
- engine_cowl: an outboard engine's cover
- wood_composite: timber, and a small craft's moulded GRP or carbon hull
"""
ZONE_NAMES: tuple[ZoneName, ...] = get_args(ZoneName.__value__)
type Interior = Literal["none", "cabin", "engine_room", "exhaust", "ground"]

# CODATA 2018, exact from the defining constants.
STEFAN_BOLTZMANN_W_M2K4 = 5.670374419e-8

# Meinel & Meinel 1976: I = 1.353 kW m^-2 * 0.7 ** (AM ** 0.678), on a plane facing the
# sun. 1.353 is their solar constant, kept with the fit it belongs to.
_MEINEL_SOLAR_CONSTANT_W_M2 = 1353.0
# Clear-sky diffuse is about a tenth of the direct beam (PVEducation, "Air Mass",
# after Meinel & Meinel), spread over the sky as Liu & Jordan's isotropic sky.
_DIFFUSE_FRACTION = 0.1

# Swinbank 1963: R = 5.31e-14 T^6 mW cm^-2, so 5.31e-13 W m^-2 K^-6, clear sky.
_SWINBANK_W_M2K6 = 5.31e-13

# Water, typical, 0-100 C: 0.95-0.963. The sea seen below a facet's horizon.
# https://neutrium.net/articles/heat-transfer/total-normal-emissivities-of-selected-materials/
SEA_EMISSIVITY = 0.96

# ISO 6946 Annex A: interior surface resistance for horizontal heat flow, within 30
# degrees of it. A wall's inner film; its outer one is this module's convection and
# radiation.
_R_SI_M2K_W = 0.13
# Judgement: a glass fibre blanket, 0.04 W m^-1 K^-1, inside the 0.034-0.046 of pink
# fibreglass batts (Owens Corning data, tabulated in Wikipedia's List of thermal
# conductivities).
_GLASS_WOOL_W_MK = 0.04
# Thompson et al. 1998: 25 mm (1") of glass wool on a heated compartment's bulkheads.
_INSULATION_M = 0.025
# Soda-lime float glass: 1.0-1.1 W m^-1 K^-1
# (https://www.makeitfrom.com/material-properties/Soda-Lime-Float-Glass).
_GLASS_W_MK = 1.0
# Judgement: a 6 mm float pane, a common wheelhouse thickness.
_PANE_M = 0.006

# By hand: 6 mm of steel resists 1e-4 m^2 K W^-1 (0.006 / 60.5), lost beside the inner
# film.
_U_BARE_PLATE_W_M2K = 1.0 / _R_SI_M2K_W
_U_INSULATED_W_M2K = 1.0 / (_R_SI_M2K_W + _INSULATION_M / _GLASS_WOOL_W_MK)
_U_PANE_W_M2K = 1.0 / (_R_SI_M2K_W + _PANE_M / _GLASS_W_MK)

# Incropera & DeWitt Table A.1, plain carbon steel at 300 K: rho 7854 kg m^-3, c_p 434
# J kg^-1 K^-1.
_STEEL_HEAT_CAPACITY_J_M3K = 7854.0 * 434.0
# Judgement: an uptake's or a funnel's wall. Biot h d / k stays below 0.01 for steel,
# so the wall cools as one temperature.
_MACHINERY_WALL_M = 0.01

# Paint over steel. Oil paints, 100 C: 0.92-0.96; black paint 0.97, white paint 0.93
# (Neutrium compilation). Colour hardly moves it: what absorbs the sun is pigment, what
# emits at 10 um is the binder. Judgement: 0.94, mid-range of the oil paints. Navy
# grey's own figure is unsourced: Vaitekunas (SPIE 7662, 2010, doi:10.1117/12.852131)
# gives none in its abstract.
_PAINT_EMISSIVITY = 0.94
# White paint, 20 C: alpha 0.14; black paint 0.97.
# https://neutrium.net/articles/heat-transfer/total-normal-emissivities-of-selected-materials/
PAINT_ABSORPTANCE = (0.14, 0.97)
# Judgement: no measured navy grey absorptance is sourced. Between the
# compilation's white and black, so the default stays within what is verified.
GREY_PAINT_ABSORPTANCE = 0.65


# McAdams 1954: h = 5.7 + 3.8 V, V in m/s, a flat plate in wind.
_STILL_AIR_W_M2K = 5.7
_PLATE_GAIN_J_M3K = 3.8


def wind_convection_w_m2k(
    wind_m_s: npt.ArrayLike, gain_j_m3k: float = _PLATE_GAIN_J_M3K
) -> FloatArray:
    """McAdams' still-air term, and `gain_j_m3k` for each m/s of wind: his for a flat
    plate, or `canopy_gain_j_m3k`.

    Limitation: the fit was to plates whose loss included some radiation and free
    convection, which the balance also counts, so it runs high and sunlit facets a
    little cool.
    """
    return _STILL_AIR_W_M2K + gain_j_m3k * np.asarray(wind_m_s, dtype=np.float64)


# Air at 288 K and 1 atm: 1.225 kg m^-3 (ISO 2533) by 1005 J kg^-1 K^-1.
_AIR_HEAT_CAPACITY_J_M3K = 1.225 * 1005.0


def canopy_gain_j_m3k(tree_height_m: float) -> float:
    """The log law's conductance between a forest and the air for each m/s of wind,
    rho c_p k^2 / ln^2(z / z_0). Monteith & Unsworth, Principles of Environmental
    Physics: a canopy h tall exchanges momentum about 0.67 h up, over a roughness length
    of about 0.1 h. Judgement: the scenario's wind blows 10 m over the treetops.
    """
    z_m, roughness_m = 10.0 + 0.33 * tree_height_m, 0.1 * tree_height_m
    return _AIR_HEAT_CAPACITY_J_M3K * (VON_KARMAN / math.log(z_m / roughness_m)) ** 2


def _daily_u_w_m2k(k_w_mk: float, rho_kg_m3: float, c_p_j_kgk: float) -> float:
    """What a deep solid draws of a daily cycle, per kelvin its surface swings:
    sqrt(omega k rho c_p) (Carslaw & Jaeger, Conduction of Heat in Solids, section 2.6).

    Limitation: in step with the surface, where the real flux leads it by 3 h.
    """
    return math.sqrt(2.0 * math.pi / 86400.0 * k_w_mk * rho_kg_m3 * c_p_j_kgk)


# Granite at 300 K, and soil (Incropera & DeWitt, Table A.3).
_U_ROCK_W_M2K = _daily_u_w_m2k(2.79, 2630.0, 775.0)
_U_SOIL_W_M2K = _daily_u_w_m2k(0.52, 2050.0, 1840.0)
# Conductivity: https://www.engineeringtoolbox.com/thermal-conductivity-d_429.html.
# Density, dry gravel:
# https://www.engineeringtoolbox.com/dirt-mud-densities-d_1727.html.
# Heat capacity: https://www.engineeringtoolbox.com/specific-heat-capacity-d_391.html,
# quartz sand.
_U_SHINGLE_W_M2K = _daily_u_w_m2k(0.7, 1680.0, 830.0)
# Dense concrete, from the same tables; density, 140 to 150 lb/ft3:
# https://www.engineeringtoolbox.com/density-materials-d_1652.html.
_U_PAVING_W_M2K = _daily_u_w_m2k(1.4, 2320.0, 880.0)


def sheltered_wind_m_s(wind_m_s: float) -> float:
    """What the open sea's wind, 10 m up, is among houses or trees, 4 m up.

    The wind about 60 m up is the same over both, and falls from there by each surface's
    log law (Stepek & Wijnant, KNMI, 2011, after Wieringa). A suburb's or a wood's
    roughness length is 1 m, by Davenport's classes in the WMO's Guide to Instruments,
    WMO-No. 8. Judgement: 4 m, about a house's ridge, for all that stands there.
    """
    return wind_at_m(wind_m_s, 60.0) * math.log(4.0 / 1.0) / math.log(60.0 / 1.0)


# How far the air swings from a day's coldest to its warmest on a Baltic shore:
# Stockholm, WMO 02485, means over 1991-2020 of the daily maximum, 11.3 C, and minimum,
# 5.0 C. The sun's noon height there averages the equinox's, 90 deg less the latitude.
_AIR_RANGE_K = 11.3 - 5.0
_AIR_RANGE_SUN_SIN = math.cos(math.radians(59.3))


@dataclass(frozen=True)
class Zone:
    """A material on a vessel or on land, and what lies behind it.

    `emissivity` is broadband LWIR. `absorptance` is the solar one the balance uses;
    `absorptance_range` is what the material spans, white to dark where colour matters.
    `replace` it to paint a hull; land runs over the whole range, by tree or by patch.
    `u_w_m2k` runs from the interior to the outer skin; inf pins the skin to the
    interior, as exhaust metal's. `wind_gain_j_m3k` is what each m/s of wind adds to its
    W m^-2 K^-1 to the air.
    """

    emissivity: float
    absorptance_range: tuple[float, float]
    absorptance: float
    interior: Interior
    u_w_m2k: float
    wind_gain_j_m3k: float = _PLATE_GAIN_J_M3K

    def __post_init__(self) -> None:
        low, high = self.absorptance_range
        if not 0.0 <= low <= self.absorptance <= high <= 1.0:
            raise ValueError(
                f"absorptance {self.absorptance} outside {self.absorptance_range}"
            )
        if not 0.0 <= self.emissivity <= 1.0:
            raise ValueError(f"emissivity {self.emissivity} outside [0, 1]")
        if self.interior == "none" and self.u_w_m2k != 0.0:
            raise ValueError("a zone with no interior conducts to nothing")


ZONES: dict[ZoneName, Zone] = {
    # Judgement: a hull side over tanks, holds and voids. Hull over a machinery space is
    # Thompson et al.'s warm band; give it the engine room.
    "paint_hull": Zone(
        _PAINT_EMISSIVITY, PAINT_ABSORPTANCE, GREY_PAINT_ABSORPTANCE, "none", 0.0
    ),
    "paint_superstructure": Zone(
        _PAINT_EMISSIVITY,
        PAINT_ABSORPTANCE,
        GREY_PAINT_ABSORPTANCE,
        "cabin",
        _U_INSULATED_W_M2K,
    ),
    # Deck paint runs dark: grey to black. Judgement: a weather deck over voids, as the
    # hull; a deck over a cabin is the superstructure's case.
    "deck": Zone(_PAINT_EMISSIVITY, (GREY_PAINT_ABSORPTANCE, 0.97), 0.8, "none", 0.0),
    # Rubin, "Optical constants and bulk optical properties of soda lime silica glasses
    # for windows", Sol. Energy Mater. 12(4) 275, 1985: hemispherical total 0.837 at
    # 20 C. Judgement: absorptance, clear float to tinted; no source.
    "glass": Zone(0.837, (0.1, 0.5), 0.15, "cabin", _U_PANE_W_M2K),
    # Stainless steel, typical dull, 20 C: eps 0.21, alpha 0.50; polished alpha 0.37.
    # Rails, stanchions, fittings.
    # https://neutrium.net/articles/heat-transfer/total-normal-emissivities-of-selected-materials/
    "bare_metal": Zone(0.21, (0.37, 0.50), 0.50, "none", 0.0),
    # Rubber, soft, grey, rough, 25 C: 0.859; hard glossy 0.945 (Neutrium
    # compilation). Fenders and inflatable tubes. Judgement: absorptance grey to black,
    # taken as paint's; no source.
    "rubber": Zone(0.859, (GREY_PAINT_ABSORPTANCE, 0.97), 0.9, "none", 0.0),
    # Judgement: cloth emissivity 0.85 at 300 K, mid-range for woven fabric; no source.
    # Absorptance by colour, taken as paint's. Limitation: a canopy has air on both
    # sides and convects from each; the balance gives it one.
    "fabric": Zone(0.85, PAINT_ABSORPTANCE, GREY_PAINT_ABSORPTANCE, "none", 0.0),
    # Thompson et al. 1998: funnel walls without insulation, heated by the engine
    # room's ventilation and the uptakes inside.
    "funnel": Zone(
        _PAINT_EMISSIVITY,
        PAINT_ABSORPTANCE,
        GREY_PAINT_ABSORPTANCE,
        "engine_room",
        _U_BARE_PLATE_W_M2K,
    ),
    # Iron, steel oxidised at 872 K, 199-599 C: 0.79 (Neutrium compilation), the range
    # uptake metal runs at. Judgement: absorptance, dark oxide, no source; at
    # uptake temperature the sun is lost in it.
    "exhaust": Zone(0.79, (0.8, 0.95), 0.9, "exhaust", math.inf),
    # Judgement: gelcoat or painted composite emits as paint. Limitation: the inner
    # film alone; a 5 mm laminate adds a few percent to its resistance.
    "engine_cowl": Zone(
        _PAINT_EMISSIVITY,
        PAINT_ABSORPTANCE,
        GREY_PAINT_ABSORPTANCE,
        "engine_room",
        _U_BARE_PLATE_W_M2K,
    ),
    # Wood, oak, planed, 21 C: 0.895 (Neutrium compilation). Judgement: absorptance,
    # teak and varnish, light to dark; no source.
    "wood_composite": Zone(0.895, (0.4, 0.8), 0.6, "none", 0.0),
}

# Bare shore. Gravel: 0.95 at 8-14 um (Raytek, emissivity table for non-metals).
# Judgement: absorptance, grey rock.
ROCK = Zone(0.95, (0.5, 0.9), 0.7, "ground", _U_ROCK_W_M2K)

# A beach of flint pebbles. Judgement: absorptance 0.6, less than granite under lichen.
SHINGLE = Zone(ROCK.emissivity, (0.45, 0.8), 0.6, "ground", _U_SHINGLE_W_M2K)
# Streets and quays. Emissivity, rough concrete, and asphalt within 0.01 of it:
# https://www.engineeringtoolbox.com/emissivity-coefficients-d_447.html. Judgement:
# absorptance 0.75, worn grey concrete to asphalt.
PAVING = Zone(0.94, (0.55, 0.9), 0.75, "ground", _U_PAVING_W_M2K)

# Walls. Conductivity, density and heat capacity: brick, and pine
# (https://www.electronics-cooling.com/2008/02/thermal-properties-of-building-materials/).
# Emissivity: rough red brick 0.93
# (https://www.engineeringtoolbox.com/emissivity-coefficients-d_447.html), and paint's.
# Judgement: a wall is deep, so a day's heat doesn't reach the rooms.
BRICK = Zone(
    0.93,
    PAINT_ABSORPTANCE,
    GREY_PAINT_ABSORPTANCE,
    "ground",
    _daily_u_w_m2k(0.7, 1600.0, 840.0),
)
TIMBER = Zone(
    _PAINT_EMISSIVITY,
    PAINT_ABSORPTANCE,
    GREY_PAINT_ABSORPTANCE,
    "ground",
    _daily_u_w_m2k(0.12, 510.0, 1350.0),
)
# Roof tiles, clay or slate. Emissivity: a new red clay tile's, 0.88, which years
# outdoors leave as it was (Paolini et al., Sol. Energy Mater. Sol. Cells 205 110264,
# 2020, table 1). Judgement: thin, and open to the loft's air, so it stores nothing.
TILE = Zone(0.88, PAINT_ABSORPTANCE, 0.75, "none", 0.0)
# How much more of the sun than of its light a red surface reflects, for each step its
# red lies over its green: iron oxides are bright in the near infrared. The same new
# tile reflects 0.47 of the sun; Judgement: it is painted (0.34, 0.16, 0.1) here, 0.19
# of the light. The brick of British walls, (0.23, 0.095, 0.065), then absorbs 0.67;
# common red brick is tabulated at 0.68
# (https://www.engineeringtoolbox.com/solar-radiation-absorbed-materials-d_1568.html).
RED_GAIN = (0.47 - 0.19) / (0.34 - 0.16)
# Judgement: the share of the sun it absorbs that leaves moss as vapour, `SOIL`'s mean
# of dry and wet. Watered moss on a roof in Seoul ran 6 to 7 K under the bare roof over
# summer days, 20 K at most (Kim et al., Atmosphere 16(11) 1277, 2025,
# doi:10.3390/atmos16111277).
MOSS_VAPOUR = 13.0 / 30.0
# Double glazing, 2.8 W m^-2 K^-1 (https://www.designingbuildings.co.uk/wiki/U-values),
# without the 0.04 m^2 K W^-1 of outer film that ISO 6946 counts in it and the balance
# adds itself.
DOUBLE_GLAZING = replace(ZONES["glass"], u_w_m2k=1.0 / (1.0 / 2.8 - 0.04))


def canopy(tree_height_m: float) -> Zone:
    """Trees of that mean height.

    Judgement: emissivity 0.98; a leaf's few percent of reflectance is mostly caught by
    the next (Salisbury & Milton, "Thermal infrared (2.5- to 13.5-um) directional
    hemispherical reflectance of leaves", PE&RS 54, 1988). Absorptance is net of vapour:
    about 0.9 of the sun, less the 0.38 to 0.48 of it that evaporates water, from
    Baldocchi et al., Global Change Biology 6 (suppl. 1) 69, 2000, table 4, sensible
    over latent heat of 1.1-1.6 in boreal conifers. That is a stand's mean, 0.5.
    Judgement: one tree keeps 0.6 to 1.4 times as much. Leuzinger & Koerner, Agric. For.
    Meteorol. 146 29, 2007, give conifers' and open broadleaves' crowns 0.3 to 2.7 K
    over the air, and dense broadleaves' 4.5 to 5 K.
    """
    gain = canopy_gain_j_m3k(tree_height_m)
    return Zone(0.98, (0.3, 0.7), 0.5, "none", 0.0, gain)


# Iron and steel, rusted red, sheet, 22 C: 0.69; carbon, candle soot, 20 C: 0.95; soil,
# dry, 20 C: 0.92 (Optris, emissivity table for long-wave thermal cameras, after
# Wolfe, Handbook of Military Infrared Technology, and Wolfe & Zissis, The Infrared
# Handbook); Judgement: grime as dry soil.
RUST_EMISSIVITY = 0.69
SOOT_EMISSIVITY = 0.95
GRIME_EMISSIVITY = 0.92
# Judgement: rust absorbs as red-brown oxide, grime as grey-to-black paint, soot as
# black paint; no measured solar absorptance of any was found.
RUST_ABSORPTANCE = 0.75
GRIME_ABSORPTANCE = 0.8
SOOT_ABSORPTANCE = PAINT_ABSORPTANCE[1]

# A forest's floor, soil as grime is. Judgement: a fifth of the sun it absorbs leaves as
# vapour from dry litter, two thirds from wet moss, and the mean of both.
SOIL = Zone(
    GRIME_EMISSIVITY,
    (GRIME_ABSORPTANCE / 3.0, GRIME_ABSORPTANCE * 0.8),
    GRIME_ABSORPTANCE * 17.0 / 30.0,
    "ground",
    _U_SOIL_W_M2K,
)

type WearLayer = Literal["grime", "rust", "soot"]
WEAR_LAYERS: tuple[WearLayer, ...] = get_args(WearLayer.__value__)


def under(zone: Zone, layer: WearLayer) -> Zone:
    """A zone under a wear layer; the interior stays.

    Args:
        zone: The emissivity and solar absorptance the layer changes.
        layer: Grime raises absorptance and a bare metal's emissivity; rust and soot
            replace the surface.
    """
    match layer:
        case "grime":
            emissivity = max(zone.emissivity, GRIME_EMISSIVITY)
            absorptance = max(zone.absorptance, GRIME_ABSORPTANCE)
        case "rust":
            emissivity, absorptance = RUST_EMISSIVITY, RUST_ABSORPTANCE
        case "soot":
            emissivity, absorptance = SOOT_EMISSIVITY, SOOT_ABSORPTANCE
        case _:
            assert_never(layer)
    return replace(
        zone,
        emissivity=emissivity,
        absorptance=absorptance,
        absorptance_range=(absorptance, absorptance),
    )


PAINTED: frozenset[ZoneName] = frozenset(
    {"paint_hull", "paint_superstructure", "funnel"}
)


@dataclass(frozen=True)
class Environment:
    """The air, sea and sun a facet balances against. Wind is the air's speed past
    the facet. `sun_elevation_rad` is None, or 0 or less, with no sun. `fog_cover` is
    the emissivity overhead of fog under the clouds, `beam_transmittance` what it leaves
    of the beam.
    """

    t_air_k: float
    t_sea_k: float
    wind_m_s: float
    sun_elevation_rad: float | None
    cloud_fraction: float = 0.0
    # Erbs, Klein & Duffie's, for a sun behind the cloud; None leaves the beam to
    # `cloud_fraction`.
    sun_diffuse_fraction: float | None = None
    cloud_base_m: float = 0.0
    atmosphere: Atmosphere = ATMOSPHERE
    fog_cover: float = 0.0
    beam_transmittance: float = 1.0
    fog_sunlight_transmittance: float = 1.0
    # ISO 7547:2002 clause 4.3: winter indoor air, +22 C, in accommodation spaces.
    t_cabin_k: float = 295.15
    # Thompson et al. 1998: ventilation should hold compartments below 50 C; the
    # ceiling, so a hard-run engine room.
    t_engine_room_k: float = 323.15
    # A four-stroke diesel's gas behind the turbocharger, ~230 C from half to full
    # load (CIMAC Congress 2012, paper 7-1-016). Uptake metal, uninsulated, sits near
    # its gas. Limitation: a wet exhaust, as on most small craft, runs near the sea.
    t_exhaust_k: float = 503.15

    def __post_init__(self) -> None:
        for name in (
            "cloud_fraction",
            "fog_cover",
            "beam_transmittance",
            "fog_sunlight_transmittance",
        ):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} {getattr(self, name)} outside [0, 1]")

    def interior_k(self, interior: Interior) -> float:
        """The temperature behind a face backed by `interior`; the ground's is
        `_ground_k`'s.
        """
        return {
            "none": self.t_air_k,
            "cabin": self.t_cabin_k,
            "engine_room": self.t_engine_room_k,
            "exhaust": self.t_exhaust_k,
        }[interior]

    def stopped(self, off_s: float) -> "Environment":
        """The engine room and exhaust after the engines stop, each cooling toward the
        air as a steel wall: lumped capacitance (Incropera & DeWitt 5.2),
        tau = rho c_p d / h, h the wind's convection and the wall's radiation.

        Limitation: radiation linearised at the air, so a hot uptake's first minutes
        cool a little slowly; and the engine's own mass keeps a closed engine room warm
        longer than its walls.

        Args:
            off_s: Time since the engines stopped, at least 0.
        """
        if off_s < 0.0:
            raise ValueError(f"off_s {off_s} is before the engines stopped")
        eps = ZONES["exhaust"].emissivity
        radiation = 4.0 * eps * STEFAN_BOLTZMANN_W_M2K4 * self.t_air_k**3
        h = float(wind_convection_w_m2k(self.wind_m_s)) + radiation
        tau_s = _STEEL_HEAT_CAPACITY_J_M3K * _MACHINERY_WALL_M / h
        left = math.exp(-off_s / tau_s)

        def cooled(running_k: float) -> float:
            return self.t_air_k + (running_k - self.t_air_k) * left

        return replace(
            self,
            t_engine_room_k=cooled(self.t_engine_room_k),
            t_exhaust_k=cooled(self.t_exhaust_k),
        )


def air_mass(elevation_rad: npt.ArrayLike) -> FloatArray:
    """Kasten & Young 1989: relative optical air mass at a sun elevation, finite at the
    horizon where 1 / sin is not.
    """
    elevation = np.asarray(elevation_rad, dtype=np.float64)
    elevation_deg = np.degrees(elevation)
    return 1.0 / (np.sin(elevation) + 0.50572 * (elevation_deg + 6.07995) ** -1.6364)


def direct_beam_w_m2(elevation_rad: float | None) -> float:
    """Meinel & Meinel 1976: clear-sky direct irradiance on a plane facing the sun."""
    if elevation_rad is None or elevation_rad <= 0.0:
        return 0.0
    am = float(air_mass(elevation_rad))
    return _MEINEL_SOLAR_CONSTANT_W_M2 * 0.7 ** (am**0.678)


def sky_longwave_w_m2(
    t_air_k: float,
    cloud_fraction: float = 0.0,
    cloud_base_m: float = 0.0,
    fog_cover: float = 0.0,
    atmosphere: Atmosphere = ATMOSPHERE,
) -> float:
    """Downwelling broadband longwave on a horizontal surface.

    Clear sky by Swinbank 1963. Cloud covers its fraction as a blackbody at the air,
    less what the 8-14 um window loses to a colder base: only the window sees past the
    lowest air (Kimball, Idso & Aase, Water Resour. Res. 18(4) 931, 1982). Judgement:
    mixed linearly with the clear sky; Crawford & Duchon, J. Appl. Meteor. 38(4) 474,
    1999, likewise modify clear-sky emissivity by cloudiness. Past about 312 K,
    extrapolated, Swinbank's clear sky outshines an overcast at 2400 m.

    Args:
        t_air_k: Surface air temperature.
        cloud_fraction: The sky's share under cloud, 0 to 1.
        cloud_base_m: Height of the cloud's base; a higher base is colder, so the
            8-14 um window loses more.
        fog_cover: The sky's share under fog, a blackbody at the air hiding the
            cloud.
        atmosphere: The LOWTRAN profile whose sky this is.
    """
    air = STEFAN_BOLTZMANN_W_M2K4 * t_air_k**4
    clear = _SWINBANK_W_M2K6 * t_air_k**6
    cloud = air - cloud_window_deficit_w_m2(cloud_base_m, t_air_k, atmosphere)
    sky = (1.0 - cloud_fraction) * clear + cloud_fraction * cloud
    return (1.0 - fog_cover) * sky + fog_cover * air


def balance_temperature_k(
    absorbed_w_m2: npt.ArrayLike,
    emissivity: npt.ArrayLike,
    conductance_w_m2k: npt.ArrayLike,
    t_ref_k: npt.ArrayLike,
) -> FloatArray:
    """Solve eps sigma T^4 + g (T - T_ref) = Q for T, elementwise.

    g lumps convection and conduction, and T_ref is their weighted temperature. The
    left side rises monotonically from -g T_ref at T = 0, so bisection between 0 and
    a bound where it exceeds Q always closes.
    """
    q, eps, g, t_ref = np.broadcast_arrays(
        *(
            np.asarray(a, dtype=np.float64)
            for a in (absorbed_w_m2, emissivity, conductance_w_m2k, t_ref_k)
        )
    )
    if np.any((eps <= 0.0) & (g <= 0.0)):
        raise ValueError("a facet that neither radiates nor conducts has no balance")
    with np.errstate(divide="ignore", invalid="ignore"):
        radiative = np.where(
            eps > 0.0, (q / (eps * STEFAN_BOLTZMANN_W_M2K4)) ** 0.25, np.inf
        )
        linear = np.where(g > 0.0, t_ref + q / g, np.inf)
    high = np.minimum(np.maximum(radiative, t_ref), linear)
    low = np.zeros_like(high)
    # By hand: halving from under 2000 K, 64 steps leave less than 1e-15 K.
    for _ in range(64):
        mid = 0.5 * (low + high)
        excess = eps * STEFAN_BOLTZMANN_W_M2K4 * mid**4 + g * (mid - t_ref) - q
        low = np.where(excess < 0.0, mid, low)
        high = np.where(excess < 0.0, high, mid)
    return 0.5 * (low + high)


def lit_temperature_k(
    zone: Zone, env: Environment, sun_cos: npt.ArrayLike, normal_up: npt.ArrayLike
) -> FloatArray:
    """Temperature of a zone's facets, sunlit or shaded.

    Absorbed: alpha times the direct beam by sun_cos, and the isotropic diffuse share
    over the sky the facet sees; eps times the longwave from sky and sea, split by view
    factors (1 +- normal_up) / 2. Lost: eps sigma T^4, convection to the air and
    conduction to the interior.

    Cloud takes the beam a `cloud_fraction` share of the time, so the beam is that
    much weaker on average. With `sun_diffuse_fraction`, the beam is instead what that
    fraction leaves beside the clear sky's diffuse light. Fog passes
    `fog_sunlight_transmittance` of the sunlight, `beam_transmittance` of the beam and
    the rest as diffuse light.

    Limitation: no sun off the sea, no light from the vessel's own structure, and the
    diffuse share stays clear-sky's under cloud, where it rises.

    Args:
        zone: The facets' absorptance, emissivity, conductance and interior.
        env: The air, sea and sun they balance against.
        sun_cos: max(0, n . s) where sunlit, 0 in shadow; past 1 for a leaf that gets
            more sun than its stand's mean.
        normal_up: The normal's vertical component: 1 sees only sky, -1 only sea.
    """
    sun_cos = np.asarray(sun_cos, dtype=np.float64)
    up = np.asarray(normal_up, dtype=np.float64)
    shape = np.broadcast_shapes(sun_cos.shape, up.shape)
    if math.isinf(zone.u_w_m2k):
        return np.full(shape, env.interior_k(zone.interior))

    sky_view = 0.5 * (1.0 + up)
    beam = direct_beam_w_m2(env.sun_elevation_rad)
    through_cloud = _through_cloud(env)
    direct = through_cloud * env.beam_transmittance
    passed = env.fog_sunlight_transmittance
    up_sun = math.sin(env.sun_elevation_rad or 0.0)
    scattered = up_sun * max(passed - env.beam_transmittance, 0.0)
    diffuse = _DIFFUSE_FRACTION * passed + through_cloud * scattered
    solar = beam * (direct * sun_cos + diffuse * sky_view)

    absorbed = zone.absorptance * solar + zone.emissivity * _longwave_w_m2(env, up)
    h = float(wind_convection_w_m2k(env.wind_m_s, zone.wind_gain_j_m3k))
    t_interior = (
        _ground_k(zone, env, solar, up)
        if zone.interior == "ground"
        else env.interior_k(zone.interior)
    )
    g = h + zone.u_w_m2k
    t_ref = (h * env.t_air_k + zone.u_w_m2k * t_interior) / g
    return np.broadcast_to(
        balance_temperature_k(absorbed, zone.emissivity, g, t_ref), shape
    ).copy()


def _longwave_w_m2(env: Environment, normal_up: FloatArray) -> FloatArray:
    """What reaches a facet from the sky and the sea."""
    sky = sky_longwave_w_m2(
        env.t_air_k,
        env.cloud_fraction,
        env.cloud_base_m,
        env.fog_cover,
        env.atmosphere,
    )
    sea = (
        SEA_EMISSIVITY * STEFAN_BOLTZMANN_W_M2K4 * env.t_sea_k**4
        + (1.0 - SEA_EMISSIVITY) * sky
    )
    return 0.5 * ((1.0 + normal_up) * sky + (1.0 - normal_up) * sea)


def _ground_k(
    zone: Zone, env: Environment, solar_w_m2: FloatArray, normal_up: FloatArray
) -> FloatArray:
    """The ground under a facet's daily swing: over a day it gives back what it takes,
    so it lies at the balance of the day's mean, colder than the day where the sun never
    reaches.

    Judgement: `env` and `solar_w_m2` are the day's peak. A half sine of sun over 12 h
    averages 1 / pi of it, and the air's mean lies half its range below, a range that
    grows as the sine of the sun's elevation. With the sun down or unknown, `env` is the
    mean.
    """
    up_sun = max(math.sin(env.sun_elevation_rad or 0.0), 0.0)
    range_k = _AIR_RANGE_K * up_sun / _AIR_RANGE_SUN_SIN
    day = replace(env, t_air_k=env.t_air_k - 0.5 * range_k)
    absorbed = zone.absorptance * solar_w_m2 / math.pi
    absorbed = absorbed + zone.emissivity * _longwave_w_m2(day, normal_up)
    h = wind_convection_w_m2k(env.wind_m_s, zone.wind_gain_j_m3k)
    return balance_temperature_k(absorbed, zone.emissivity, h, day.t_air_k)


def _through_cloud(env: Environment) -> float:
    """The share of the clear sky's beam the cloud lets through, never more than all.
    The sky's diffuse light is `_DIFFUSE_FRACTION` of that beam.
    """
    k = env.sun_diffuse_fraction
    if k is None or not env.sun_elevation_rad or env.sun_elevation_rad <= 0.0:
        return 1.0 - env.cloud_fraction
    return min(solar.beam_normal(_DIFFUSE_FRACTION, k, env.sun_elevation_rad), 1.0)


def temperature_table_k(
    zone: Zone, env: Environment, n_sun: int = 33, n_up: int = 33
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """`lit_temperature_k` over its two inputs, for a shader to look up.

    Returns (sun_cos, normal_up, table): sun_cos runs from 0 to where the zone absorbs
    all the sun that reaches it, normal_up from -1 to 1, and the table is shaped
    (n_up, n_sun). The temperature is smooth in both, so a linear lookup needs no fine
    grid.
    """
    most = 1.0 / zone.absorptance if zone.absorptance else 1.0
    sun_cos = np.linspace(0.0, most, n_sun)
    up = np.linspace(-1.0, 1.0, n_up)
    return sun_cos, up, lit_temperature_k(zone, env, sun_cos[None, :], up[:, None])
