"""The colour of the water's body from the chlorophyll and the sediment in it.

Sources
-------
Morel & Maritorena, "Bio-optical properties of oceanic waters: a reappraisal", JGR
106(C4) 7163, 2001 (doi:10.1029/2000JC000319); Lee, Carder & Arnone, "Deriving inherent
optical properties from water color: a multiband quasi-analytical algorithm for
optically deep waters", Applied Optics 41(27) 5755, 2002 (doi:10.1364/AO.41.005755);
Wozniak et al., "Inherent optical properties of suspended particulate matter in the
southern Baltic Sea", Oceanologia 53(3) 691, 2011 (doi:10.5697/oc.53-3.691).
"""

import numpy as np

from seascape.physics.atmosphere import load_table
from seascape.physics.colour import reflected_rgb

LAM_NM, _KW_PER_M, _E, _CHI = load_table("water_attenuation.csv", unpack=True)

# Morel & Maritorena 2001, eq. 7: R = f bb / a.
_F = 0.33

# Wozniak et al. 2011, tables 2 and 4: the mean absorption of detritus and
# backscattering of all particles, m^2 per g of suspended matter, four fifths of it
# organic. The algae's own small backscattering counts twice.
_DETRITUS_NM = (350.0, 400.0, 440.0, 500.0, 550.0, 600.0, 675.0)
_DETRITUS_M2_G = (0.105, 0.0762, 0.0560, 0.0367, 0.0275, 0.0195, 0.0175)
_BACK_NM = (420.0, 488.0, 550.0, 620.0)
_BACK_M2_G = (0.0107, 0.00715, 0.00619, 0.00423)


def _case_1(chl_mg_m3: float) -> tuple[np.ndarray, np.ndarray]:
    """Absorption and backscattering, m^-1, of water whose colour is all its
    chlorophyll's: Morel & Maritorena 2001, eqs. 3, 7, 8' (three loops) and 11-14, with
    pure seawater's scattering from Morel 1974.
    """
    log_chl = np.log10(chl_mg_m3)
    scattered = 0.416 * chl_mg_m3**0.766
    share = 0.002 + 0.01 * (0.5 - 0.25 * log_chl) * (LAM_NM / 550.0) ** min(
        (log_chl - 0.3) / 2, 0.0
    )
    back = 0.00288 * (LAM_NM / 500.0) ** -4.32 / 2 + share * scattered
    k = _KW_PER_M + _CHI * chl_mg_m3**_E
    absorbed = 0.75 * k
    for _ in range(2):
        r = _F * back / absorbed
        absorbed = 0.90 * k * (1.0 - r) / (1.0 + 2.25 * r)
    return absorbed, back


def reflectance(chl_mg_m3: float, sediment_g_m3: float) -> np.ndarray:
    """R(0-), the irradiance reflectance just under the surface, at `LAM_NM`: `_F`
    times backscattering over absorption. Past the wavelengths a sediment coefficient
    was measured at, its last value holds.
    """
    absorbed, back = _case_1(chl_mg_m3)
    absorbed += sediment_g_m3 * np.interp(LAM_NM, _DETRITUS_NM, _DETRITUS_M2_G)
    back += sediment_g_m3 * np.interp(LAM_NM, _BACK_NM, _BACK_M2_G)
    return _F * back / absorbed


def body_color(
    chl_mg_m3: float, sediment_g_m3: float, ior: float
) -> tuple[float, float, float]:
    """The body's diffuse colour in linear sRGB: R(0-) under daylight, times t / n^2
    out through the surface (Lee, Carder & Arnone 2002), t from Fresnel at normal
    incidence. Clipped at 0, where the colour is outside sRGB.

    Args:
        chl_mg_m3: Chlorophyll in the water, which turns it from clear blue to green.
        sediment_g_m3: Suspended matter the chlorophyll does not account for, which
            brightens it and turns it to grey-green.
        ior: Seawater's refractive index, n, which sets the Fresnel loss on the way
            out.
    """
    under = reflected_rgb(LAM_NM, reflectance(chl_mg_m3, sediment_g_m3))
    t = 1 - ((ior - 1) / (ior + 1)) ** 2
    r, g, b = np.maximum(under * t / ior**2, 0.0)
    return float(r), float(g), float(b)
