import numpy as np
import pytest

from seascape.blender.sea.daylight import SEAWATER_IOR
from seascape.config import Sea
from seascape.physics import colour, water


def test_the_default_water_matches_the_model_under_tabulated_d65() -> None:
    chl_mg_m3 = Sea().chlorophyll_mg_m3

    color = water.body_color(chl_mg_m3, 0.0, SEAWATER_IOR)

    # Morel & Maritorena 2001 at 0.2 mg/m^3, under CIE 15's tabulated D65.
    assert color == pytest.approx((0.0, 0.0065, 0.018), abs=1.5e-4)


def test_chlorophyll_turns_the_water_from_blue_to_green() -> None:
    chl_mg_m3 = np.geomspace(0.03, 10.0, 8)

    green_over_blue = np.array(
        [np.divide(*water.body_color(c, 0.0, SEAWATER_IOR)[1:]) for c in chl_mg_m3]
    )

    assert np.all(np.diff(green_over_blue) > 0)
    assert green_over_blue[0] < 1 < green_over_blue[-1]


def test_silt_turns_the_water_paler_and_greener_than_blue() -> None:
    clear, silty, thick = (
        np.array(water.body_color(0.2, s, SEAWATER_IOR)) for s in (0.0, 3.0, 15.0)
    )
    assert np.all(silty > clear)
    assert np.all(thick > silty)
    assert clear[1] < clear[2]
    assert thick[1] > thick[2]


def test_thick_silt_hides_the_water_s_own_colour() -> None:
    at_550_nm = np.flatnonzero(water.LAM_NM == 550.0)[0]
    thick = water.reflectance(0.2, 1e6)[at_550_nm]
    # f bb / a, with 0.00619 and 0.0275 m^2/g from Wozniak et al. 2011, tables 2 and 4.
    assert thick == pytest.approx(0.33 * 0.00619 / 0.0275, rel=1e-3)


def test_a_flat_spectrum_is_grey() -> None:
    lam_nm = np.arange(400.0, 701.0, 5.0)
    rgb = colour.reflected_rgb(lam_nm, np.full(len(lam_nm), 0.3))
    assert rgb == pytest.approx([0.3, 0.3, 0.3], abs=1e-9)
