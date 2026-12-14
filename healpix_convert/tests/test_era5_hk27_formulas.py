"""The formulas of the ERA5 HK27 table, evaluated on hand values."""

import numpy as np
import pytest

from healpix_convert.converters.era5_formulas import esat_water, evaluate
from healpix_convert.settings import era5_hk27 as hk

V = hk.HK27_VARIABLES


def test_esat_water() -> None:
    # 611.21 Pa at the triple point; about 2339 Pa at 20 °C (WMO: 2339 Pa)
    assert esat_water(273.16) == pytest.approx(611.21)
    assert esat_water(293.15) == pytest.approx(2339, rel=2e-3)


def test_huss() -> None:
    d2m, sp = np.array([283.15]), np.array([100000.0])
    e = esat_water(d2m)
    eps = hk.RD / hk.RV
    expected = eps * e / (sp - (1 - eps) * e)
    got = evaluate(V["huss"]["formula"], {"d2m": d2m, "sp": sp})
    np.testing.assert_allclose(got, expected)
    assert 0.007 < got[0] < 0.008  # about 7.6 g/kg at a dewpoint of 10 °C


def test_fluxes_and_upward_radiation() -> None:
    assert evaluate(V["hfls"]["formula"], {"avg_slhtf": np.array([-80.0])}) == 80.0
    got = evaluate(
        V["rlus"]["formula"],
        {"avg_sdlwrf": np.array([350.0]), "avg_snlwrf": np.array([-60.0])},
    )
    assert got == 410.0


def test_density_and_vertical_wind() -> None:
    t, q, p = np.array([273.15]), np.array([0.0]), 50000.0
    rho = evaluate(V["rho"]["formula"], {"t": t, "q": q}, p=p)
    np.testing.assert_allclose(rho, p / (hk.RD * 273.15))
    w = evaluate(V["w"]["formula"], {"w": np.array([-1.0]), "t": t, "q": q}, p=p)
    np.testing.assert_allclose(w, 1.0 / (rho * hk.G0))  # ascent is positive


def test_snow_fraction_is_bounded() -> None:
    sd, rsn = np.array([0.0, 0.005, 0.1]), np.array([300.0, 300.0, 300.0])
    got = evaluate(V["hydro_fract_snow_box"]["formula"], {"sd": sd, "rsn": rsn})
    np.testing.assert_allclose(got, [0.0, (1000 * 0.005 / 300) / 0.1, 1.0])


def test_every_formula_of_the_table_evaluates() -> None:
    for name, var in hk.available().items():
        if var["formula"] is None:
            continue
        fields = {src["name"]: np.array([300.0]) for src in var["sources"]}
        p = 50000.0 if var["levels"] == "pressure" else None
        assert np.all(np.isfinite(evaluate(var["formula"], fields, p=p))), name


@pytest.mark.parametrize(
    "formula, match",
    [
        ("x + y", "unknown name 'y'"),
        ("__import__(x)", "not allowed"),
        ("x.real", "not allowed"),
        ("minimum(x, out=x)", "not allowed"),
        ("'a' * 3", "not allowed"),
    ],
)
def test_refused(formula, match) -> None:
    with pytest.raises(ValueError, match=match):
        evaluate(formula, {"x": np.array([1.0])})
