"""The ERA5 variable table of the HK27 data request is consistent."""

import copy

import numpy as np
import pytest

from healpix_convert.settings import era5_hk27 as hk


def test_table_is_valid():
    hk.validate()


def test_pressure_levels_are_those_of_the_request():
    # the snippet of the data request, in Pa
    tr = np.arange(100_00, 900_00, 100_00)
    lt = np.arange(850_00, 1025_00, 25_00)
    ua = np.arange(10_00, 90_00, 20_00)
    levels = sorted({1_00, 5_00, 20_00, 150_00, 250_00, 750_00}.union(tr, lt, ua))
    assert [int(p) // 100 for p in levels] == hk.HK27_PRESSURE_LEVELS


def test_depth_levels_are_those_of_the_request():
    # the snippet of the data request, in m
    levels = sorted(
        {1750}.union(
            np.arange(0, 40, 10),
            np.arange(50, 150, 25),
            np.arange(0, 300, 50),
            np.arange(0, 1500, 100),
            np.arange(0, 6000, 500),
        )
    )
    assert [int(d) for d in levels] == hk.HK27_DEPTH_LEVELS
    assert len(hk.HK27_DEPTH_LEVELS) == 33


def test_level_8_holds_the_era5_truncation():
    nside = 2**hk.HK27_REFINEMENT_LEVEL
    assert hk.ERA5_LMAX <= 3 * nside - 1


def test_every_requested_name_is_in_the_table():
    assert len(hk.HK27_2D_VARIABLES) + len(hk.HK27_3D_VARIABLES) == len(
        hk.HK27_VARIABLES
    )
    for name in ("pr", "tas", "uas", "vas", "rlut", "ta", "ua", "va", "to", "ssh"):
        assert name in hk.HK27_VARIABLES


def test_instantaneous_atmospheric_fields():
    tau_i = {
        k
        for k, v in hk.HK27_VARIABLES.items()
        if v["tau_i"] and v["realm"] == "atmosphere"
    }
    assert tau_i == {"pr", "pres_msl", "tas", "uas", "vas", "rlut", "rsut"}


def test_every_era5_variable_is_written_hourly():
    for name, var in hk.HK27_VARIABLES.items():
        assert var["written_tau_i"] == (var["status"] != "unavailable"), name
        assert var["source"] == (None if var["status"] == "unavailable" else "era5")
    # the 3D fields are asked as means only, and written hourly all the same
    assert not hk.HK27_VARIABLES["ta"]["tau_i"]
    assert hk.HK27_VARIABLES["ta"]["written_tau_i"]


def test_formulas_use_grid_sources_by_name():
    for name, var in hk.available().items():
        if var["formula"] is None:
            continue
        read, _ = hk.formula_names(var["formula"])
        names = {src["name"] for src in var["sources"]}
        assert read <= names | hk.FORMULA_NAMES, name
        assert all(src["repr"] == "gg" for src in var["sources"]), name
    assert hk.formula_names("a = 2 * x; a + y") == ({"x", "y"}, {"a"})
    for refused in ("x.real", "x[0]", "a = 1", "lambda: 1", "x if y else 1"):
        with pytest.raises(ValueError):
            hk.formula_names(refused)
    # a call is allowed; validate refuses the names it does not know
    assert hk.formula_names("__import__(x)")[0] == {"__import__", "x"}


def test_wind_on_pressure_levels_comes_from_vorticity_and_divergence():
    for name in ("ua", "va"):
        var = hk.HK27_VARIABLES[name]
        assert var["vector_source"] == "vo_d" and var["formula"] is None
        assert [src["short_name"] for src in var["sources"]] == ["vo", "d"]
    assert hk.HK27_VARIABLES["uas"]["vector_source"] is None


def test_vector_pairs():
    assert hk.vector_pairs() == {
        "wind_10m": ("uas", "vas"),
        "surface_stress": ("tauu", "tauv"),
        "wind": ("ua", "va"),
    }


def test_masked_and_bounded_fields_are_not_harmonic():
    for name in ("sic", "to_surface", "clt", "pr", "hus"):
        assert hk.HK27_VARIABLES[name]["method"].startswith("psf")
    for name in ("tas", "pres_msl", "ta", "gpsm"):
        assert hk.HK27_VARIABLES[name]["method"] == "sht"


def test_source_parameters_are_split_by_request():
    groups = hk.source_parameters()
    assert set(groups) == {
        ("sfc", "an", "gg"),
        ("sfc", "fc", "gg"),
        ("pl", "an", "gg"),
        ("pl", "an", "sh"),
    }
    # coefficients only where they are used as they are: ta and the wind
    assert groups[("pl", "an", "sh")] == ["130.128", "138.128", "155.128"]
    assert "133.128" in groups[("pl", "an", "gg")]
    for params in groups.values():
        assert len(params) == len(set(params))


def test_unavailable_fields_say_why():
    missing = {k for k, v in hk.HK27_VARIABLES.items() if v["status"] == "unavailable"}
    assert {"ssh", "to", "qtop", "hi"} <= missing
    assert not missing & set(hk.available())


@pytest.mark.parametrize(
    "change, message",
    [
        ({"method": "bilinear"}, "unknown method"),
        ({"clip": (0.0, None)}, "cannot be bounded"),
        ({"vector": ("x", "u")}, "must come together"),
        ({"sources": ()}, "no source"),
        ({"source": "glorys12"}, "unknown source"),
        ({"formula": "tas + nothing"}, "unknown names"),
        ({"formula": "p * 1"}, "outside pressure levels"),
        ({"vector_source": "vo_d"}, "goes with sht_spin1"),
    ],
)
def test_validate_refuses(change, message):
    table = copy.deepcopy(hk.HK27_VARIABLES)
    table["tas"].update(change)
    with pytest.raises(ValueError, match=message):
        hk.validate(table)


def test_validate_refuses_half_a_vector():
    table = copy.deepcopy(hk.HK27_VARIABLES)
    del table["vas"]
    with pytest.raises(ValueError, match="needs both u and v"):
        hk.validate(table)


def test_cloud_fraction_on_pressure_levels():
    cl = hk.HK27_VARIABLES["cl"]
    assert cl["sources"][0]["param"] == "248.128"
    assert cl["method"] == "psf_conservative" and cl["clip"] == (0.0, 1.0)
    assert cl["levels"] == "pressure"


def test_hydrometeors_keep_their_mean():
    """healpix-convert #182: sparse fields on pressure levels are fitted
    with the conservative PSF, which keeps the global mean."""
    for name in ("cl", "clw", "cli", "qr", "qs"):
        assert hk.HK27_VARIABLES[name]["method"] == "psf_conservative", name


def test_snow_fraction_is_derived():
    snow = hk.HK27_VARIABLES["hydro_fract_snow_box"]
    assert "260038" not in [src["param"] for src in snow["sources"]]
    assert snow["formula"] is not None


def test_wind_fallback_on_the_grid():
    for name, param in (("ua", "131.128"), ("va", "132.128")):
        fallback = hk.HK27_VARIABLES[name]["fallback_sources"]
        assert [src["param"] for src in fallback] == [param]
        assert fallback[0]["repr"] == "gg"


def test_accumulated_equivalents():
    table = hk.with_accumulations()
    hk.validate(table)
    forecast = [
        src
        for var in hk.available(table).values()
        for src in var["sources"]
        if src["type"] == "fc"
    ]
    assert forecast and all(src["accumulated"] for src in forecast)
    params = {src["param"] for src in forecast}
    # the 16 accumulated parameters of the retrieval test of 2026-12-14
    assert params == {
        "228.128", "142.128", "147.128", "146.128", "182.128", "175.128",
        "177.128", "179.128", "212.128", "169.128", "176.128", "178.128",
        "180.128", "181.128", "8.128", "9.128",
    }  # fmt: skip
    pr = table["pr"]["sources"][0]
    assert pr["name"] == "avg_tprate"  # formulas keep working
    assert pr["scale"] == pytest.approx(1000 / 3600)
    assert table["hfls"]["sources"][0]["scale"] == pytest.approx(1 / 3600)
    # the module table is not changed
    assert hk.HK27_VARIABLES["pr"]["sources"][0]["param"] == "235055"
    assert hk.ERA5_FORECAST_FIELDS == "mean_rate"
