"""ERA5HK27Source on synthetic GRIB files (no download).

The files are written from the ecCodes samples (reduced Gaussian N32, spectral
T63) at the paths the source expects, with analytic fields, so the result of
each method is known: a field of degree 1 comes back exactly through the
harmonic route, a constant through the PSF.
"""

from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

eccodes = pytest.importorskip("eccodes")
pytest.importorskip("healpix_analyse")

from healpix_convert.converters import era5_hk27 as source_module  # noqa: E402
from healpix_convert.converters.era5_hk27 import (  # noqa: E402
    ERA5HK27Source,
    ecmwf_to_alm,
)

try:
    from healpix_analyse import RingSHT  # noqa: F401

    HAS_RING_SHT = True
except ImportError:
    HAS_RING_SHT = False
needs_ring_sht = pytest.mark.skipif(not HAS_RING_SHT, reason="needs RingSHT")

DATE = "2026-08-12"
LEVEL = 5  # holds lmax 63 of the samples (3 * 32 - 1 = 95)
LMAX = 63
LEVELS = [500, 850]
HOURS = [datetime(2026, 8, 12, tzinfo=UTC) + timedelta(hours=h) for h in range(24)]
#: the forecast fields also need the hour that ends the day
FC_HOURS = [*HOURS, HOURS[-1] + timedelta(hours=1)]


def _tas(lon, lat, hour):
    """Degree 1 in geodetic latitude and longitude: exact through sht."""
    lat, lon = np.radians(lat), np.radians(lon)
    return 280.0 + hour + 10.0 * np.sin(lat) + 5.0 * np.cos(lat) * np.cos(lon)


def _wind(lon, lat):
    """A band-limited component (degree 1 in geodetic coordinates)."""
    return 5.0 * np.cos(np.radians(lat)) * np.cos(np.radians(lon))


def _set(gid, **keys):
    for key, value in keys.items():
        if isinstance(value, str):
            eccodes.codes_set_string(gid, key, value)
        else:
            eccodes.codes_set(gid, key, value)


def _grid_message(f, param, valid, values_of, level=None, base=None):
    gid = eccodes.codes_grib_new_from_samples("reduced_gg_pl_32_grib2")
    if level is not None:
        _set(gid, typeOfLevel="isobaricInhPa", level=level)
    _set(gid, paramId=param)
    if base is None:
        _set(gid, dataDate=int(f"{valid:%Y%m%d}"), dataTime=valid.hour * 100)
    else:
        step = (valid - base) // timedelta(hours=1)
        _set(
            gid,
            dataDate=int(f"{base:%Y%m%d}"),
            dataTime=base.hour * 100,
            stepType="avg",
            startStep=step - 1,
            endStep=step,
        )
    lon = eccodes.codes_get_array(gid, "longitudes")
    lat = eccodes.codes_get_array(gid, "latitudes")
    eccodes.codes_set_values(gid, values_of(lon, lat))
    eccodes.codes_write(gid, f)
    eccodes.codes_release(gid)


def _spectral_message(f, param, valid, level, x00):
    gid = eccodes.codes_grib_new_from_samples("sh_pl_grib2")
    _set(gid, level=level, paramId=param)
    _set(gid, dataDate=int(f"{valid:%Y%m%d}"), dataTime=valid.hour * 100)
    values = np.zeros(eccodes.codes_get_size(gid, "values"))
    values[0] = x00  # Re X_0^0: the global mean
    eccodes.codes_set_values(gid, values)
    eccodes.codes_write(gid, f)
    eccodes.codes_release(gid)


def _write(src):
    paths = src.grib_paths()
    with open(paths["sfc_an"], "wb") as f:
        for t in HOURS:
            _grid_message(f, 167, t, lambda lon, lat, t=t: _tas(lon, lat, t.hour))
            _grid_message(f, 168, t, lambda lon, lat: np.full(lon.size, 283.15))
            _grid_message(f, 134, t, lambda lon, lat: np.full(lon.size, 1e5))
            for wind, scale in ((165, 1.0), (166, -2.0)):  # 10 m wind
                _grid_message(f, wind, t, lambda lon, lat, s=scale: s * _wind(lon, lat))
    for hour in (6, 18):
        with open(paths[f"sfc_fc_{hour:02d}"], "wb") as f:
            for t in FC_HOURS:
                base, step = source_module._era5.forecast_base(t)
                if base.hour == hour:
                    _grid_message(
                        f,
                        235055,
                        t,
                        lambda lon, lat: np.full(lon.size, 1e-4),
                        base=base,
                    )
    with open(paths["pl_an_gg"], "wb") as f:
        for t in HOURS:
            for level in LEVELS:

                def hus(lon, lat, level=level):
                    # a sharp positive field: the PSF overshoots below 0
                    return np.where(np.abs(lat) < 10, 0.02, 0.0) * level / 850

                _grid_message(f, 133, t, hus, level=level)
    with open(paths["pl_an_sh"], "wb") as f:
        for t in HOURS:
            for level in LEVELS:
                _spectral_message(f, 130, t, level, 250.0 + level / 100)


def _make(tmp_path, level=LEVEL, lmax=LMAX):
    source = ERA5HK27Source(
        DATE,
        level=level,
        variables=["tas", "huss", "pr", "ta", "hus", "uas", "vas"],
        pressure_levels=LEVELS,
        local_dir=tmp_path,
        access="cds",
        lmax=lmax,
    )
    _write(source)
    return source


@pytest.fixture
def src(tmp_path):
    return _make(tmp_path)


@pytest.fixture
def src4(tmp_path):
    """Level 4 (3072 cells) for the PSF: fewer cells than the 6114 samples."""
    return _make(tmp_path, level=4, lmax=47)


def test_requests(src) -> None:
    requests = src.requests()
    assert set(requests) == {"sfc_an", "sfc_fc_06", "sfc_fc_18", "pl_an_gg", "pl_an_sh"}
    assert requests["sfc_fc_06"]["type"] == "fc"
    assert requests["sfc_fc_06"]["param"] == "235055"
    assert requests["sfc_fc_18"]["date"] == "2026-08-11/2026-08-12"
    assert "grid" not in requests["pl_an_sh"]
    assert requests["pl_an_sh"]["param"] == "130.128"
    assert requests["pl_an_gg"]["levelist"] == "500/850"
    assert set(requests["sfc_an"]["param"].split("/")) == {
        "167.128",
        "168.128",
        "134.128",
        "165.128",
        "166.128",
    }
    # file names change with the request
    other = ERA5HK27Source(DATE, variables=["tas"], local_dir=src.local_dir)
    assert other.grib_paths()["sfc_an"] != src.grib_paths()["sfc_an"]


def test_daily_mean_of_a_forecast_field_is_00_to_24(src) -> None:
    # the value of a forecast field is the mean over the hour that ends at its stamp
    assert src._times("pr", "PT1H") == src._times("tas", "P1D") == HOURS
    assert src._times("pr", "P1D") == FC_HOURS[1:]
    # step 6 of the 18 UTC forecast of the day: already in the request of 00 to 23
    assert src.requests()["sfc_fc_18"]["step"] == "/".join(map(str, range(1, 13)))


def test_daily_mean_reads_the_stamps_01_to_24(src4, monkeypatch) -> None:
    n = src4.lonlat().shape[1]
    monkeypatch.setattr(
        src4,
        "_source_values",
        lambda name, t, level: np.full(n, 1e-4 * ((t - HOURS[0]) / timedelta(hours=1))),
    )
    daily, _ = src4.field("pr", "P1D")
    hourly, _ = src4.field("pr", "PT1H")
    assert np.nanmean(daily) == pytest.approx(1e-4 * 12.5, rel=1e-3)
    assert np.nanmean(hourly) == pytest.approx(1e-4 * 11.5, rel=1e-3)


def test_missing_last_hour_is_an_error(src) -> None:
    index = src._index("sfc_fc_18")
    del index.offsets[(235055, 0, FC_HOURS[-1])]
    with pytest.raises(ValueError, match="1 fields missing"):
        src.check()


def test_download_uses_local_files(src) -> None:
    src.download()
    assert set(src.access_used.values()) == {"local"}


def test_variables_and_coordinates(src) -> None:
    variables = src.variables()
    assert variables["ta"]["dims"] == ("time", "pressure_level", "cells")
    assert variables["tas"]["taus"] == ["PT1H", "P1D"]
    assert "ending at the time stamp" in variables["pr"]["attrs"]["cell_methods"]
    assert src.coordinates()["pressure_level"].tolist() == LEVELS


@needs_ring_sht
def test_sht_is_exact_for_a_band_limited_field(src) -> None:
    import healpix_geo

    values, diag = src.field("tas", "PT1H")
    assert values.shape == (24, 12 * 4**LEVEL) and values.dtype == np.float32
    lon, lat = healpix_geo.nested.healpix_to_lonlat(
        np.arange(12 * 4**LEVEL), LEVEL, ellipsoid="WGS84"
    )
    for hour in (0, 13):
        np.testing.assert_allclose(values[hour], _tas(lon, lat, hour), atol=1e-3)
    daily, _ = src.field("tas", "P1D")
    np.testing.assert_allclose(daily[0], values.mean(axis=0), atol=1e-3)


@needs_ring_sht
def test_spectral_source(src) -> None:
    values, _ = src.field("ta", "PT1H", level_index=1)
    np.testing.assert_allclose(values, 258.5, atol=1e-4)  # X_0^0 is the mean


def test_ecmwf_to_alm_mean() -> None:
    coefficients = np.zeros(2 * (4 * 5 // 2))  # T3
    coefficients[0] = 7.0
    alm = ecmwf_to_alm(coefficients)
    assert alm[0] == pytest.approx(7.0 * np.sqrt(4 * np.pi))


def test_psf_conservative_flux(src4) -> None:
    values, diag = src4.field("pr", "PT1H")
    np.testing.assert_allclose(values[np.isfinite(values)], 1e-4, rtol=1e-3)
    assert set(diag) == {
        "cg_niters",
        "cg_residual_norms",
        "n_clipped_low",
        "n_clipped_high",
        "lam_used",
        "lam_retried",
        "converged",
    }


def test_psf_bounds_inside_the_solve(src4) -> None:
    values, diag = src4.field("hus", "PT1H", level_index=1)
    finite = values[np.isfinite(values)]
    assert finite.min() >= 0.0
    assert diag["n_clipped_low"] is not None


def test_psf_scale_keeps_the_bounds_and_the_mean(src4) -> None:
    """#182: the bound at 0 raises the mean of a sharp field; ``psf_scale``
    gives it back and stays within the bound."""
    import inspect

    from healpix_resample import PSFResampler

    if '"scale"' not in inspect.getsource(PSFResampler.resample):
        pytest.skip("healpix-resample without conservative='scale'")
    lon, lat = src4.lonlat()
    values = np.where(np.abs(lat) < 10, 0.02, 0.0)[None]
    area = src4._gauss_area()
    target = np.sum(values * area) / np.sum(area)
    errors = {}
    for method in ("psf", "psf_scale"):
        out, _ = src4._psf(values, {"clip": (0.0, None), "method": method})
        assert np.nanmin(out) >= 0.0
        errors[method] = abs(np.nanmean(out) / target - 1)
    assert errors["psf_scale"] < 5e-3
    assert errors["psf_scale"] <= errors["psf"]


def test_formula(src4) -> None:
    values, _ = src4.field("huss", "P1D")
    assert values.shape == (1, 12 * 4**4)
    np.testing.assert_allclose(values[np.isfinite(values)], 0.00763, rtol=1e-2)


def test_vectors_wait_for_healpix_analyse(src, monkeypatch) -> None:
    monkeypatch.setattr(source_module, "_has_vector_psf", lambda: False)
    try:
        source_module._spin1_api()
    except NotImplementedError:
        pass
    else:
        pytest.skip("spin-1 ring transforms are available")
    with pytest.raises(NotImplementedError, match="spin-1 ring transforms"):
        src.field("uas", "PT1H")


def _scalar_spin1_stand_in():
    """Stand-in for the healpix-analyse spin-1 API (issues #156, #157): each
    component through the scalar transform. Checks the plumbing only."""

    def map2alm_spin(plan, u, v):
        return plan.map2alm(u), plan.map2alm(v)

    def alm2map_spin(plan, alm_e, alm_b):
        return plan.alm2map(alm_e), plan.alm2map(alm_b)

    def curl_div_to_eb(alm_curl, alm_div, radius):
        return alm_curl, alm_div

    return map2alm_spin, alm2map_spin, curl_div_to_eb


@needs_ring_sht
def test_vector_plumbing_with_a_stand_in(src, monkeypatch) -> None:
    import healpix_geo

    monkeypatch.setattr(source_module, "_spin1_api", _scalar_spin1_stand_in)
    lon, lat = healpix_geo.nested.healpix_to_lonlat(
        np.arange(12 * 4**LEVEL), LEVEL, ellipsoid="WGS84"
    )
    u, _ = src.field("uas", "PT1H")
    v, _ = src.field("vas", "PT1H")
    assert src._vector_cache == {}  # freed once both components are read
    np.testing.assert_allclose(u[5], _wind(lon, lat), atol=1e-3)
    np.testing.assert_allclose(v[5], -2 * _wind(lon, lat), atol=1e-3)
    daily, _ = src.field("uas", "P1D")
    np.testing.assert_allclose(daily[0], _wind(lon, lat), atol=1e-3)


def test_vector_psf_with_a_stand_in(src4, monkeypatch) -> None:
    """Without spin-1, ``auto`` takes the vector PSF fit (healpix-resample
    #150), stood in here by two scalar fits."""
    from types import SimpleNamespace

    from healpix_resample import PSFResampler

    def resample_vector(self, u, v, **kw):
        ru = self.resample(u, return_info=True, **kw)
        rv = self.resample(v, return_info=True, **kw)
        return SimpleNamespace(
            u=ru.cell_data,
            v=rv.cell_data,
            cell_ids=ru.cell_ids,
            cg_niters=ru.cg_niters,
            n_speed_above_input=np.zeros(np.shape(u)[0], dtype=int),
        )

    monkeypatch.setattr(
        source_module,
        "_spin1_api",
        lambda: (_ for _ in ()).throw(NotImplementedError("no spin-1")),
    )
    monkeypatch.setattr(PSFResampler, "resample_vector", resample_vector, raising=False)
    u, diag = src4.field("uas", "PT1H")
    v, _ = src4.field("vas", "PT1H")
    assert u.shape == (24, 12 * 4**4)
    assert diag["n_speed_above_input"] == [0] * 24
    np.testing.assert_allclose(v, -2 * u, rtol=1e-4, atol=1e-4)
    assert np.nanmax(np.abs(u)) == pytest.approx(5.0, rel=0.05)


def test_vector_psf_refuses_coefficient_sources(tmp_path) -> None:
    src = ERA5HK27Source(
        DATE, variables=["ua"], local_dir=tmp_path, vector_method="psf_vector"
    )
    with pytest.raises(NotImplementedError, match="wind_from='grid'"):
        src._vector_method(src.table["ua"])


@pytest.mark.parametrize(
    "args, match",
    [
        (("ta", "PT1H"), "level_index"),
        (("tas", "PT1H", 0), "no level"),
        (("tas", "PT3H"), "not written"),
    ],
)
def test_field_arguments_checked(src, args, match) -> None:
    with pytest.raises(ValueError, match=match):
        src.field(*args)


def test_unavailable_refused(tmp_path) -> None:
    with pytest.raises(ValueError, match="not available"):
        ERA5HK27Source(DATE, variables=["ssh"], local_dir=tmp_path)


def _write_fc(src, param, rate, from_start):
    """Accumulations over the hour ending at the validity time (from_start
    False) or since the start of the forecast (True), for every step 1-12."""
    for hour in (6, 18):
        with open(src.grib_paths()[f"sfc_fc_{hour:02d}"], "wb") as f:
            for request in [r for r in src.requests().values() if r["type"] == "fc"]:
                if request["time"][:2] != f"{hour:02d}":
                    continue
                for day in request["date"].split("/"):
                    base = datetime.fromisoformat(day).replace(hour=hour, tzinfo=UTC)
                    for step in range(1, 13):
                        start = 0 if from_start else step - 1
                        gid = eccodes.codes_grib_new_from_samples(
                            "reduced_gg_pl_32_grib2"
                        )
                        _set(gid, paramId=param)
                        _set(
                            gid,
                            dataDate=int(f"{base:%Y%m%d}"),
                            dataTime=hour * 100,
                            stepType="accum",
                            startStep=start,
                            endStep=step,
                        )
                        n = eccodes.codes_get_size(gid, "values")
                        hours = step - start
                        eccodes.codes_set_values(gid, np.full(n, rate * 3600 * hours))
                        eccodes.codes_write(gid, f)
                        eccodes.codes_release(gid)


@pytest.mark.parametrize("from_start", [False, True])
def test_accumulated_forecast_fields(tmp_path, from_start) -> None:
    src = ERA5HK27Source(
        DATE,
        level=4,
        variables=["hfls"],
        local_dir=tmp_path,
        access="cds",
        lmax=47,
        forecast_fields="accumulated",
    )
    assert {r["param"] for r in src.requests().values()} == {"147.128"}
    _write_fc(src, 147, -80.0, from_start)  # J m-2 per second, downward
    src.download()  # local files, checked
    values, _ = src.field("hfls", "PT1H")
    np.testing.assert_allclose(values[np.isfinite(values)], 80.0, rtol=1e-3)


def test_missing_parameter_is_an_error(tmp_path) -> None:
    src = _make(tmp_path)
    paths = src.grib_paths()
    with open(paths["sfc_an"], "wb") as f:  # rewritten without 2d (168)
        for t in HOURS:
            _grid_message(f, 167, t, lambda lon, lat, t=t: _tas(lon, lat, t.hour))
            _grid_message(f, 134, t, lambda lon, lat: np.full(lon.size, 1e5))
    with pytest.raises(ValueError, match=r"paramId \[165, 166, 168\]"):
        src.download()


def test_wind_from_the_grid(tmp_path) -> None:
    src = ERA5HK27Source(
        DATE, variables=["ua", "va"], local_dir=tmp_path, wind_from="grid"
    )
    requests = src.requests()
    assert "pl_an_sh" not in requests
    assert requests["pl_an_gg"]["param"] == "131.128/132.128"
    default = ERA5HK27Source(DATE, variables=["ua", "va"], local_dir=tmp_path)
    assert default.requests()["pl_an_sh"]["param"] == "138.128/155.128"


def _failing_at(monkeypatch, method, bad_lams):
    """Wrap ``PSFResampler.<method>`` so that it raises
    ``PSFConvergenceWarning`` for the dampings in ``bad_lams``; returns the
    list of dampings asked."""
    from healpix_resample import PSFResampler
    from healpix_resample.psf import PSFConvergenceWarning

    real = getattr(PSFResampler, method)
    asked = []

    def wrapped(self, *args, lam=0.0, **kw):
        asked.append(lam)
        if lam in bad_lams:
            import warnings

            warnings.warn("stand-in: no convergence", PSFConvergenceWarning)
        return real(self, *args, lam=lam, **kw)

    monkeypatch.setattr(PSFResampler, method, wrapped)
    return asked


@pytest.mark.parametrize(
    "bad, converged", [((0.0,), True), ((0.0, source_module.PSF_LAM_RETRY), False)]
)
def test_psf_retried_with_damping(src4, monkeypatch, bad, converged) -> None:
    pytest.importorskip("healpix_resample.psf").PSFConvergenceWarning
    monkeypatch.setattr(source_module, "PSF_LAM", 0.0)  # the retry path
    asked = _failing_at(monkeypatch, "resample", bad)
    with pytest.warns(RuntimeWarning, match="stand-in"):  # passed on
        values, diag = src4.field("pr", "PT1H")
    assert asked == [0.0, source_module.PSF_LAM_RETRY]
    assert diag["lam_used"] == source_module.PSF_LAM_RETRY
    assert diag["lam_retried"] is True
    assert diag["converged"] is converged
    assert np.isfinite(values).any()


def test_psf_not_retried_when_converged(src4, monkeypatch) -> None:
    pytest.importorskip("healpix_resample.psf").PSFConvergenceWarning
    monkeypatch.setattr(source_module, "PSF_LAM", 0.0)
    asked = _failing_at(monkeypatch, "resample", ())
    _, diag = src4.field("pr", "PT1H")
    assert asked == [0.0]
    assert diag["lam_used"] == 0.0
    assert diag["lam_retried"] is False and diag["converged"] is True


def test_psf_damped_by_default(src4, monkeypatch) -> None:
    """healpix-convert #183: the first fit is already damped, with the value
    of the ERA5 HK27 trial, so it is not redone."""
    pytest.importorskip("healpix_resample.psf").PSFConvergenceWarning
    assert source_module.PSF_LAM == 0.03
    asked = _failing_at(monkeypatch, "resample", ())
    _, diag = src4.field("pr", "PT1H")
    assert asked == [0.03]
    assert diag["lam_used"] == 0.03 and diag["lam_retried"] is False


def test_vector_psf_retried_with_damping(src4, monkeypatch) -> None:
    """Vector fit: the stand-in for resample_vector (as above) is wrapped to
    fail at lam=0."""
    from types import SimpleNamespace

    from healpix_resample import PSFResampler

    pytest.importorskip("healpix_resample.psf").PSFConvergenceWarning
    monkeypatch.setattr(source_module, "PSF_LAM", 0.0)  # the retry path
    if not hasattr(PSFResampler, "resample_vector"):

        def resample_vector(self, u, v, **kw):
            ru = self.resample(u, return_info=True, **kw)
            rv = self.resample(v, return_info=True, **kw)
            return SimpleNamespace(
                u=ru.cell_data,
                v=rv.cell_data,
                cell_ids=ru.cell_ids,
                cg_niters=ru.cg_niters,
                n_speed_above_input=np.zeros(np.shape(u)[0], dtype=int),
            )

        monkeypatch.setattr(
            PSFResampler, "resample_vector", resample_vector, raising=False
        )
    asked = _failing_at(monkeypatch, "resample_vector", (0.0,))
    src4.vector_method = "psf_vector"
    monkeypatch.setattr(
        source_module,
        "_spin1_api",
        lambda: (_ for _ in ()).throw(NotImplementedError("no spin-1")),
    )
    with pytest.warns(RuntimeWarning, match="stand-in"):
        _, diag = src4.field("uas", "PT1H")
    assert asked == [0.0, source_module.PSF_LAM_RETRY]
    assert diag["lam_used"] == source_module.PSF_LAM_RETRY
    assert diag["lam_retried"] is True and diag["converged"] is True
