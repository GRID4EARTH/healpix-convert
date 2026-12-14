"""Wind and stress of the HK27 ERA5 source against the real vector code:
spin-1 ring transforms and wind from vorticity/divergence (healpix-analyse
#156/#157, PR #160) and the vector PSF fit (healpix-resample PR #150).
Skipped while those are not installed."""

from __future__ import annotations

import numpy as np
import pytest

eccodes = pytest.importorskip("eccodes")
pytest.importorskip("healpix_analyse")

from healpix_convert.converters import era5_hk27 as source_module  # noqa: E402
from healpix_convert.converters.era5_hk27 import IFS_RADIUS  # noqa: E402
from healpix_convert.tests.test_era5_hk27_source import (  # noqa: E402
    DATE,
    HOURS,
    LEVELS,
    _grid_message,
    _make,
    _set,
    _tas,
)


def _has_spin1() -> bool:
    try:
        source_module._spin1_api()
    except NotImplementedError:
        return False
    return True


needs_spin1 = pytest.mark.skipif(
    not _has_spin1(), reason="needs healpix-analyse spin-1"
)
needs_vector_psf = pytest.mark.skipif(
    not source_module._has_vector_psf(), reason="needs PSFResampler.resample_vector"
)

U0 = 10.0  # m/s, solid rotation


def _u(lon, lat):
    """Solid rotation plus the gradient of cos(lat) cos(lon): band-limited."""
    lam, phi = np.radians(lon), np.radians(lat)
    return U0 * np.cos(phi) - 3.0 * np.sin(lam)


def _v(lon, lat):
    lam, phi = np.radians(lon), np.radians(lat)
    return -3.0 * np.sin(phi) * np.cos(lam)


def _write_wind(src):
    with open(src.grib_paths()["sfc_an"], "wb") as f:
        for t in HOURS:
            _grid_message(f, 167, t, lambda lon, lat, t=t: _tas(lon, lat, t.hour))
            _grid_message(f, 168, t, lambda lon, lat: np.full(lon.size, 283.15))
            _grid_message(f, 134, t, lambda lon, lat: np.full(lon.size, 1e5))
            _grid_message(f, 165, t, _u)
            _grid_message(f, 166, t, _v)


def _cells(level):
    import healpix_geo

    return healpix_geo.nested.healpix_to_lonlat(
        np.arange(12 * 4**level), level, ellipsoid="WGS84"
    )


@needs_spin1
def test_10m_wind_spin1(tmp_path) -> None:
    src = _make(tmp_path)
    _write_wind(src)
    src.vector_method = "sht_spin1"
    lon, lat = _cells(src.level)
    u, _ = src.field("uas", "PT1H")
    v, _ = src.field("vas", "PT1H")
    np.testing.assert_allclose(u[7], _u(lon, lat), atol=1e-4 * U0)
    np.testing.assert_allclose(v[7], _v(lon, lat), atol=1e-4 * U0)
    daily, _ = src.field("uas", "P1D")
    np.testing.assert_allclose(daily[0], _u(lon, lat), atol=1e-4 * U0)


def _spectral(f, param, valid, level, coefficients):
    gid = eccodes.codes_grib_new_from_samples("sh_pl_grib2")
    _set(gid, level=level, paramId=param)
    _set(gid, dataDate=int(f"{valid:%Y%m%d}"), dataTime=valid.hour * 100)
    values = np.zeros(eccodes.codes_get_size(gid, "values"))
    for index, value in coefficients.items():
        values[index] = value
    eccodes.codes_set_values(gid, values)
    eccodes.codes_write(gid, f)
    eccodes.codes_release(gid)


@needs_spin1
def test_pressure_level_wind_from_vorticity(tmp_path) -> None:
    """Solid rotation u = U0 cos(lat): vorticity 2 U0 sin(lat) / R, no
    divergence. In ECMWF coefficients (normalised to 4 pi) sin(lat) is
    P_1^0 / sqrt(3), so X_1^0 = 2 U0 / (R sqrt(3)) (index 2: the Re of
    the second m = 0 pair)."""
    src = source_module.ERA5HK27Source(
        DATE,
        level=5,
        variables=["ua", "va"],
        pressure_levels=LEVELS,
        local_dir=tmp_path,
        access="cds",
        lmax=63,
    )
    x10 = 2 * U0 / (IFS_RADIUS * np.sqrt(3))
    with open(src.grib_paths()["pl_an_sh"], "wb") as f:
        for t in HOURS:
            for level in LEVELS:
                _spectral(f, 138, t, level, {2: x10})
                _spectral(f, 155, t, level, {})
    src.download()
    lon, lat = _cells(5)
    u, _ = src.field("ua", "PT1H", level_index=0)
    v, _ = src.field("va", "PT1H", level_index=0)
    np.testing.assert_allclose(u[3], U0 * np.cos(np.radians(lat)), atol=1e-6 * U0)
    np.testing.assert_allclose(v[3], 0.0, atol=1e-6 * U0)


@needs_vector_psf
def test_10m_wind_vector_psf(tmp_path) -> None:
    src = _make(tmp_path, level=4, lmax=47)
    _write_wind(src)
    src.vector_method = "psf_vector"
    lon, lat = _cells(4)
    u, diag = src.field("uas", "PT1H")
    v, _ = src.field("vas", "PT1H")
    assert "n_speed_above_input" in diag and len(diag["n_speed_above_input"]) == 24
    ok = np.isfinite(u[0])
    assert ok.mean() > 0.99
    # a least-squares fit at level 4 from N32: close, not exact
    np.testing.assert_allclose(u[0][ok], _u(lon, lat)[ok], atol=0.05 * U0)
    np.testing.assert_allclose(v[0][ok], _v(lon, lat)[ok], atol=0.05 * U0)
