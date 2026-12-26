"""CAMS EAC4 on N128 for HK27 (issue #163), on synthetic GRIB."""

from __future__ import annotations

import numpy as np
import pytest

eccodes = pytest.importorskip("eccodes")
pytest.importorskip("healpix_analyse")

from healpix_convert.converters import cams_hk27 as c  # noqa: E402
from healpix_convert.tests.test_era5_hk27_source import (  # noqa: E402
    HAS_RING_SHT,
    _set,
    _tas,
    _wind,
)

needs_ring_sht = pytest.mark.skipif(not HAS_RING_SHT, reason="needs RingSHT")

DATE = "2024-09-03"
LEVELS = [500, 850]


def _source(tmp_path, variables=None, level=4, lmax=31):
    return c.CAMSHK27Source(
        DATE,
        level=level,
        variables=variables,
        pressure_levels=LEVELS,
        local_dir=tmp_path,
        lmax=lmax,
    )


def _write(src, skip=()):
    paths = src.grib_paths()
    table = src.table
    for name, path in paths.items():
        with open(path, "wb") as f:
            for t in src.hours:
                done = set()
                for var_name in src.names:
                    for s in table[var_name]["sources"]:
                        if src._file_of(s, t) != name or s["param"] in done:
                            continue
                        done.add(s["param"])
                        param = int(s["param"].split(".")[0])
                        if param in skip:
                            continue
                        levels = LEVELS if s["levtype"] == "pl" else [None]
                        for level in levels:
                            _grid_message(f, param, t, _values(param, t), level=level)


def _grid_message(f, param, valid, values_of, level=None):
    """As in the ERA5 tests, with the surface level type set explicitly (the
    GRIB2 sample defaults to 1000 hPa for the CAMS parameters)."""
    gid = eccodes.codes_grib_new_from_samples("reduced_gg_pl_32_grib2")
    if level is None:
        _set(gid, typeOfLevel="surface")  # the paramId may then set its own
        _set(gid, paramId=param)
    else:
        _set(gid, paramId=param)
        _set(gid, typeOfLevel="isobaricInhPa", level=level)
    _set(gid, dataDate=int(f"{valid:%Y%m%d}"), dataTime=valid.hour * 100)
    lon = eccodes.codes_get_array(gid, "longitudes")
    lat = eccodes.codes_get_array(gid, "latitudes")
    eccodes.codes_set_values(gid, values_of(lon, lat))
    eccodes.codes_write(gid, f)
    eccodes.codes_release(gid)


def _values(param, t):
    if param == 167:
        return lambda lon, lat: _tas(lon, lat, t.hour)
    if param in (165, 166):
        return lambda lon, lat: _wind(lon, lat)
    if param == 134:
        return lambda lon, lat: np.full(lon.size, 1e5)
    if param == 168:
        return lambda lon, lat: np.full(lon.size, 283.15)
    if param >= 210207:  # AOD: a sharp positive plume
        return lambda lon, lat: np.where(np.abs(lat - 15) < 8, 0.8, 0.05)
    return lambda lon, lat: np.full(lon.size, 1.0)


def test_requests(tmp_path) -> None:
    src = _source(tmp_path, variables=["tas", "ta", "aod550"])
    req = src.requests()
    assert set(req) == {"sfc", "pl"}
    for r in req.values():
        assert r["dataset"] == "cams-global-reanalysis-eac4"
        assert r["inputs"]["grid"] == "N128"
        assert r["inputs"]["data_format"] == "grib"
        assert r["inputs"]["time"] == [f"{h:02d}:00" for h in range(0, 24, 3)]
    assert req["sfc"]["inputs"]["variable"] == [
        "2m_temperature",
        "total_aerosol_optical_depth_550nm",
    ]
    assert req["pl"]["inputs"]["variable"] == ["temperature"]
    assert req["pl"]["inputs"]["pressure_level"] == ["500", "850"]
    assert all(p.name.startswith("cams_") for p in src.grib_paths().values())


def test_levels_and_table() -> None:
    assert len(c.CAMS_PRESSURE_LEVELS) == 22
    assert not set(c.CAMS_PRESSURE_LEVELS) & {750, 875, 975}
    with pytest.raises(ValueError, match="no level"):
        c.CAMSHK27Source(DATE, pressure_levels=[750, 850])
    table = c.CAMS_HK27_VARIABLES
    assert table["o3"]["sources"][0]["param"] == "210203"
    assert table["o3vi"]["sources"][0]["param"] == "210206"
    assert all(s["repr"] == "gg" for v in table.values() for s in v["sources"])
    assert table["aod550"]["clip"] == (0.0, None)


@needs_ring_sht
def test_fields(tmp_path) -> None:
    import healpix_geo

    src = _source(tmp_path, variables=["tas", "huss", "ta", "aod550"])
    _write(src)
    src.download()
    assert set(src.access_used.values()) == {"local"}
    tas, _ = src.field("tas", "PT3H")
    assert tas.shape == (8, 12 * 4**4)
    lon, lat = healpix_geo.nested.healpix_to_lonlat(
        np.arange(12 * 4**4), 4, ellipsoid="WGS84"
    )
    np.testing.assert_allclose(tas[2], _tas(lon, lat, 6), atol=1e-3)
    daily, _ = src.field("tas", "P1D")
    np.testing.assert_allclose(daily[0], tas.mean(axis=0), atol=1e-3)
    aod, diag = src.field("aod550", "PT3H")
    assert np.nanmin(aod) >= 0.0
    assert "n_clipped_low" in diag
    ta, _ = src.field("ta", "PT3H", level_index=1)
    np.testing.assert_allclose(ta, 1.0, atol=1e-4)
    attrs = src.variables()["aod550"]["attrs"]
    assert attrs["source"] == "CAMS EAC4 total_aerosol_optical_depth_550nm"
    with pytest.raises(ValueError, match="not written"):
        src.field("tas", "PT1H")


def test_missing_variable_is_an_error(tmp_path) -> None:
    src = _source(tmp_path, variables=["tas", "aod550"])
    _write(src, skip=(210207,))
    with pytest.raises(ValueError, match=r"paramId \[210207\]"):
        src.download()


def test_psf_leaves_no_empty_cell_on_n128(tmp_path) -> None:
    """The N128 grid at level 7 (#188): the ERA5 threshold leaves holes."""
    gid = eccodes.codes_grib_new_from_samples("reduced_gg_pl_128_grib2")
    lon = eccodes.codes_get_array(gid, "longitudes")
    lat = eccodes.codes_get_array(gid, "latitudes")
    eccodes.codes_release(gid)
    src = c.CAMSHK27Source(DATE, variables=["aod550"], local_dir=tmp_path)
    src._lonlat = np.stack([lon, lat])
    assert src.provenance()["psf"]["threshold"] == 0.3
    assert len(src._psf_plan().cell_ids) == src.n_cells
