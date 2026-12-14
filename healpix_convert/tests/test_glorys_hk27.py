"""GLORYS12 source for the HK27 ocean variables (issue #162), synthetic data."""

from __future__ import annotations

import numpy as np
import pytest

xr = pytest.importorskip("xarray")
pytest.importorskip("healpix_geo")

from healpix_convert.converters import glorys_hk27 as g  # noqa: E402

DATE = "2024-09-03"
DEPTHS = np.array([0.494, 5.08, 9.82, 21.6, 47.4, 97.0, 186.1, 541.1])


def _store(tmp_path, n_lon=360, n_lat=181):
    """A 1° GLORYS-like day: linear profiles, land west of 0° below 60 m and
    a continent at 0-30°E."""
    lon = np.linspace(-180, 180, n_lon, endpoint=False)
    lat = np.linspace(-90, 90, n_lat)
    lon2, lat2 = np.meshgrid(lon, lat)
    land = (lon2 >= 0) & (lon2 < 30) & (np.abs(lat2) < 40)
    shallow = (lon2 < 0) & (DEPTHS[:, None, None] > 60)
    temp = 20.0 - 0.01 * DEPTHS[:, None, None] + 0 * lon2
    temp = np.where(land | shallow, np.nan, temp)
    salt = np.where(np.isnan(temp), np.nan, 35.0)
    surf = np.where(land, np.nan, 0.1 * np.cos(np.radians(lat2)))
    ds = xr.Dataset(
        {
            "thetao": (("time", "depth", "latitude", "longitude"), temp[None]),
            "so": (("time", "depth", "latitude", "longitude"), salt[None]),
            "uo": (("time", "depth", "latitude", "longitude"), (0 * temp + 0.2)[None]),
            "vo": (("time", "depth", "latitude", "longitude"), (0 * temp - 0.1)[None]),
            "zos": (("time", "latitude", "longitude"), surf[None]),
            "mlotst": (
                ("time", "latitude", "longitude"),
                np.where(land, np.nan, 30.0)[None],
            ),
            "sithick": (
                ("time", "latitude", "longitude"),
                np.where(lat2 > 80, 2.0, 0.0)[None],
            ),
            "usi": (("time", "latitude", "longitude"), np.zeros_like(lat2)[None]),
            "vsi": (("time", "latitude", "longitude"), np.zeros_like(lat2)[None]),
        },
        coords={
            "time": np.array(["2024-09-03"], dtype="datetime64[ns]"),
            "depth": DEPTHS,
            "latitude": lat,
            "longitude": lon,
        },
    )
    src = g.GLORYSHK27Source(DATE, level=4, local_dir=tmp_path)
    ds.to_zarr(src.path(), mode="w")
    return src


def test_dataset_by_date() -> None:
    assert g.glorys_dataset(g.date_type(2020, 1, 1)) == g.GLORYS_DATASET
    assert g.glorys_dataset(g.date_type(2024, 9, 3)) == g.GLORYS_INTERIM_DATASET


def test_request(tmp_path) -> None:
    src = g.GLORYSHK27Source(DATE, variables=["ssh", "hi"], local_dir=tmp_path)
    req = src.request()
    assert req["variables"] == ["sithick", "zos"]
    assert req["maximum_depth"] == 1.0 and req["file_format"] == "zarr"
    assert req["start_datetime"] == req["end_datetime"] == "2024-09-03T00:00:00"
    deep = g.GLORYSHK27Source(DATE, variables=["to"], local_dir=tmp_path).request()
    assert deep["maximum_depth"] == 6000.0


def test_interpolate_depth() -> None:
    src = np.array([1.0, 10.0, 100.0])
    values = np.array([[1.0, 5.0], [10.0, 5.0], [100.0, np.nan]])
    out = g.interpolate_depth(values, src, [0.0, 5.5, 55.0, 200.0])
    np.testing.assert_allclose(out[:, 0], [1.0, 5.5, 55.0, np.nan])
    np.testing.assert_allclose(out[:, 1], [5.0, 5.0, np.nan, np.nan])


def test_cell_mean_is_an_average() -> None:
    lon = np.repeat(np.linspace(-179, 179, 180), 90)
    lat = np.tile(np.linspace(-89, 89, 90), 180)
    regrid = g.CellMean(lon, lat, 2)
    out = regrid(np.full(lon.size, 3.0))
    finite = out[np.isfinite(out)]
    np.testing.assert_allclose(finite, 3.0)
    assert finite.size == 12 * 4**2


def test_fields(tmp_path) -> None:
    src = _store(tmp_path)
    depths = src.coordinates()["depth"]
    k20 = depths.index(20.0)
    to, diag = src.field("to", "P1D", k20)
    assert to.shape == (1, 12 * 4**4) and to.dtype == np.float32
    ocean = to[np.isfinite(to)]
    np.testing.assert_allclose(ocean, 273.15 + 20.0 - 0.2, rtol=1e-6)
    assert 0 < diag["n_ocean_cells"] < to.size  # the continent is NaN
    # below 60 m west of 0° is land: fewer ocean cells at 100 m
    to100, d100 = src.field("to", "P1D", depths.index(100.0))
    assert d100["n_ocean_cells"] < diag["n_ocean_cells"]
    # below the deepest GLORYS level: no extrapolation
    deepest, d = src.field("to", "P1D", depths.index(5500.0))
    assert d["n_ocean_cells"] == 0
    ssh, _ = src.field("ssh")
    assert np.nanmax(ssh) == pytest.approx(0.1, abs=2e-3)
    sss, _ = src.field("so_surface")
    np.testing.assert_allclose(sss[np.isfinite(sss)], 35.0)


def test_arguments_checked(tmp_path) -> None:
    src = _store(tmp_path)
    with pytest.raises(ValueError, match="level_index"):
        src.field("to")
    with pytest.raises(ValueError, match="no depth"):
        src.field("ssh", "P1D", 0)
    with pytest.raises(ValueError, match="daily means"):
        src.field("ssh", "PT1H")
    with pytest.raises(ValueError, match="not available"):
        g.GLORYSHK27Source(DATE, variables=["tke"])


def test_missing_variable_is_an_error(tmp_path) -> None:
    src = _store(tmp_path)
    xr.open_zarr(src.path()).drop_vars("zos").to_zarr(tmp_path / "x.zarr")
    other = g.GLORYSHK27Source(DATE, level=4, local_dir=tmp_path)
    other.path = lambda: tmp_path / "x.zarr"
    with pytest.raises(ValueError, match="zos"):
        other.field("ssh")
