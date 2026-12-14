"""
healpix_convert/converters/glorys_hk27.py
=========================================
Ocean variables of the HK27 request from the Copernicus Marine global ocean
reanalysis GLORYS12 (``GLOBAL_MULTIYEAR_PHY_001_030``), as HEALPix arrays
(issue #162).

GLORYS12: daily means, regular 1/12° grid, 50 depths, east/north velocities.
For one day, :class:`GLORYSHK27Source` downloads the fields (Copernicus
Marine toolbox, Zarr output), interpolates them in depth to the 33 HK27
depths and puts them on WGS84 HEALPix. It writes nothing: the pipeline recipe
owns the store, as for ERA5 (:mod:`.era5_hk27`).

Horizontal methods (``method``):

- ``"cell_mean"`` (default): area-weighted mean of the ocean points whose
  centre falls in each cell. At level 8 a cell holds about 10 GLORYS points,
  so this is an average, exact and conservative; cells without an ocean point
  are NaN.
- ``"psf"``: the masked PSF fit of healpix-resample, as for ERA5 (heavier: 9
  million points per level).

Velocities are averaged as east/north components (``cell_mean``), which is
correct away from the poles; the vector PSF of healpix-resample (#148) can
replace it once released.

The Copernicus Marine credentials are read by the toolbox from its own
configuration; this module never sees them.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date as date_type
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np

from healpix_convert.settings import era5_hk27 as hk

#: daily means of the multiyear reanalysis and of its interim continuation
GLORYS_DATASET = "cmems_mod_glo_phy_my_0.083deg_P1D-m"
GLORYS_INTERIM_DATASET = "cmems_mod_glo_phy_myint_0.083deg_P1D-m"
#: last day of the multiyear dataset; later days come from the interim one.
#: To confirm against the catalogue before production.
GLORYS_MY_LAST_DAY = date_type(2021, 6, 30)

KELVIN = 273.15


def _v(source, units, long_name, *, depth=False, offset=0.0, vector=None,
       status="ok", note="") -> dict[str, Any]:  # fmt: skip
    return {
        "source": source,
        "units": units,
        "long_name": long_name,
        "depth": depth,
        "offset": offset,
        "vector": vector,
        "status": status,
        "note": note,
    }


#: HK27 name -> GLORYS variable. ``depth``: on the 33 HK27 depths; otherwise
#: 2D (``surface``: the first GLORYS level, 0.49 m).
GLORYS_HK27_VARIABLES: dict[str, dict[str, Any]] = {
    "to": _v("thetao", "K", "sea water potential temperature", depth=True,
             offset=KELVIN),
    "so": _v("so", "1e-3", "sea water salinity", depth=True),
    "u": _v("uo", "m s-1", "zonal velocity component", depth=True,
            vector=("current", "u")),
    "v": _v("vo", "m s-1", "meridional velocity component", depth=True,
            vector=("current", "v")),
    "so_surface": _v("so", "1e-3", "sea surface salinity",
                     note="first GLORYS level (0.49 m); daily mean"),
    "u_surface": _v("uo", "m s-1", "surface zonal current",
                    vector=("surface_current", "u"),
                    note="first GLORYS level (0.49 m); daily mean"),
    "v_surface": _v("vo", "m s-1", "surface meridional current",
                    vector=("surface_current", "v"),
                    note="first GLORYS level (0.49 m); daily mean"),
    "ssh": _v("zos", "m", "sea surface height", note="daily mean"),
    "mlotst10": _v("mlotst", "m", "ocean mixed-layer thickness (sigma T, 10 m)",
                   status="approximate",
                   note="GLORYS density criterion; daily mean"),
    "hi": _v("sithick", "m", "ice thickness"),
    "ice_u": _v("usi", "m s-1", "sea ice zonal velocity",
                vector=("ice", "u")),
    "ice_v": _v("vsi", "m s-1", "sea ice meridional velocity",
                vector=("ice", "v")),
}  # fmt: skip

#: GLORYS variables of the request
GLORYS_SOURCES = sorted({v["source"] for v in GLORYS_HK27_VARIABLES.values()})


def glorys_dataset(day: date_type) -> str:
    """Dataset id holding ``day``."""
    return GLORYS_DATASET if day <= GLORYS_MY_LAST_DAY else GLORYS_INTERIM_DATASET


def interpolate_depth(
    values: np.ndarray, source_depths: np.ndarray, target_depths: Sequence[float]
) -> np.ndarray:
    """Linear interpolation along the first axis, ``(n_src, ...)`` to
    ``(n_target, ...)``.

    Above the first source depth the first value is used (the top GLORYS
    level is at 0.49 m); below the deepest valid (non-NaN) level, NaN: no
    extrapolation into the sea floor.
    """
    src = np.asarray(source_depths, dtype=float)
    out = np.full((len(target_depths),) + values.shape[1:], np.nan, dtype=float)
    for k, z in enumerate(target_depths):
        if z <= src[0]:
            out[k] = values[0]
            continue
        j = int(np.searchsorted(src, z))
        if j >= src.size:
            continue
        w = (z - src[j - 1]) / (src[j] - src[j - 1])
        out[k] = (1 - w) * values[j - 1] + w * values[j]  # NaN if either is NaN
    return out


class CellMean:
    """Area-weighted mean of the source points falling in each HEALPix cell.

    The weight of a point of a regular grid is ``cos(latitude)``; NaN points
    (land) are left out. ``(n, n_points) -> (n, 12 * 4**level)``.
    """

    def __init__(self, lon: np.ndarray, lat: np.ndarray, level: int):
        import healpix_geo

        self.n_cells = 12 * 4**level
        cells = healpix_geo.nested.lonlat_to_healpix(
            np.asarray(lon, dtype=np.float64),
            np.asarray(lat, dtype=np.float64),
            level,
            ellipsoid="WGS84",
        )
        self.cells = np.asarray(cells, dtype=np.int64)
        self.weight = np.cos(np.radians(np.asarray(lat, dtype=np.float64)))

    def __call__(self, values: np.ndarray) -> np.ndarray:
        values = np.atleast_2d(values)
        out = np.full((values.shape[0], self.n_cells), np.nan, dtype=np.float32)
        for i, row in enumerate(values):
            ok = np.isfinite(row)
            w = self.weight[ok]
            total = np.bincount(self.cells[ok], w * row[ok], self.n_cells)
            norm = np.bincount(self.cells[ok], w, self.n_cells)
            with np.errstate(invalid="ignore", divide="ignore"):
                out[i] = np.where(norm > 0, total / norm, np.nan)
        return out


class GLORYSHK27Source:
    """One day of GLORYS12 for the HK27 request, as HEALPix arrays.

    Parameters
    ----------
    date : the day, ``YYYY-MM-DD`` (a daily mean)
    level : HEALPix refinement level (default 8)
    variables : HK27 names (default: all of :data:`GLORYS_HK27_VARIABLES`)
    depths : target depths in m (default the 33 of the request)
    local_dir : directory of the downloaded Zarr stores
    method : ``"cell_mean"`` (default) or ``"psf"``
    """

    def __init__(
        self,
        date: str,
        level: int = hk.HK27_REFINEMENT_LEVEL,
        variables: Sequence[str] | None = None,
        depths: Sequence[float] = tuple(hk.HK27_DEPTH_LEVELS),
        local_dir: Path = Path("."),
        method: str = "cell_mean",
    ):
        self.day = date_type.fromisoformat(date)
        self.level = int(level)
        names = list(GLORYS_HK27_VARIABLES) if variables is None else list(variables)
        unknown = [n for n in names if n not in GLORYS_HK27_VARIABLES]
        if unknown:
            raise ValueError(f"not available from GLORYS: {unknown}")
        if method not in ("cell_mean", "psf"):
            raise ValueError("method must be 'cell_mean' or 'psf'")
        self.names = names
        self.depths = [float(d) for d in depths]
        self.local_dir = Path(local_dir)
        self.method = method
        self.n_cells = 12 * 4**self.level
        self._ds = None
        self._regrid = None

    # ── requests and download ───────────────────────────────────────────────
    def request(self) -> dict[str, Any]:
        """Arguments of ``copernicusmarine.subset`` for the day."""
        sources = sorted({GLORYS_HK27_VARIABLES[n]["source"] for n in self.names})
        deep = any(GLORYS_HK27_VARIABLES[n]["depth"] for n in self.names)
        day = f"{self.day:%Y-%m-%d}"
        return {
            "dataset_id": glorys_dataset(self.day),
            "variables": sources,
            "start_datetime": f"{day}T00:00:00",
            "end_datetime": f"{day}T00:00:00",
            "minimum_depth": 0.0,
            "maximum_depth": 6000.0 if deep else 1.0,
            "file_format": "zarr",
            "output_directory": str(self.local_dir),
            "output_filename": self.path().name,
        }

    def path(self) -> Path:
        return self.local_dir / f"glorys_{self.day:%Y%m%d}.zarr"

    def download(self, force: bool = False) -> Path:
        """Fetch the day with the Copernicus Marine toolbox if missing."""
        path = self.path()
        if path.exists() and not force:
            return path
        import copernicusmarine

        self.local_dir.mkdir(parents=True, exist_ok=True)
        copernicusmarine.subset(**self.request())
        return path

    # ── description ─────────────────────────────────────────────────────────
    def variables(self) -> dict[str, dict[str, Any]]:
        return {
            name: {
                "dims": (
                    ("time", "depth", "cells")
                    if GLORYS_HK27_VARIABLES[name]["depth"]
                    else ("time", "cells")
                ),
                "taus": ["P1D"],
                "attrs": {
                    "long_name": GLORYS_HK27_VARIABLES[name]["long_name"],
                    "units": GLORYS_HK27_VARIABLES[name]["units"],
                    "source": f"GLORYS12 {GLORYS_HK27_VARIABLES[name]['source']}",
                    "status": GLORYS_HK27_VARIABLES[name]["status"],
                    "note": GLORYS_HK27_VARIABLES[name]["note"],
                },
            }
            for name in self.names
        }

    def coordinates(self) -> dict[str, list[float]]:
        return {"depth": list(self.depths)}

    def provenance(self) -> dict[str, Any]:
        return {
            "source_dataset": glorys_dataset(self.day),
            "source_request": self.request(),
            "method": self.method,
            "vertical": "linear in depth, no extrapolation below the deepest level",
        }

    # ── fields ──────────────────────────────────────────────────────────────
    def _dataset(self):
        if self._ds is None:
            import xarray as xr

            path = self.path()
            if not path.exists():
                raise FileNotFoundError(f"{path} missing: call download() first")
            self._ds = xr.open_zarr(path)
            missing = [
                GLORYS_HK27_VARIABLES[n]["source"]
                for n in self.names
                if GLORYS_HK27_VARIABLES[n]["source"] not in self._ds
            ]
            if missing:
                raise ValueError(
                    f"{path.name}: variables missing: {sorted(set(missing))}"
                )
        return self._ds

    def _regridder(self):
        if self._regrid is None:
            ds = self._dataset()
            lon2, lat2 = np.meshgrid(
                ds["longitude"].values, ds["latitude"].values, indexing="xy"
            )
            lon, lat = lon2.ravel(), lat2.ravel()
            if self.method == "cell_mean":
                self._regrid = CellMean(lon, lat, self.level)
            else:
                from healpix_resample import PSFResampler

                psf = PSFResampler(
                    lon_deg=lon,
                    lat_deg=lat,
                    level=self.level,
                    threshold=0.5,
                    ellipsoid="WGS84",
                    verbose=False,
                )

                def fit(values):
                    res = psf.resample(np.atleast_2d(values), lam=0.0)
                    out = np.full(
                        (np.atleast_2d(values).shape[0], self.n_cells),
                        np.nan,
                        dtype=np.float32,
                    )
                    out[:, np.asarray(res.cell_ids)] = np.asarray(res.cell_data)
                    return out

                self._regrid = fit
        return self._regrid

    def field(
        self, name: str, tau: str = "P1D", level_index: int | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """``(values, diagnostics)``: float32 ``(1, 12 * 4**level)``, the daily
        mean, NaN over land. ``level_index`` picks one of ``depths`` for 3D
        variables."""
        if name not in self.names:
            raise KeyError(f"{name} is not converted here")
        if tau != "P1D":
            raise ValueError("GLORYS gives daily means only (tau 'P1D')")
        var = GLORYS_HK27_VARIABLES[name]
        if var["depth"] and (
            level_index is None or not 0 <= level_index < len(self.depths)
        ):
            raise ValueError(f"{name} needs level_index in [0, {len(self.depths)})")
        if not var["depth"] and level_index is not None:
            raise ValueError(f"{name} has no depth")
        data = self._dataset()[var["source"]].isel(time=0)
        if "depth" in data.dims:
            if var["depth"]:
                # read only the two GLORYS levels around the target depth
                z = self.depths[level_index]
                src = data["depth"].values
                j = int(np.clip(np.searchsorted(src, z), 1, src.size - 1))
                pair = [0] if z <= src[0] else [j - 1, j]
                if z > src[-1]:
                    pair = [src.size - 1]
                values = interpolate_depth(
                    data.isel(depth=pair).values, src[pair], [z]
                )[0]
            else:
                values = data.isel(depth=0).values
        else:
            values = data.values
        values = values.astype(np.float64).ravel() + var["offset"]
        out = self._regridder()(values[None])
        return out.astype(np.float32), {
            "n_ocean_cells": int(np.isfinite(out).sum()),
        }


def days(start: str, end: str) -> list[str]:
    """ISO days from ``start`` to ``end`` included."""
    first, last = date_type.fromisoformat(start), date_type.fromisoformat(end)
    return [f"{first + timedelta(d):%Y-%m-%d}" for d in range((last - first).days + 1)]
