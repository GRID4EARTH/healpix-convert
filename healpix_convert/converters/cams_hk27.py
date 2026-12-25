"""
healpix_convert/converters/cams_hk27.py
=======================================
CAMS EAC4 for the HK27 request (issue #163): native reduced Gaussian grid
N128 in GRIB, WGS84 HEALPix level 7, every 3 hours.

:class:`CAMSHK27Source` has the interface of the ERA5 source
(:class:`~healpix_convert.converters.era5_hk27.ERA5HK27Source`) and reuses its
reading, regridding and daily means; only the table, the requests and the
download differ:

- two ADS requests per day (``cams-global-reanalysis-eac4``,
  ``data_format: grib``, ``grid: N128``), one for the surface and one for the
  pressure levels: together the ADS returns a zip of two files;
- 8 times a day (00, 03, ..., 21 UTC);
- the 22 HK27 pressure levels that EAC4 has (not 750, 875, 975 hPa); the
  missing ones are left out of the level axis;
- harmonic methods truncated at T255 (the EAC4 resolution).

The ADS key is read from ``~/.adsapirc`` (or ``~/.cdsapirc``) by
:func:`~healpix_convert.converters.cams.ads_key`; it is never logged or stored.
"""

from __future__ import annotations

import copy
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from healpix_convert.converters import cams as _cams
from healpix_convert.converters import era5_hk27 as _era5_hk27
from healpix_convert.settings import era5_hk27 as hk

CAMS_DATASET = "cams-global-reanalysis-eac4"
CAMS_GRID = "N128"
CAMS_LMAX = 255  # EAC4 is TL255
CAMS_LEVEL = 7  # about 50 km; N128 is about 80 km
#: PSF coverage threshold: the 0.5 of ERA5 leaves 12% of the level-7 cells empty
#: on N128, 0.3 leaves none (#188)
CAMS_PSF_THRESHOLD = 0.3
CAMS_HOURS = tuple(range(0, 24, 3))
#: HK27 pressure levels absent from EAC4
CAMS_MISSING_LEVELS = (750, 875, 975)
CAMS_PRESSURE_LEVELS = [
    p for p in hk.HK27_PRESSURE_LEVELS if p not in CAMS_MISSING_LEVELS
]

#: GRIB paramId -> ADS variable name
ADS_NAMES: dict[str, str] = {
    "151.128": "mean_sea_level_pressure",
    "167.128": "2m_temperature",
    "165.128": "10m_u_component_of_wind",
    "166.128": "10m_v_component_of_wind",
    "168.128": "2m_dewpoint_temperature",
    "134.128": "surface_pressure",
    "137.128": "total_column_water_vapour",
    "210206": "total_column_ozone",
    "130.128": "temperature",
    "133.128": "specific_humidity",
    "210203": "ozone",
    "210207": "total_aerosol_optical_depth_550nm",
    "210208": "sea_salt_aerosol_optical_depth_550nm",
    "210209": "dust_aerosol_optical_depth_550nm",
    "210210": "organic_matter_aerosol_optical_depth_550nm",
    "210211": "black_carbon_aerosol_optical_depth_550nm",
    "210212": "sulphate_aerosol_optical_depth_550nm",
    "210213": "total_aerosol_optical_depth_469nm",
    "210214": "total_aerosol_optical_depth_670nm",
    "210215": "total_aerosol_optical_depth_865nm",
    "210216": "total_aerosol_optical_depth_1240nm",
}

#: HK27 names taken from CAMS, with the ERA5 table entry they copy
_FROM_ERA5 = (
    "pres_msl", "tas", "uas", "vas", "huss", "prw", "o3vi", "ta", "hus", "o3", "rho",
)  # fmt: skip
#: ERA5 source params replaced by the CAMS ones
_PARAM_SWAP = {"203.128": "210203", "206.128": "210206"}

#: AOD fields (not HK27 names): name -> (paramId, long name)
CAMS_AOD: dict[str, tuple[str, str]] = {
    "aod550": ("210207", "total aerosol optical depth at 550 nm"),
    "ssaod550": ("210208", "sea salt aerosol optical depth at 550 nm"),
    "duaod550": ("210209", "dust aerosol optical depth at 550 nm"),
    "omaod550": ("210210", "organic matter aerosol optical depth at 550 nm"),
    "bcaod550": ("210211", "black carbon aerosol optical depth at 550 nm"),
    "suaod550": ("210212", "sulphate aerosol optical depth at 550 nm"),
    "aod469": ("210213", "total aerosol optical depth at 469 nm"),
    "aod670": ("210214", "total aerosol optical depth at 670 nm"),
    "aod865": ("210215", "total aerosol optical depth at 865 nm"),
    "aod1240": ("210216", "total aerosol optical depth at 1240 nm"),
}


def _cams_table() -> dict[str, dict[str, Any]]:
    """The HK27 entries CAMS can fill, plus the AODs; every source on the
    grid (the ADS sends no spectral fields)."""
    table = {}
    for name in _FROM_ERA5:
        var = copy.deepcopy(hk.HK27_VARIABLES[name])
        sources = []
        for src in var["sources"]:
            param = _PARAM_SWAP.get(src["param"], src["param"])
            sources.append({**src, "param": param, "repr": "gg"})
        var["sources"] = tuple(sources)
        var["fallback_sources"] = None
        var["vector_source"] = None
        table[name] = var
    for name, (param, long_name) in CAMS_AOD.items():
        table[name] = hk._var(
            long_name,
            "1",
            "atmosphere",
            sources=(hk._src(param, name),),
            method="psf",
            clip=(0.0, None),
            tau_i=True,
            note="CAMS EAC4; not an HK27 name",
        )
    for var in table.values():
        unknown = [s["param"] for s in var["sources"] if s["param"] not in ADS_NAMES]
        if unknown:
            raise ValueError(f"no ADS name for {unknown}")
    return table


CAMS_HK27_VARIABLES = _cams_table()


class CAMSHK27Source(_era5_hk27.ERA5HK27Source):
    """One day of CAMS EAC4 as HEALPix arrays (every 3 hours).

    Parameters as :class:`ERA5HK27Source`, with CAMS defaults: ``level=7``,
    the 22 EAC4 pressure levels, ``lmax=255``. ``field(name, "PT3H")`` gives
    the 8 times of the day, ``"P1D"`` their mean.
    """

    TAU = "PT3H"
    psf_threshold = CAMS_PSF_THRESHOLD

    def __init__(
        self,
        date: str,
        level: int = CAMS_LEVEL,
        variables: Sequence[str] | None = None,
        pressure_levels: Sequence[int] = tuple(CAMS_PRESSURE_LEVELS),
        local_dir: Path = Path("."),
        mean_before_resampling: bool = hk.HK27_MEAN_BEFORE_RESAMPLING,
        lmax: int = CAMS_LMAX,
        vector_method: str = "auto",
    ):
        missing = sorted(set(pressure_levels) & set(CAMS_MISSING_LEVELS))
        if missing:
            raise ValueError(f"EAC4 has no level {missing} hPa")
        super().__init__(
            date,
            level=level,
            variables=variables,
            pressure_levels=pressure_levels,
            local_dir=local_dir,
            access="cds",
            mean_before_resampling=mean_before_resampling,
            lmax=lmax,
            table=CAMS_HK27_VARIABLES,
            grid=CAMS_GRID,
            vector_method=vector_method,
        )

    # ── times ───────────────────────────────────────────────────────────────
    @property
    def hours(self) -> list[datetime]:
        start = datetime(self.day.year, self.day.month, self.day.day, tzinfo=UTC)
        return [start + timedelta(hours=h) for h in CAMS_HOURS]

    def _taus(self, var: dict) -> list[str]:
        return [self.TAU] + ([_era5_hk27.TAU_D] if var["tau_m"] else [])

    # ── description ─────────────────────────────────────────────────────────
    def variables(self) -> dict[str, dict[str, Any]]:
        out = super().variables()
        for name, entry in out.items():
            entry["attrs"]["source"] = "CAMS EAC4 " + ", ".join(
                ADS_NAMES[s["param"]] for s in self.table[name]["sources"]
            )
        return out

    def coordinates(self) -> dict[str, Any]:
        return {"pressure_level": super().coordinates()["pressure_level"]}

    def provenance(self) -> dict[str, Any]:
        return {
            "source_dataset": CAMS_DATASET,
            "source_requests": self.requests(),
            "source_access": dict(self.access_used),
            "lmax": self.lmax,
            "psf": super().provenance()["psf"],
            "mean_before_resampling": self.mean_before_resampling,
            "missing_pressure_levels": list(CAMS_MISSING_LEVELS),
        }

    # ── requests and files ──────────────────────────────────────────────────
    def requests(self) -> dict[str, dict[str, Any]]:
        """The ADS requests of the day: ``{"sfc": ..., "pl": ...}``, each
        ``{"dataset", "inputs"}``. Only requests with variables are listed."""
        sub = {n: self.table[n] for n in self.names}
        groups = hk.source_parameters(sub)
        common = {
            "date": f"{self.day:%Y-%m-%d}/{self.day:%Y-%m-%d}",
            "time": [f"{h:02d}:00" for h in CAMS_HOURS],
            "data_format": "grib",
            "grid": CAMS_GRID,
        }
        out = {}
        sfc = groups.get(("sfc", "an", "gg"), [])
        if sfc:
            out["sfc"] = {
                "dataset": CAMS_DATASET,
                "inputs": {**common, "variable": [ADS_NAMES[p] for p in sfc]},
            }
        pl = groups.get(("pl", "an", "gg"), [])
        if pl:
            out["pl"] = {
                "dataset": CAMS_DATASET,
                "inputs": {
                    **common,
                    "variable": [ADS_NAMES[p] for p in pl],
                    "pressure_level": [str(p) for p in self.pressure_levels],
                },
            }
        return out

    def grib_paths(self) -> dict[str, Path]:
        return {
            name: path.with_name(path.name.replace("era5_", "cams_", 1))
            for name, path in super().grib_paths().items()
        }

    def download(self, force: bool = False) -> dict[str, Path]:
        """Fetch the missing GRIB files from the ADS, then check them."""
        paths = self.grib_paths()
        requests = self.requests()
        self.local_dir.mkdir(parents=True, exist_ok=True)
        for name, path in paths.items():
            if path.exists() and not force:
                self.access_used[name] = "local"
                continue
            _cams.ads_retrieve(requests[name], path, _cams.ads_key())
            self.access_used[name] = "ads"
        self.check()
        return paths

    def _file_of(self, src: dict, valid: datetime) -> str:
        return "pl" if src["levtype"] == "pl" else "sfc"

    def lonlat(self):
        if self._lonlat is None:
            name = next(iter(self.grib_paths()))
            index = self._index(name)
            self._lonlat = index.read(next(iter(index.offsets)), "lonlat")
        return self._lonlat
