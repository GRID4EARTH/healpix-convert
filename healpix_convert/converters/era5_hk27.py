"""
healpix_convert/converters/era5_hk27.py
=======================================
ERA5 fields of the HK27 Tier 1 data request, one day at a time, as level-8
HEALPix arrays on WGS84.

The variables, their ERA5 sources, formulas and resampling methods come from
:mod:`healpix_convert.settings.era5_hk27`. This module fetches the GRIB files
of one day, reads the source fields, evaluates the formulas on the source grid
and puts each field on HEALPix with the method of its variable:

``sht``
    Spherical harmonic analysis on the N320 rings (Gauss-Legendre weights)
    truncated at ``lmax`` (639), or the archived T639 coefficients when the
    source is spectral; synthesis at the WGS84 cell centres
    (``healpix_analyse.RingSHT``).
``sht_spin1``
    The two components of a vector together, through spin-1 transforms; on
    pressure levels from the archived vorticity and divergence. Needs the
    spin-1 ring transforms of healpix-analyse (see :func:`_spin1_api`).
``psf``, ``psf_conservative``
    ``healpix_resample.PSFResampler`` with the bounds of the variable inside
    the solve (``clip``) and, for the second, the integral kept
    (``conservative=True``). NaN source points (land or sea masks) are left
    out of the solve.

It writes nothing: the caller (the healpix-pipeline recipe) owns the store and
asks for one array at a time with :meth:`ERA5HK27Source.field`.

Usage
-----
::

    src = ERA5HK27Source(date="2026-08-12", local_dir=Path("grib"), access="auto")
    src.download()
    values, diagnostics = src.field("ta", "PT1H", level_index=0)  # (24, 786432)
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from datetime import date as date_type
from pathlib import Path
from typing import Any

import numpy as np

from healpix_convert.converters import era5 as _era5
from healpix_convert.converters.era5 import forecast_requests
from healpix_convert.converters.era5_formulas import evaluate
from healpix_convert.settings import era5_hk27 as hk
from healpix_convert.settings.era5 import CDS_DATASET

log = logging.getLogger(__name__)

TAU_I = "PT1H"
TAU_D = "P1D"
#: PSFResampler settings (as the ERA5 converter)
PSF_THRESHOLD = 0.5
#: damping of a second PSF fit, done when the fit with ``PSF_LAM`` fails its
#: convergence checks (``PSFConvergenceWarning``); the value proposed in
#: healpix-resample #153/#154
PSF_LAM_RETRY = 0.03
#: iterations of the ring analysis (healpix-analyse #155): without them the
#: analysis on a reduced Gaussian grid leaves errors of about 1e-2
RING_N_ITER = 10
#: damping of the PSF fit: without it a fit with bounds (``clip``) does not
#: converge and is noisy at small scales (healpix-convert #183); 0.03 is
#: the value of the ERA5 HK27 trial, which fields without bounds ignore
PSF_LAM = 0.03
#: ``conservative`` argument of ``PSFResampler.resample`` for each PSF method;
#: ``"scale"`` needs healpix-resample with #185
PSF_CONSERVATIVE = {"psf": False, "psf_conservative": True, "psf_scale": "scale"}
#: radius of the IFS sphere, m: vorticity and divergence refer to it
IFS_RADIUS = 6_371_229.0
#: ECMWF spectral coefficients to orthonormal a_lm: a_lm = sqrt(4 pi) X_n^m,
#: times (-1)^m if ECMWF_CONDON_SHORTLEY (assumed; to be checked on one field
#: archived both as coefficients and on the grid before a production)
ECMWF_CONDON_SHORTLEY = True

#: the requests of one day, by name; each gives one GRIB file
REQUESTS = ("sfc_an", "sfc_fc_06", "sfc_fc_18", "pl_an_gg", "pl_an_sh")


def _param_id(param: str) -> int:
    """GRIB paramId of a MARS param (``"130.128"`` → 130, ``"235055"``)."""
    return int(param.split(".")[0])


def _spin1_api():
    """``(map2alm_spin, alm2map_spin, curl_div_to_eb)`` of healpix-analyse.

    Coded against the API proposed in healpix-analyse issues #156 and #157
    (not released yet): ``plan.map2alm_spin(u, v) -> (almE, almB)`` and
    ``plan.alm2map_spin(almE, almB) -> (u, v)`` on a ``RingSHT`` plan, east
    and north components; ``curl_div_to_eb(alm_curl=, alm_div=, radius=)``.
    Raises ``NotImplementedError`` while they are missing.
    """
    try:
        from healpix_analyse import RingSHT
    except ImportError:
        RingSHT = None
    missing = [n for n in ("map2alm_spin", "alm2map_spin") if not hasattr(RingSHT, n)]
    try:
        from healpix_analyse import curl_div_to_eb
    except ImportError:
        curl_div_to_eb = None
        missing.append("curl_div_to_eb")
    if missing:
        raise NotImplementedError(
            "sht_spin1 needs the spin-1 ring transforms of healpix-analyse "
            f"(issues #156, #157; missing: {', '.join(missing)})"
        )
    return (
        lambda plan, u, v: plan.map2alm_spin(u, v, n_iter=RING_N_ITER),
        lambda plan, alm_e, alm_b: plan.alm2map_spin(alm_e, alm_b),
        lambda alm_curl, alm_div, radius: curl_div_to_eb(
            alm_curl=alm_curl, alm_div=alm_div, radius=radius
        ),
    )


def _analyse(plan, values):
    """Scalar ring analysis, iterated when the installed healpix-analyse
    supports it (#155); a warning otherwise."""
    import inspect
    import warnings

    if "n_iter" in inspect.signature(plan.map2alm).parameters:
        return plan.map2alm(values, n_iter=RING_N_ITER)
    warnings.warn(
        "healpix-analyse without iterated ring analysis (#155): errors of about "
        "1e-2 on reduced grids",
        stacklevel=2,
    )
    return plan.map2alm(values)


def _convergence_warning():
    """``PSFConvergenceWarning`` of healpix-resample, or ``None`` if the
    installed version has none (then no fit is retried)."""
    try:
        from healpix_resample.psf import PSFConvergenceWarning
    except ImportError:
        return None
    return PSFConvergenceWarning


def _fit_with_retry(fit) -> tuple[Any, dict[str, Any]]:
    """``fit(lam)`` with ``PSF_LAM``, again with ``PSF_LAM_RETRY`` if the
    first one raised ``PSFConvergenceWarning``.

    Every warning is passed on to the caller. Returns the result kept and
    ``{"lam_used", "lam_retried", "converged"}``; ``converged`` is False when
    the fit kept still raised the warning.
    """
    import warnings

    category = _convergence_warning()

    def run(lam):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = fit(lam)
        for w in caught:
            warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
        failed = category is not None and any(
            issubclass(w.category, category) for w in caught
        )
        return result, failed

    result, failed = run(PSF_LAM)
    lam_used, retried = PSF_LAM, False
    if failed and PSF_LAM_RETRY != PSF_LAM:
        log.warning(
            "PSF fit did not converge with lam=%s; redoing it with lam=%s",
            PSF_LAM,
            PSF_LAM_RETRY,
        )
        result, failed = run(PSF_LAM_RETRY)
        lam_used, retried = PSF_LAM_RETRY, True
    return result, {
        "lam_used": lam_used,
        "lam_retried": retried,
        "converged": not failed,
    }


def _has_vector_psf() -> bool:
    """``PSFResampler.resample_vector`` (healpix-resample PR #150) present."""
    try:
        from healpix_resample import PSFResampler
    except ImportError:
        return False
    return hasattr(PSFResampler, "resample_vector")


def _ring_sht():
    try:
        from healpix_analyse import RingSHT
    except ImportError as err:
        raise NotImplementedError(
            "sht needs healpix_analyse.RingSHT (healpix-analyse PR #154), "
            "not in the installed healpix-analyse"
        ) from err
    return RingSHT


class _GribIndex:
    """Where each message of a GRIB file is: ``(paramId, level, validity) ->
    byte offset``, the level in hPa on pressure levels and 0 otherwise.
    Messages are read one at a time, when needed."""

    def __init__(self, path: Path):
        import eccodes

        self.path = path
        self.offsets: dict[tuple[int, int, datetime], int] = {}
        #: (startStep, endStep) of each message, hours
        self.steps: dict[tuple[int, int, datetime], tuple[int, int]] = {}
        with open(path, "rb") as f:
            while (gid := eccodes.codes_grib_new_from_file(f)) is not None:
                try:
                    pressure = eccodes.codes_get(gid, "typeOfLevel") == "isobaricInhPa"
                    key = (
                        int(eccodes.codes_get(gid, "paramId")),
                        # surface fields: 0, whatever their level type says
                        int(eccodes.codes_get(gid, "level")) if pressure else 0,
                        datetime.strptime(
                            f"{eccodes.codes_get(gid, 'validityDate'):08d}"
                            f"{eccodes.codes_get(gid, 'validityTime'):04d}",
                            "%Y%m%d%H%M",
                        ).replace(tzinfo=UTC),
                    )
                    self.offsets[key] = int(eccodes.codes_get(gid, "offset"))
                    self.steps[key] = (
                        int(eccodes.codes_get(gid, "startStep")),
                        int(eccodes.codes_get(gid, "endStep")),
                    )
                finally:
                    eccodes.codes_release(gid)

    def read(self, key, what: str = "values") -> np.ndarray:
        import eccodes

        if key not in self.offsets:
            raise KeyError(f"{self.path.name}: no message {key}")
        with open(self.path, "rb") as f:
            f.seek(self.offsets[key])
            gid = eccodes.codes_grib_new_from_file(f)
            try:
                if what == "lonlat":
                    return np.stack(
                        [
                            eccodes.codes_get_array(gid, "longitudes"),
                            eccodes.codes_get_array(gid, "latitudes"),
                        ]
                    )
                if what == "truncation":
                    return np.array(eccodes.codes_get(gid, "J"))
                values = eccodes.codes_get_values(gid).astype(np.float64)
                if what == "values" and eccodes.codes_get(gid, "bitmapPresent"):
                    missing = eccodes.codes_get(gid, "missingValue")
                    values[values == missing] = np.nan
                return values
            finally:
                eccodes.codes_release(gid)


def ecmwf_to_alm(coefficients: np.ndarray) -> np.ndarray:
    """Complex orthonormal ``a_lm`` (m-major, m >= 0) from the real/imaginary
    pairs of an ECMWF spectral field (``spectral_complex``), same truncation.

    ECMWF stores, for m = 0..T and n = m..T, the pair (Re, Im) of X_n^m with
    harmonics normalised to 4 pi over the sphere: ``a = sqrt(4 pi) X``, and
    ``(-1)^m`` if the two differ by the Condon-Shortley phase.
    """
    pairs = coefficients[0::2] + 1j * coefficients[1::2]
    n_alm = pairs.size
    lmax = int(round((np.sqrt(8 * n_alm + 1) - 3) / 2))
    if (lmax + 1) * (lmax + 2) // 2 != n_alm:
        raise ValueError(f"{coefficients.size} values are not a triangular truncation")
    alm = pairs * np.sqrt(4 * np.pi)
    if ECMWF_CONDON_SHORTLEY:
        m = np.concatenate([np.full(lmax - mm + 1, mm) for mm in range(lmax + 1)])
        alm = alm * (-1.0) ** m
    return alm


class ERA5HK27Source:
    """One day of ERA5 for the HK27 request, as HEALPix arrays.

    Parameters
    ----------
    date : the day, ``YYYY-MM-DD``; hourly fields are 00 to 23 UTC, daily means
        are over 00 to 24 UTC (see :meth:`_times`)
    level : HEALPix refinement level of the output (default 8)
    variables : names of the table to convert (default: all available)
    pressure_levels : hPa (default the 25 of the request)
    local_dir : directory of the GRIB files (fetched if missing)
    access : ``"auto"``, ``"mars"`` or ``"cds"`` (see ``ERA5Converter``)
    mean_before_resampling : daily means taken on the source grid (one
        resampling) instead of the mean of the 24 hourly HEALPix maps; the
        same for ``sht``, close for the PSF methods
    lmax : truncation of the harmonic methods (default 639, T639)
    table : the variable table (default ``HK27_VARIABLES``)
    forecast_fields : ``"mean_rate"`` (the 235xxx parameters) or
        ``"accumulated"`` (tp, slhf, ...; see ``era5_hk27.with_accumulations``)
    wind_from : ``"vo_d"`` (pressure-level wind from the archived vorticity
        and divergence) or ``"grid"`` (u and v on the grid, the fallback)
    vector_method : ``"sht_spin1"`` (vector harmonic transform, healpix-analyse
        #156), ``"psf_vector"`` (vector PSF fit, healpix-resample #150, grid
        sources only) or ``"auto"`` (the first one available)

    A parameter missing from a delivered GRIB file is an error (MARS drops
    some parameters from a request without saying so): see :meth:`check`.
    """

    #: coverage threshold of the PSF fit
    psf_threshold = PSF_THRESHOLD

    def __init__(
        self,
        date: str,
        level: int = hk.HK27_REFINEMENT_LEVEL,
        variables: Sequence[str] | None = None,
        pressure_levels: Sequence[int] = tuple(hk.HK27_PRESSURE_LEVELS),
        local_dir: Path = Path("."),
        access: str = "auto",
        mean_before_resampling: bool = hk.HK27_MEAN_BEFORE_RESAMPLING,
        lmax: int = hk.ERA5_LMAX,
        table: dict[str, dict] | None = None,
        grid: str = hk.ERA5_GRID,
        forecast_fields: str = hk.ERA5_FORECAST_FIELDS,
        wind_from: str = "vo_d",
        vector_method: str = "auto",
    ):
        self.day = date_type.fromisoformat(date)
        self.level = int(level)
        table = hk.HK27_VARIABLES if table is None else table
        if forecast_fields == "accumulated":
            table = hk.with_accumulations(table)
        elif forecast_fields != "mean_rate":
            raise ValueError("forecast_fields must be 'mean_rate' or 'accumulated'")
        if wind_from == "grid":
            table = {name: dict(var) for name, var in table.items()}
            for var in table.values():
                if var["fallback_sources"] is not None:
                    var.update(
                        sources=var["fallback_sources"],
                        vector_source=None,
                        fallback_sources=None,
                    )
        elif wind_from != "vo_d":
            raise ValueError("wind_from must be 'vo_d' or 'grid'")
        if vector_method not in ("auto", "sht_spin1", "psf_vector"):
            raise ValueError(
                "vector_method must be 'auto', 'sht_spin1' or 'psf_vector'"
            )
        self.vector_method = vector_method
        self.forecast_fields = forecast_fields
        self.wind_from = wind_from
        self.table = table
        hk.validate(self.table)
        available = hk.available(self.table)
        names = list(available) if variables is None else list(variables)
        unknown = [n for n in names if n not in available]
        if unknown:
            raise ValueError(f"not available from ERA5: {unknown}")
        self.names = names
        self.pressure_levels = [int(p) for p in pressure_levels]
        self.local_dir = Path(local_dir)
        if access not in _era5.ACCESS_MODES:
            raise ValueError(f"access must be one of {_era5.ACCESS_MODES}")
        self.access = access
        self.access_used: dict[str, str] = {}
        self.mean_before_resampling = bool(mean_before_resampling)
        self.lmax = int(lmax)
        if self.lmax > 3 * 2**self.level - 1:
            raise ValueError(f"level {self.level} cannot hold lmax {self.lmax}")
        self.grid = grid
        self._indexes: dict[str, _GribIndex] = {}
        self._lonlat: np.ndarray | None = None
        self._plans: dict[str, Any] = {}
        self._vector_cache: dict[tuple, tuple] = {}

    # ── what is converted ────────────────────────────────────────────────────
    @property
    def n_cells(self) -> int:
        return 12 * 4**self.level

    @property
    def hours(self) -> list[datetime]:
        start = datetime(self.day.year, self.day.month, self.day.day, tzinfo=UTC)
        return [start + timedelta(hours=h) for h in range(24)]

    @property
    def forecast_hours(self) -> list[datetime]:
        """00 to 24 UTC: what the forecast fields need, the 24 hourly stamps and
        the one that ends the last hour of the day (no larger request: MARS gives
        step 6 of the 18 UTC forecast anyway)."""
        return [*self.hours, self.hours[-1] + timedelta(hours=1)]

    def _taus(self, var: dict) -> list[str]:
        taus = [TAU_I] if (var["written_tau_i"] or var["tau_i"]) else []
        return taus + ([TAU_D] if var["tau_m"] else [])

    def _dims(self, var: dict) -> tuple[str, ...]:
        if var["levels"] == "pressure":
            return ("time", "pressure_level", "cells")
        if var["levels"] == "soil":
            return ("time", "soil_layer", "cells")
        return ("time", "cells")

    def variables(self) -> dict[str, dict[str, Any]]:
        """``{name: {"dims", "taus", "attrs"}}`` of the variables converted."""
        out = {}
        for name in self.names:
            var = self.table[name]
            attrs = {
                "long_name": var["long_name"],
                "units": var["units"],
                "resampling:method": var["method"],
                "source": "ERA5 "
                + ", ".join(
                    f"{s['short_name']} ({s['param']}, {s['type']})"
                    for s in var["sources"]
                ),
            }
            if var["note"]:
                attrs["comment"] = var["note"]
            if any(s["type"] == "fc" for s in var["sources"]):
                attrs["cell_methods"] = (
                    "time: mean (interval: 1 hour, ending at the time stamp)"
                )
            out[name] = {
                "dims": self._dims(var),
                "taus": self._taus(var),
                "attrs": attrs,
            }
        return out

    def coordinates(self) -> dict[str, np.ndarray]:
        return {
            "pressure_level": np.array(self.pressure_levels, dtype=np.float64),
            "soil_layer": np.array(hk.ERA5_SOIL_LAYERS, dtype=np.float64),
        }

    # ── requests and files ──────────────────────────────────────────────────
    def _params(self, levtype: str, type: str, repr: str) -> list[str]:
        sub = {n: self.table[n] for n in self.names}
        return hk.source_parameters(sub).get((levtype, type, repr), [])

    def requests(self) -> dict[str, dict[str, str]]:
        """The MARS (or CDS ``reanalysis-era5-complete``) request of each GRIB
        file of the day. Only requests with parameters are listed."""
        day = f"{self.day:%Y-%m-%d}"
        common = {"class": "ea", "expver": "1", "stream": "oper"}
        times = "/".join(f"{h:02d}:00:00" for h in range(24))
        levels = "/".join(str(p) for p in self.pressure_levels)
        out: dict[str, dict[str, str]] = {}
        if params := self._params("sfc", "an", "gg"):
            out["sfc_an"] = {
                **common, "type": "an", "levtype": "sfc", "date": day,
                "time": times, "step": "0", "param": "/".join(params),
                "grid": self.grid,
            }  # fmt: skip
        if params := self._params("sfc", "fc", "gg"):
            for request in forecast_requests(self.forecast_hours):
                out[f"sfc_fc_{request['time'][:2]}"] = {
                    **common, "type": "fc", "levtype": "sfc", **request,
                    "param": "/".join(params), "grid": self.grid,
                }  # fmt: skip
        if params := self._params("pl", "an", "gg"):
            out["pl_an_gg"] = {
                **common, "type": "an", "levtype": "pl", "levelist": levels,
                "date": day, "time": times, "step": "0",
                "param": "/".join(params), "grid": self.grid,
            }  # fmt: skip
        if params := self._params("pl", "an", "sh"):
            # no grid: the archived spherical harmonic coefficients
            out["pl_an_sh"] = {
                **common, "type": "an", "levtype": "pl", "levelist": levels,
                "date": day, "time": times, "step": "0",
                "param": "/".join(params),
            }  # fmt: skip
        return out

    def grib_paths(self) -> dict[str, Path]:
        """One file per request, named by the day and a digest of the request,
        so that a file of another request is never reused."""
        out = {}
        for name, request in self.requests().items():
            digest = hashlib.sha1(
                json.dumps(request, sort_keys=True).encode()
            ).hexdigest()[:8]
            out[name] = self.local_dir / f"era5_{self.day:%Y%m%d}_{name}_{digest}.grib"
        return out

    def download(self, force: bool = False) -> dict[str, Path]:
        """Fetch the missing GRIB files (``access``); return their paths."""
        paths = self.grib_paths()
        requests = self.requests()
        fetcher = _era5.ERA5Converter(
            date=f"{self.day:%Y-%m-%d}", enda_variables={}, access=self.access
        )
        self.local_dir.mkdir(parents=True, exist_ok=True)
        for name, path in paths.items():
            if path.exists() and not force:
                self.access_used[name] = "local"
                continue
            self.access_used[name] = fetcher._fetch(requests[name], path)
        self.check()
        return paths

    def _expected(self) -> dict[str, set[tuple[int, int, datetime]]]:
        """The messages each file must hold: ``{file: {(paramId, level,
        validity)}}``."""
        expected: dict[str, set] = {}
        for name in self.names:
            var = self.table[name]
            for src in var["sources"]:
                levels = self.pressure_levels if src["levtype"] == "pl" else [0]
                times = self.forecast_hours if src["type"] == "fc" else self.hours
                for valid in times:
                    file = self._file_of(src, valid)
                    for level in levels:
                        expected.setdefault(file, set()).add(
                            (_param_id(src["param"]), level, valid)
                        )
        return expected

    def check(self) -> None:
        """Raise ``ValueError`` if a requested field is not in its file.

        MARS leaves out a parameter it does not serve (ERA5 snow cover, for
        example) without an error: the request succeeds and the field is
        missing, which would otherwise surface hours later or not at all.
        """
        problems = []
        for file, keys in self._expected().items():
            missing = keys - set(self._index(file).offsets)
            if missing:
                params = sorted({k[0] for k in missing})
                problems.append(
                    f"{self.grib_paths()[file].name}: {len(missing)} fields "
                    f"missing, paramId {params}"
                )
        if problems:
            raise ValueError("GRIB incomplete: " + "; ".join(problems))

    def provenance(self) -> dict[str, Any]:
        """Requests, how each file was obtained, and the method settings."""
        return {
            "source_dataset": CDS_DATASET,
            "source_requests": self.requests(),
            "source_access": dict(self.access_used),
            "source_latitude": hk.ERA5_LATITUDE,
            "lmax": self.lmax,
            "psf": {
                "threshold": self.psf_threshold,
                "lam": PSF_LAM,
                "lam_retry": PSF_LAM_RETRY,
            },
            "ecmwf_condon_shortley": ECMWF_CONDON_SHORTLEY,
            "mean_before_resampling": self.mean_before_resampling,
            "forecast_fields": self.forecast_fields,
            "wind_from": self.wind_from,
            "vector_method": self.vector_method,
        }

    def _index(self, name: str) -> _GribIndex:
        if name not in self._indexes:
            path = self.grib_paths()[name]
            if not path.exists():
                raise FileNotFoundError(f"{path} missing: call download() first")
            self._indexes[name] = _GribIndex(path)
        return self._indexes[name]

    # ── source fields ───────────────────────────────────────────────────────
    def _file_of(self, src: dict, valid: datetime) -> str:
        if src["levtype"] == "pl":
            return "pl_an_sh" if src["repr"] == "sh" else "pl_an_gg"
        if src["type"] == "an":
            return "sfc_an"
        base, _ = _era5.forecast_base(valid)
        return f"sfc_fc_{base.hour:02d}"

    def _read(self, src: dict, valid: datetime, level: int) -> np.ndarray:
        file = self._file_of(src, valid)
        lev = level if src["levtype"] == "pl" else 0
        index = self._index(file)
        key = (_param_id(src["param"]), lev, valid)
        values = index.read(key)
        if src.get("accumulated"):
            start, end = index.steps[key]
            if end - start > 1:
                # accumulated from the start of the forecast: take the hour
                previous = (key[0], lev, valid - timedelta(hours=1))
                if previous not in index.offsets:
                    raise ValueError(
                        f"{index.path.name}: {key} accumulates over "
                        f"{start}-{end} h and step {end - 1} is missing"
                    )
                values = values - index.read(previous)
        return values * src.get("scale", 1.0)

    def lonlat(self) -> np.ndarray:
        """``(2, N)`` longitudes and (geodetic) latitudes of the grid points."""
        if self._lonlat is None:
            for name in ("sfc_an", "pl_an_gg", "sfc_fc_06", "sfc_fc_18"):
                if name in self.grib_paths():
                    index = self._index(name)
                    self._lonlat = index.read(next(iter(index.offsets)), "lonlat")
                    break
            else:
                raise ValueError("no grid-point source in the requests")
        return self._lonlat

    def _gauss_area(self) -> np.ndarray:
        """Gauss-Legendre weight of each point (sr), for the PSF area."""
        from healpix_analyse.alm_latlon import build_rings_from_latlon, compute_weights

        lon, lat = self.lonlat()
        theta, phis, counts, order = build_rings_from_latlon(
            lat, lon, convention="geographic_deg"
        )
        w = compute_weights(theta, phis, counts, quadrature="gauss_legendre")
        area = np.empty_like(w)
        area[order] = w
        return area

    def _source_values(
        self, name: str, valid: datetime, level_index: int | None
    ) -> np.ndarray:
        """The value of variable ``name`` on the source grid (or its a_lm for a
        spectral source without formula) at ``valid``."""
        var = self.table[name]
        level = self.pressure_levels[level_index] if var["levels"] == "pressure" else 0
        sources = var["sources"]
        if var["levels"] == "soil":
            sources = (sources[level_index],)
            return self._read(sources[0], valid, 0)
        if var["formula"] is None:
            return self._read(sources[0], valid, level)
        fields = {s["name"]: self._read(s, valid, level) for s in sources}
        p = 100.0 * level if var["levels"] == "pressure" else None
        return np.asarray(evaluate(var["formula"], fields, p=p), dtype=np.float64)

    # ── resampling ──────────────────────────────────────────────────────────
    def _plan(self, which: str):
        if which not in self._plans:
            RingSHT = _ring_sht()
            if which == "grid":
                lon, lat = self.lonlat()
                self._plans[which] = RingSHT.from_latlon(
                    lat, lon, self.lmax, quadrature="gauss_legendre"
                )
            else:
                self._plans[which] = RingSHT.healpix(
                    self.level, self.lmax, ellipsoid="WGS84", nest=True
                )
        return self._plans[which]

    def _psf_plan(self):
        from healpix_resample import PSFResampler

        if "psf" not in self._plans:
            lon, lat = self.lonlat()
            self._plans["psf"] = PSFResampler(
                lon_deg=lon,
                lat_deg=lat,
                level=self.level,
                threshold=self.psf_threshold,
                ellipsoid="WGS84",
                area=self._gauss_area(),
                verbose=False,
            )
        return self._plans["psf"]

    def _psf(self, values: np.ndarray, var: dict) -> tuple[np.ndarray, dict]:
        plan = self._psf_plan()
        res, retry = _fit_with_retry(
            lambda lam: plan.resample(
                values,
                lam=lam,
                clip=var["clip"],
                conservative=PSF_CONSERVATIVE[var["method"]],
                return_info=True,
            )
        )
        out = np.full((values.shape[0], self.n_cells), np.nan, dtype=np.float32)
        out[:, np.asarray(res.cell_ids)] = np.asarray(res.cell_data, dtype=np.float32)

        def as_list(x):
            return None if x is None else np.asarray(x).tolist()

        diag = {
            "cg_niters": as_list(res.cg_niters),
            "cg_residual_norms": as_list(res.cg_residual_norms),
            "n_clipped_low": as_list(res.n_clipped_low),
            "n_clipped_high": as_list(res.n_clipped_high),
            **retry,
        }
        return out, diag

    def _sht(self, values: np.ndarray, spectral: bool) -> np.ndarray:
        import torch

        if spectral:
            alm = torch.as_tensor(np.stack([ecmwf_to_alm(v) for v in values]))
            alm = _truncate(alm, self.lmax)
        else:
            alm = _analyse(self._plan("grid"), torch.as_tensor(values))
        return self._plan("healpix").alm2map(alm).numpy().astype(np.float32)

    def _resample(
        self, name: str, values: np.ndarray
    ) -> tuple[np.ndarray, dict[str, Any]]:
        var = self.table[name]
        if var["method"] == "sht":
            spectral = var["formula"] is None and var["sources"][0]["repr"] == "sh"
            return self._sht(values, spectral), {}
        return self._psf(values, var)

    def _vector(
        self, name: str, tau: str, level_index: int | None
    ) -> tuple[np.ndarray, dict]:
        var = self.table[name]
        pair, component = var["vector"]
        key = (pair, tau, level_index)
        if key not in self._vector_cache:
            times = self._times(name, tau)
            u_name, v_name = hk.vector_pairs(self.table)[pair]
            method = self._vector_method(var)
            diag: dict = {}
            if method == "psf_vector":
                u_map, v_map, diag = self._psf_vector(
                    u_name, v_name, times, tau, level_index
                )
            else:
                map2alm_spin, alm2map_spin, curl_div_to_eb = _spin1_api()
                if var["vector_source"] == "vo_d":
                    level = self.pressure_levels[level_index]
                    vo_src, d_src = var["sources"]
                    alm_vo = np.stack(
                        [ecmwf_to_alm(self._read(vo_src, t, level)) for t in times]
                    )
                    alm_d = np.stack(
                        [ecmwf_to_alm(self._read(d_src, t, level)) for t in times]
                    )
                    import torch

                    alm_vo = _truncate(torch.as_tensor(alm_vo), self.lmax)
                    alm_d = _truncate(torch.as_tensor(alm_d), self.lmax)
                    alm_e, alm_b = curl_div_to_eb(alm_vo, alm_d, IFS_RADIUS)
                else:
                    u = np.stack(
                        [self._source_values(u_name, t, level_index) for t in times]
                    )
                    v = np.stack(
                        [self._source_values(v_name, t, level_index) for t in times]
                    )
                    alm_e, alm_b = map2alm_spin(self._plan("grid"), u, v)
                alm_e, alm_b = _mean_if(tau, alm_e), _mean_if(tau, alm_b)
                u_map, v_map = alm2map_spin(self._plan("healpix"), alm_e, alm_b)
            self._vector_cache[key] = {
                "u": np.asarray(u_map, dtype=np.float32),
                "v": np.asarray(v_map, dtype=np.float32),
                "diag": diag,
            }
        maps = self._vector_cache[key]
        out = maps.pop(component)
        diag = maps["diag"]
        if set(maps) == {"diag"}:
            del self._vector_cache[key]
        return out, diag

    def _vector_method(self, var: dict) -> str:
        """``sht_spin1`` or ``psf_vector`` for this vector variable."""
        if self.vector_method != "auto":
            method = self.vector_method
        else:
            try:
                _spin1_api()
                method = "sht_spin1"
            except NotImplementedError:
                method = "psf_vector" if _has_vector_psf() else "sht_spin1"
        if method == "psf_vector" and var["vector_source"] is not None:
            raise NotImplementedError(
                "psf_vector needs u and v on the grid: use wind_from='grid'"
            )
        if method == "psf_vector" and not _has_vector_psf():
            raise NotImplementedError(
                "psf_vector needs PSFResampler.resample_vector (healpix-resample #150)"
            )
        return method

    def _psf_vector(self, u_name, v_name, times, tau, level_index):
        """Vector PSF fit of (u, v) on the grid; daily mean as for scalars."""
        u = np.stack([self._source_values(u_name, t, level_index) for t in times])
        v = np.stack([self._source_values(v_name, t, level_index) for t in times])
        if tau == TAU_D and self.mean_before_resampling:
            u, v = np.nanmean(u, 0, keepdims=True), np.nanmean(v, 0, keepdims=True)
        plan = self._psf_plan()
        res, retry = _fit_with_retry(lambda lam: plan.resample_vector(u, v, lam=lam))
        maps = []
        for comp in (res.u, res.v):
            out = np.full((u.shape[0], self.n_cells), np.nan, dtype=np.float32)
            out[:, np.asarray(res.cell_ids)] = np.asarray(comp, dtype=np.float32)
            if tau == TAU_D and not self.mean_before_resampling:
                out = np.nanmean(out, 0, keepdims=True)
            maps.append(out)
        diag = {
            "cg_niters": (
                None if res.cg_niters is None else np.asarray(res.cg_niters).tolist()
            ),
            "n_speed_above_input": np.asarray(res.n_speed_above_input).tolist(),
            **retry,
        }
        return maps[0], maps[1], diag

    def _times(self, name: str, tau: str) -> list[datetime]:
        """The stamps read for a variable at a time scale: 00 to 23 UTC, but 01
        to 24 for the daily mean of a forecast field. Such a value is the mean
        over the hour that ends at its stamp, so the day is 00 to 24 UTC (#186).
        """
        forecast = any(s["type"] == "fc" for s in self.table[name]["sources"])
        if tau == TAU_D and forecast:
            return self.forecast_hours[1:]
        return self.hours

    # ── the public entry point ──────────────────────────────────────────────
    def field(
        self, name: str, tau: str, level_index: int | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """``(values, diagnostics)`` of one variable at one time scale.

        ``values`` is float32 ``(n_time, 12 * 4**level)`` in nested order: 24
        hours for ``PT1H``, one daily mean for ``P1D``. NaN where the variable
        is masked. ``level_index`` picks the pressure level or soil layer.
        """
        if name not in self.names:
            raise KeyError(f"{name} is not converted here")
        var = self.table[name]
        if tau not in self._taus(var):
            raise ValueError(f"{name} is not written at {tau}")
        n_levels = {"pressure": len(self.pressure_levels), "soil": len(var["sources"])}
        if var["levels"] in n_levels:
            if level_index is None or not 0 <= level_index < n_levels[var["levels"]]:
                raise ValueError(
                    f"{name}: level_index in [0, {n_levels[var['levels']]})"
                )
        elif level_index is not None:
            raise ValueError(f"{name} has no level")

        if var["method"] == "sht_spin1":
            return self._vector(name, tau, level_index)
        values = np.stack(
            [self._source_values(name, t, level_index) for t in self._times(name, tau)]
        )
        if tau == TAU_D and self.mean_before_resampling:
            values = np.nanmean(values, axis=0, keepdims=True)
        out, diag = self._resample(name, values)
        if tau == TAU_D and not self.mean_before_resampling:
            out = np.nanmean(out, axis=0, keepdims=True).astype(np.float32)
        return out, diag


def _truncate(alm, lmax: int):
    """The coefficients up to ``lmax`` of an m-major triangular set."""
    import torch

    n = alm.shape[-1]
    src_lmax = int(round((np.sqrt(8 * n + 1) - 3) / 2))
    if src_lmax == lmax:
        return alm
    if src_lmax < lmax:
        raise ValueError(f"coefficients stop at {src_lmax}, below lmax {lmax}")
    keep = []
    start = 0
    for m in range(src_lmax + 1):
        if m <= lmax:
            keep.append(torch.arange(start, start + lmax - m + 1))
        start += src_lmax - m + 1
    return alm[..., torch.cat(keep)]


def _mean_if(tau: str, alm):
    return alm.mean(axis=0, keepdims=True) if tau == TAU_D else alm
