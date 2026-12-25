"""
Validation of one real day of the HK27 ERA5 source (issue #161).

Converts one day with :class:`~healpix_convert.converters.era5_hk27.ERA5HK27Source`
into memory, runs the checks below and writes ``report.json`` and
``report.md`` to a local folder. Nothing is written to a bucket.

Checks
------
- spectral sign: temperature archived as coefficients and on the grid; the
  convention that reproduces the grid field (``ECMWF_CONDON_SHORTLEY``);
- conservation: global integral before and after, for ``psf_conservative``;
- bounds: values outside the bounds of the table, cells held at a bound;
- masks: NaN fraction before and after;
- daily mean: mean before resampling vs mean of the hourly maps;
- cost: wall time per variable, peak resident memory.

Usage::

    python -m healpix_convert.converters.era5_hk27_validate \\
        --date 2024-09-03 --grib-dir grib --out report

``download()`` needs a CDS (or MARS) account configured outside this code
when the GRIB files are not already in ``--grib-dir``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from healpix_convert.converters import era5_hk27 as src_module
from healpix_convert.settings import era5_hk27 as hk


# ── checks on arrays ───────────────────────────────────────────────────────────
def healpix_integral(values: np.ndarray) -> np.ndarray:
    """∫ f dΩ per row of HEALPix maps (equal-area cells), NaN as 0."""
    n_cells = values.shape[-1]
    return np.nansum(values, axis=-1) * 4 * np.pi / n_cells


def source_integral(values: np.ndarray, area: np.ndarray) -> np.ndarray:
    """∫ f dΩ per row of source fields with the quadrature ``area`` (sr)."""
    return np.nansum(values * area, axis=-1)


def relative_difference(a: np.ndarray, b: np.ndarray) -> float:
    """Largest ``|a - b| / max(|a|, tiny)`` over the rows."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    scale = np.maximum(np.abs(a), np.finfo(float).tiny)
    return float(np.max(np.abs(a - b) / scale))


def bounds_report(values: np.ndarray, clip) -> dict[str, int]:
    """Cells below / above the bounds (beyond float32 rounding) and NaN."""
    lo, hi = clip if clip is not None else (None, None)
    finite = values[np.isfinite(values)]
    tol = 1e-6 * max(1.0, float(np.max(np.abs(finite)))) if finite.size else 0.0
    return {
        "below": int(np.sum(finite < lo - tol)) if lo is not None else 0,
        "above": int(np.sum(finite > hi + tol)) if hi is not None else 0,
        "nan": int(values.size - finite.size),
    }


def spectral_sign(coefficients: np.ndarray, grid_values: np.ndarray, plan) -> dict:
    """RMS difference between the synthesis of ECMWF ``coefficients`` at the
    grid points of ``plan`` and the archived ``grid_values``, with and without
    the ``(-1)^m`` factor; the smaller one gives the convention."""
    import torch

    rms = {}
    saved = src_module.ECMWF_CONDON_SHORTLEY
    try:
        for flag in (True, False):
            src_module.ECMWF_CONDON_SHORTLEY = flag
            alm = src_module.ecmwf_to_alm(coefficients)
            alm = src_module._truncate(torch.as_tensor(alm)[None], plan.lmax)
            synth = np.asarray(plan.alm2map(alm))[0]
            rms[flag] = float(np.sqrt(np.mean((synth - grid_values) ** 2)))
    finally:
        src_module.ECMWF_CONDON_SHORTLEY = saved
    return {
        "rms_with_sign": rms[True],
        "rms_without_sign": rms[False],
        "condon_shortley": rms[True] < rms[False],
    }


def _peak_memory_mb() -> float | None:
    try:
        import psutil

        info = psutil.Process().memory_info()
        return getattr(info, "peak_wset", info.rss) / 2**20
    except ImportError:
        return None


# ── the run ────────────────────────────────────────────────────────────────────
def validate_day(
    source: src_module.ERA5HK27Source, sign_level: int = 500
) -> dict[str, Any]:
    """Run every check on ``source`` (files downloaded or present)."""
    source.download()
    report: dict[str, Any] = {
        "date": f"{source.day:%Y-%m-%d}",
        "level": source.level,
        "provenance": source.provenance(),
        "variables": {},
    }
    area = None
    for name in source.names:
        var = source.table[name]
        n_levels = {
            "pressure": len(source.pressure_levels),
            "soil": len(var["sources"]),
        }.get(var["levels"])
        level_indices = [None] if n_levels is None else [0, n_levels - 1]
        for level_index in level_indices:
            key = name if level_index is None else f"{name}[{level_index}]"
            entry: dict[str, Any] = {"method": var["method"]}
            start = time.perf_counter()
            try:
                hourly, diag = source.field(name, "PT1H", level_index)
            except NotImplementedError as exc:
                entry["skipped"] = str(exc)
                report["variables"][key] = entry
                continue
            entry["seconds"] = round(time.perf_counter() - start, 3)
            entry["bounds"] = bounds_report(hourly, var["clip"])
            entry["nan_fraction"] = float(np.mean(np.isnan(hourly)))
            if diag.get("n_clipped_low") is not None:
                entry["held_at_bounds"] = int(
                    np.sum(diag["n_clipped_low"]) + np.sum(diag["n_clipped_high"])
                )
            if var["method"] == "psf_conservative" and level_index is None:
                if area is None:
                    area = source._gauss_area()
                before = np.stack(
                    [source._source_values(name, t, None) for t in source.hours]
                )
                entry["conservation_rel"] = relative_difference(
                    source_integral(before, area), healpix_integral(hourly)
                )
            # a forecast field: its day is 01 to 24 UTC, not the 24 hourly maps
            if var["tau_m"] and source._times(name, "P1D") == source.hours:
                daily, _ = source.field(name, "P1D", level_index)
                entry["daily_vs_hourly_mean_max"] = float(
                    np.nanmax(np.abs(daily[0] - np.nanmean(hourly, axis=0)))
                )
            report["variables"][key] = entry
    report["spectral_sign"] = _sign_check(source, sign_level)
    report["peak_memory_mb"] = _peak_memory_mb()
    return report


def _sign_check(source, level: int) -> dict | str:
    """Temperature at ``level`` hPa: coefficients vs grid."""
    if level not in source.pressure_levels:
        return f"{level} hPa not converted"
    files = source.grib_paths()
    if "pl_an_sh" not in files or "pl_an_gg" not in files:
        return "needs temperature both as coefficients and on the grid"
    valid = source.hours[0]
    try:
        coefficients = source._index("pl_an_sh").read((130, level, valid))
        grid = source._index("pl_an_gg").read((130, level, valid))
    except KeyError as exc:
        return f"not checked: {exc}"
    return spectral_sign(coefficients, grid, source._plan("grid"))


def write_report(report: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=1, default=str))
    lines = [
        f"# ERA5 HK27 validation, {report['date']}, level {report['level']}",
        "",
        f"Spectral sign: {report['spectral_sign']}",
        f"Peak memory (MB): {report['peak_memory_mb']}",
        "",
        "| variable | method | s | below | above | NaN % | conservation | daily diff |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for key, e in report["variables"].items():
        if "skipped" in e:
            lines.append(f"| {key} | {e['method']} | skipped: {e['skipped']} ||||||")
            continue
        b = e["bounds"]
        lines.append(
            f"| {key} | {e['method']} | {e['seconds']} | {b['below']} | {b['above']} "
            f"| {100 * e['nan_fraction']:.1f} | {e.get('conservation_rel', '')} "
            f"| {e.get('daily_vs_hourly_mean_max', '')} |"
        )
    (out / "report.md").write_text("\n".join(lines) + "\n")


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--date", default="2024-09-03")
    parser.add_argument("--grib-dir", type=Path, default=Path("grib"))
    parser.add_argument("--out", type=Path, default=Path("report"))
    parser.add_argument("--level", type=int, default=hk.HK27_REFINEMENT_LEVEL)
    parser.add_argument("--variables", nargs="*", default=None)
    parser.add_argument("--access", default="cds")
    parser.add_argument("--forecast-fields", default=hk.ERA5_FORECAST_FIELDS)
    parser.add_argument("--wind-from", default="vo_d")
    args = parser.parse_args(argv)
    source = src_module.ERA5HK27Source(
        args.date,
        level=args.level,
        variables=args.variables,
        local_dir=args.grib_dir,
        access=args.access,
        forecast_fields=args.forecast_fields,
        wind_from=args.wind_from,
    )
    report = validate_day(source)
    write_report(report, args.out)
    return report


if __name__ == "__main__":
    main()
