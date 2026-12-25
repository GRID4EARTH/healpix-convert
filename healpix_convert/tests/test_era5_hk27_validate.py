"""Checks of the one-day validation (issue #161), on synthetic data."""

from __future__ import annotations

import json

import numpy as np
import pytest

pytest.importorskip("eccodes")
pytest.importorskip("healpix_analyse")

from healpix_convert.converters import era5_hk27 as source_module  # noqa: E402
from healpix_convert.converters import era5_hk27_validate as val  # noqa: E402
from healpix_convert.tests.test_era5_hk27_source import (  # noqa: E402
    HAS_RING_SHT,
    _make,
)

needs_ring_sht = pytest.mark.skipif(not HAS_RING_SHT, reason="needs RingSHT")


def test_integrals_of_a_constant() -> None:
    hp = np.full((2, 12 * 4**3), 3.0)
    np.testing.assert_allclose(val.healpix_integral(hp), 12 * np.pi)
    area = np.full(100, 4 * np.pi / 100)
    np.testing.assert_allclose(val.source_integral(np.ones((1, 100)), area), 4 * np.pi)
    assert val.relative_difference([1.0, 2.0], [1.0, 2.002]) == pytest.approx(1e-3)


def test_bounds_report() -> None:
    values = np.array([[-0.1, 0.0, 0.5, 1.2, np.nan]], dtype=np.float32)
    assert val.bounds_report(values, (0.0, 1.0)) == {"below": 1, "above": 1, "nan": 1}
    assert val.bounds_report(values, None) == {"below": 0, "above": 0, "nan": 1}


@needs_ring_sht
def test_spectral_sign_found(tmp_path) -> None:
    """Coefficients written with the (-1)^m convention are recognised."""
    import torch
    from healpix_analyse import RingSHT

    src = _make(tmp_path, level=4, lmax=47)
    lon, lat = src.lonlat()
    lmax = 15
    plan = RingSHT.from_latlon(lat, lon, lmax, quadrature="gauss_legendre")
    rng = np.random.default_rng(0)
    n_alm = (lmax + 1) * (lmax + 2) // 2
    alm = rng.normal(size=n_alm) + 1j * rng.normal(size=n_alm)
    alm[: lmax + 1] = alm[: lmax + 1].real  # m = 0 terms are real
    grid = np.asarray(plan.alm2map(torch.as_tensor(alm)[None]))[0]
    m = np.concatenate([np.full(lmax - mm + 1, mm) for mm in range(lmax + 1)])
    x = alm * (-1.0) ** m / np.sqrt(4 * np.pi)
    coefficients = np.empty(2 * n_alm)
    coefficients[0::2], coefficients[1::2] = x.real, x.imag
    result = val.spectral_sign(coefficients, grid, plan)
    assert result["condon_shortley"]
    assert result["rms_with_sign"] < 1e-8 * result["rms_without_sign"]


@needs_ring_sht
def test_validate_day_writes_a_report(tmp_path) -> None:
    src = _make(tmp_path, level=4, lmax=47)
    report = val.validate_day(src)
    val.write_report(report, tmp_path / "report")
    variables = report["variables"]
    assert variables["pr"]["conservation_rel"] < 1e-4
    assert variables["hus[0]"]["bounds"]["below"] == 0
    assert variables["tas"]["daily_vs_hourly_mean_max"] < 1e-3
    try:  # wind: converted with the vector code, skipped (and said) without
        source_module._spin1_api()
        has_vectors = True
    except NotImplementedError:
        has_vectors = source_module._has_vector_psf()
    assert ("skipped" in variables["uas"]) != has_vectors
    assert report["spectral_sign"].startswith("not checked")
    saved = json.loads((tmp_path / "report" / "report.json").read_text())
    assert saved["date"] == report["date"]
    assert (
        "| pr | psf_conservative |" in (tmp_path / "report" / "report.md").read_text()
    )
