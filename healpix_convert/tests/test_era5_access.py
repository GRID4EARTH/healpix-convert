"""How ERA5Converter fetches its GRIB files: CDS, MARS, or MARS then CDS."""

import sys
import types

import pytest

from healpix_convert.converters import era5
from healpix_convert.converters.era5 import OPER_GROUP, ERA5Converter

KW = dict(date="2026-08-12", enda_variables={})


class _Recorder:
    def __init__(self, fail=False):
        self.calls = []
        self.fail = fail


@pytest.fixture
def clients(monkeypatch):
    """Fake cdsapi and MARS clients that write a file at the target."""
    cds, mars = _Recorder(), _Recorder()

    class Client:
        def __init__(self, url):
            pass

        def retrieve(self, dataset, request, target):
            cds.calls.append((dataset, request))
            open(target, "wb").write(b"GRIB")

    class Service:
        def execute(self, request, target):
            mars.calls.append(request)
            open(target, "wb").write(b"GR")  # partial
            if mars.fail:
                raise RuntimeError("no MARS access for class ea")
            open(target, "wb").write(b"GRIB")

    monkeypatch.setitem(sys.modules, "cdsapi", types.SimpleNamespace(Client=Client))
    monkeypatch.setitem(sys.modules, "ecmwfapi", types.SimpleNamespace())
    monkeypatch.setattr(era5, "_mars_service", Service)
    return cds, mars


def _download(tmp_path, **kwargs):
    converter = ERA5Converter(local_dir=tmp_path, **KW, **kwargs)
    converter.download()
    return converter


def test_default_is_the_cds(tmp_path, clients, monkeypatch) -> None:
    monkeypatch.setattr(era5, "_mars_key_present", lambda: True)
    cds, mars = clients
    converter = _download(tmp_path)
    assert len(cds.calls) == 1 and not mars.calls
    assert converter.access_used == {OPER_GROUP: "cds"}


def test_auto_uses_mars_with_a_key(tmp_path, clients, monkeypatch) -> None:
    monkeypatch.setattr(era5, "_mars_key_present", lambda: True)
    cds, mars = clients
    converter = _download(tmp_path, access="auto")
    assert not cds.calls and mars.calls == [converter.requests()[OPER_GROUP]]
    assert converter.access_used == {OPER_GROUP: "mars"}


def test_auto_without_a_key_uses_the_cds(tmp_path, clients, monkeypatch) -> None:
    monkeypatch.setattr(era5, "_mars_key_present", lambda: False)
    cds, mars = clients
    converter = _download(tmp_path, access="auto")
    assert len(cds.calls) == 1 and not mars.calls
    assert converter.access_used == {OPER_GROUP: "cds"}


def test_auto_falls_back_when_mars_fails(tmp_path, clients, monkeypatch) -> None:
    monkeypatch.setattr(era5, "_mars_key_present", lambda: True)
    cds, mars = clients
    mars.fail = True
    converter = _download(tmp_path, access="auto")
    assert len(mars.calls) == 1 and len(cds.calls) == 1
    assert cds.calls[0][1] == mars.calls[0]  # the same request
    assert converter.access_used == {OPER_GROUP: "cds"}
    path = converter.grib_paths()[OPER_GROUP]
    assert path.read_bytes() == b"GRIB"  # the CDS file, not the partial one


def test_mars_failure_raises_when_mars_is_asked(tmp_path, clients) -> None:
    _, mars = clients
    mars.fail = True
    with pytest.raises(RuntimeError, match="no MARS access"):
        _download(tmp_path, access="mars")


def test_cached_file_is_local(tmp_path, clients) -> None:
    cds, mars = clients
    converter = ERA5Converter(local_dir=tmp_path, **KW)
    converter.grib_paths()[OPER_GROUP].write_bytes(b"GRIB")
    converter.download()
    assert not cds.calls and not mars.calls
    assert converter.access_used == {OPER_GROUP: "local"}


def test_key_presence(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("ECMWF_API_KEY", raising=False)
    monkeypatch.setenv("ECMWF_API_RC_FILE", str(tmp_path / "rc"))
    assert not era5._mars_key_present()
    (tmp_path / "rc").write_text("{}")
    assert era5._mars_key_present()
    monkeypatch.setenv("ECMWF_API_RC_FILE", str(tmp_path / "none"))
    monkeypatch.setenv("ECMWF_API_KEY", "x")
    assert era5._mars_key_present()


def test_access_checked() -> None:
    with pytest.raises(ValueError, match="access must be"):
        ERA5Converter(date="2026-08-12", access="ftp")
