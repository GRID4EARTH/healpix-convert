"""Validity time of an ERA5 hourly mean rate to its short forecast."""

from datetime import UTC, datetime, timedelta

import pytest

from healpix_convert.converters.era5 import forecast_base, forecast_requests


def _t(day: int, hour: int) -> datetime:
    return datetime(2026, 8, day, hour, tzinfo=UTC)


@pytest.mark.parametrize(
    "valid, base, step",
    [
        (_t(12, 0), _t(11, 18), 6),
        (_t(12, 6), _t(11, 18), 12),
        (_t(12, 7), _t(12, 6), 1),
        (_t(12, 18), _t(12, 6), 12),
        (_t(12, 19), _t(12, 18), 1),
        (_t(12, 23), _t(12, 18), 5),
        (
            datetime(2026, 1, 1, 3, tzinfo=UTC),
            datetime(2025, 12, 31, 18, tzinfo=UTC),
            9,
        ),
    ],
)
def test_forecast_base(valid, base, step) -> None:
    assert forecast_base(valid) == (base, step)


def test_every_hour_of_a_day_has_one_field() -> None:
    hours = [_t(12, 0) + timedelta(hours=h) for h in range(24)]
    fields = {forecast_base(t) for t in hours}
    assert len(fields) == 24  # no two hours from the same field
    for base, step in fields:
        assert base.hour in (6, 18) and 1 <= step <= 12
        assert base + timedelta(hours=step) in hours


def test_not_on_the_hour() -> None:
    with pytest.raises(ValueError, match="on the hour"):
        forecast_base(_t(12, 3) + timedelta(minutes=30))


def test_forecast_requests_cover_a_week() -> None:
    hours = [_t(10, 0) + timedelta(hours=h) for h in range(7 * 24)]
    requests = forecast_requests(hours)
    assert [r["time"] for r in requests] == ["06:00:00", "18:00:00"]
    morning, evening = requests
    assert morning["date"].split("/") == [f"2026-08-{d}" for d in range(10, 17)]
    assert morning["step"] == "/".join(str(s) for s in range(1, 13))
    # 00-06 UTC of the 10th come from 18 UTC of the 9th
    assert evening["date"].split("/")[0] == "2026-08-09"
    assert evening["date"].split("/")[-1] == "2026-08-16"
    # every field asked is in the requests
    asked = {
        (d, r["time"], s)
        for r in requests
        for d in r["date"].split("/")
        for s in r["step"].split("/")
    }
    for t in hours:
        base, step = forecast_base(t)
        assert (f"{base:%Y-%m-%d}", f"{base:%H}:00:00", str(step)) in asked
