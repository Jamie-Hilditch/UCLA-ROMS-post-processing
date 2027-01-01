"""Time coordinates from ocean_time."""

import numpy as np
import pytest
import xarray as xr

import ucla_roms_post_processing as urpp

ORIGIN = np.datetime64("2000-01-01")


def with_ocean_time(seconds) -> xr.Dataset:
    seconds = np.asarray(seconds, dtype=np.float64)
    return xr.Dataset(coords={"ocean_time": ("ocean_time", seconds)})


def times(seconds, **kwargs) -> np.ndarray:
    return urpp.add_time_coordinate(with_ocean_time(seconds), ORIGIN, **kwargs)[
        "time"
    ].values


def test_default_is_milliseconds():
    out = times([0.0, 3600.0])
    assert out.dtype == np.dtype("datetime64[ms]")
    np.testing.assert_array_equal(
        out, np.array(["2000-01-01T00:00", "2000-01-01T01:00"], dtype="datetime64[ms]")
    )


@pytest.mark.parametrize("units", ["s", "ms", "us", "ns"])
def test_units_set_the_dtype(units):
    out = times([0.0, 86400.0], units=units)
    assert out.dtype == np.dtype(f"datetime64[{units}]")
    assert out[1] == np.datetime64("2000-01-02", units)


def test_float_error_is_rounded_away():
    # UCLA ROMS computes ocean_time as start_time + dt * n in double precision:
    # three 1.2 s steps are stored as 3.5999999999999996 s, not 3.6 s.
    dt = 1.2
    n = np.arange(1, 100_001, dtype=np.int64)
    seconds = 0.0 + dt * n
    assert (seconds * 1000 != np.rint(seconds * 1000)).any()  # not exact in binary
    expected = ORIGIN.astype("datetime64[ms]") + (n * 1200).astype("timedelta64[ms]")
    np.testing.assert_array_equal(times(seconds), expected)


def test_rounds_rather_than_truncates():
    out = times([0.0004, 0.0006, 86399.9996, -0.0006], units="ms")
    expected = np.array(
        [
            "2000-01-01T00:00:00.000",
            "2000-01-01T00:00:00.001",
            "2000-01-02T00:00:00.000",
            "1999-12-31T23:59:59.999",
        ],
        dtype="datetime64[ms]",
    )
    np.testing.assert_array_equal(out, expected)


def test_times_before_origin():
    out = times([-86400.0, -1.5], units="ms")
    np.testing.assert_array_equal(
        out,
        np.array(["1999-12-31", "1999-12-31T23:59:58.500"], dtype="datetime64[ms]"),
    )


def test_long_runs_keep_whole_seconds():
    # a century of hourly output (sampled) stays on whole hours
    hours = np.arange(0, 100 * 365 * 24, 997, dtype=np.int64)
    out = times(3600.0 * hours)
    expected = ORIGIN.astype("datetime64[ms]") + (hours * 3_600_000).astype(
        "timedelta64[ms]"
    )
    np.testing.assert_array_equal(out, expected)


def test_nan_becomes_nat():
    out = times([0.0, np.nan, 60.0])
    assert np.isnat(out[1])
    assert out[2] == np.datetime64("2000-01-01T00:01", "ms")


def test_origin_as_string():
    ds = with_ocean_time([60.0])
    out = urpp.add_time_coordinate(ds, "2000-01-01T00:00")["time"].values
    assert out[0] == np.datetime64("2000-01-01T00:01", "ms")


def test_time_is_a_coordinate_along_ocean_time():
    ds = with_ocean_time([0.0, 60.0])
    out = urpp.add_time_coordinate(ds, ORIGIN)
    assert "time" in out.coords
    assert out["time"].dims == ("ocean_time",)


def test_invalid_units_raise():
    with pytest.raises(ValueError, match="units must be one of"):
        times([0.0], units="D")


def test_origin_finer_than_units_raises():
    ds = with_ocean_time([0.0])
    with pytest.raises(ValueError, match="not a whole number"):
        urpp.add_time_coordinate(ds, np.datetime64("2000-01-01T00:00:00.5"), "s")
