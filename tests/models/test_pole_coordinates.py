"""Final pole coordinates and the additive gravity correction."""

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.referencing import Epoch, Interval

from gmeterpy import models
from gmeterpy.models._iers import installed_orientation
from gmeterpy.models.polar_motion import get_polar_motion, polar_motion_correction
from gmeterpy.models.tides import solid_earth_tide


def test_final_coordinates_and_tides_share_the_source(monkeypatch):
    def unexpected_download(*args, **kwargs):
        pytest.fail("The final model must not open an automatic IERS table")

    monkeypatch.setattr("socket.create_connection", unexpected_download)
    times = Epoch.from_iso(
        ["2017-01-01T12:00:00", "2016-12-31T23:59:59", "2017-01-01T12:00:00"],
        scale="utc",
    )
    # Frozen independent IERS B interpolation from Astropy, in arcseconds.
    reference = (
        [0.0804435, 0.08054902062476128, 0.0804435],
        [0.263354, 0.26312799932871145, 0.263354],
    )

    xp, yp, labels = get_polar_motion(times, return_status=True)
    tide = solid_earth_tide(times, 45 * u.deg, 12 * u.deg, 100 * u.m)

    assert labels == ["IERS_B"] * 3
    for angle, expected in zip((xp, yp), reference, strict=True):
        assert angle.quantity.units == u.arcsec
        np.testing.assert_allclose(
            angle.quantity.magnitude,
            expected,
            atol=1e-12,
            rtol=0,
        )
        assert angle.metadata["earth_orientation"] == tide.metadata["earth_orientation"]
        assert (
            angle.metadata["inputs_sha256"]["iers_b"]
            == tide.metadata["inputs_sha256"]["iers_b"]
        )

    assert not tide.metadata["pole"]


def test_julian_dates_and_midpoint():
    midnight = 2459001.5  # UTC Julian date on 1 June 2020
    xp, yp = get_polar_motion(midnight)
    grids = get_polar_motion(midnight + np.array([[0, 0.5], [1, 0.5]]))

    for angle, grid in zip((xp, yp), grids, strict=True):
        assert angle.quantity.ndim == 0 and angle.quantity == grid.quantity[0, 0]
        grid = grid.quantity
        assert grid.shape == (2, 2)
        assert grid[0, 1] == grid[1, 1] == (grid[0, 0] + grid[1, 0]) / 2


def test_pole_coverage():
    table = installed_orientation(
        Epoch.from_iso("2020-06-01", scale="utc"), "final", component="pole"
    )
    first = Epoch.from_datetime64(table.days[0], scale="utc")
    last = Epoch.from_datetime64(table.days[-1], scale="utc")

    assert get_polar_motion(first)[0].quantity == table.x[0] * u.arcsec
    assert get_polar_motion(last + Interval(-1))[1].quantity.ndim == 0
    for outside in (
        first + Interval(-1_000_000_000),
        last,
        last + Interval(86_400_000_000_000),
    ):
        with pytest.raises(ValueError, match="IERS B"):
            get_polar_motion(outside, return_status=True)


@pytest.mark.parametrize(
    "time",
    [
        Epoch.from_iso("2020-01-01", scale="tt"),
        Epoch([], scale="utc"),
    ],
)
def test_invalid_time(time):
    with pytest.raises(ValueError, match="UTC"):
        get_polar_motion(time)


def test_masked_julian_date():
    with pytest.raises(ValueError):
        get_polar_motion(np.ma.array([2459000.0], mask=[True]))


def test_model_export_and_correction_sign():
    assert models.polar_motion_correction is polar_motion_correction
    angles = [1, 0] * u.arcsec, [0, 1] * u.arcsec

    result = polar_motion_correction(*angles, 45 * u.deg, [0, 90] * u.deg)

    assert result.units == u.uGal
    assert result[0] < 0 * u.uGal
    assert result[1] == -result[0]
