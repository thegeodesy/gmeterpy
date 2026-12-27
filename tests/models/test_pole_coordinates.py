"""Final pole coordinates and the additive gravity correction."""

import numpy as np
import pytest
from astropy import units as astro_units
from astropy.time import Time
from astropy.utils import iers
from astropy.utils.masked import Masked
from thegeodesy import u

from gmeterpy import models
from gmeterpy.models._earth_orientation import final_earth_orientation
from gmeterpy.models.polar_motion import get_polar_motion, polar_motion_correction
from gmeterpy.models.tides import solid_earth_tide


def test_final_coordinates_and_tides_share_the_source(monkeypatch):
    def unexpected_download(*args, **kwargs):
        pytest.fail("The final model must not open an automatic IERS table")

    monkeypatch.setattr(iers.IERS_Auto, "open", unexpected_download)
    times = Time(["2017-01-01T12:00", "2016-12-31T23:59:59", "2017-01-01T12:00"])
    reference = iers.IERS_B.read(iers.IERS_B_FILE).pm_xy(times)

    xp, yp, labels = get_polar_motion(times, return_status=True)
    tide = solid_earth_tide(times, 45 * u.deg, 12 * u.deg, 100 * u.m)

    assert labels == ["IERS_B"] * 3
    for angle, expected in zip((xp, yp), reference, strict=True):
        assert angle.quantity.units == u.arcsec
        np.testing.assert_allclose(
            angle.quantity.magnitude,
            expected.to_value(astro_units.arcsec),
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
    midnight = Time("2020-06-01", scale="utc")
    xp, yp = get_polar_motion(midnight.jd)
    grids = get_polar_motion(midnight.jd + np.array([[0, 0.5], [1, 0.5]]))

    for angle, grid in zip((xp, yp), grids, strict=True):
        assert angle.quantity.ndim == 0 and angle.quantity == grid.quantity[0, 0]
        grid = grid.quantity
        assert grid.shape == (2, 2)
        assert grid[0, 1] == grid[1, 1] == (grid[0, 0] + grid[1, 0]) / 2


def test_pole_coverage():
    table = final_earth_orientation()
    first = Time(table.days[0])
    last = Time(table.days[-1])

    assert get_polar_motion(first)[0].quantity == table.x[0] * u.arcsec
    assert get_polar_motion(last - 1 * astro_units.ns)[1].quantity.ndim == 0
    for outside in (first - 1 * astro_units.s, last, last + 1 * astro_units.day):
        with pytest.raises(ValueError, match="IERS B"):
            get_polar_motion(outside, return_status=True)


@pytest.mark.parametrize(
    "time",
    [
        Time("2020-01-01", scale="tt"),
        Time([], format="jd"),
        Time(Masked([2459000.0], mask=[True]), format="jd"),
    ],
)
def test_invalid_time(time):
    with pytest.raises(ValueError, match="UTC"):
        get_polar_motion(time)


def test_model_export_and_correction_sign():
    assert models.polar_motion_correction is polar_motion_correction
    angles = [1, 0] * u.arcsec, [0, 1] * u.arcsec

    result = polar_motion_correction(*angles, 45 * u.deg, [0, 90] * u.deg)

    assert result.units == u.uGal
    assert result[0] < 0 * u.uGal
    assert result[1] == -result[0]
