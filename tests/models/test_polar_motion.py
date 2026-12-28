"""Installed pole data and the separate gravity correction."""

import astropy_iers_data as data
import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.referencing import Epoch, Interval

import gmeterpy.models.polar_motion as pm
from gmeterpy.models._iers import installed_orientation


def test_offline_poles_obey_coverage_and_policy(tmp_path, monkeypatch):
    epoch = Epoch.from_iso("2013-01-01", scale="utc")
    final = installed_orientation(epoch, "final", component="pole")
    last = Epoch.from_datetime64(final.days[-1], scale="utc")

    with pytest.raises(ValueError, match="final"):
        installed_orientation(last, "final", component="pole")
    extended = installed_orientation(last, "predicted", component="pole")
    np.testing.assert_array_equal(extended.pole(last), (final.x[-1], final.y[-1]))
    assert set(extended.inputs_sha256) == {"iers_b", "iers_a"}
    end = Epoch.from_datetime64(extended.days[-1], scale="utc")
    if extended.metadata["status"] == "rapid":
        extended = installed_orientation(end, "predicted", component="pole")
        end = Epoch.from_datetime64(extended.days[-1], scale="utc")
    with pytest.raises(ValueError, match="coverage"):
        installed_orientation(end, "predicted", component="pole")

    # Final interpolation up to the last nanosecond needs no Bulletin A.
    monkeypatch.setattr(data, "IERS_A_FILE", str(tmp_path / "absent"))
    assert (
        installed_orientation(last + Interval(-1), "predicted", component="pole")
        is final
    )


def test_polar_motion_correction():
    """Test polar motion correction."""
    xp, yp = 0.1375 * u.arcsec, 0.3944 * u.arcsec
    lat, lon = 55.855 * u.deg, 37.516 * u.deg

    grav_corr = pm.polar_motion_correction(xp, yp, lat, lon)

    assert round(float(grav_corr.m_as(u.uGal)), 2) == 2.33


def test_polar_motion_requires_explicit_angle_units():
    with pytest.raises(ValueError, match="explicit plane angle"):
        pm.polar_motion_correction(
            0.1 * u.dimensionless, 0 * u.arcsec, 45 * u.deg, 0 * u.deg
        )
