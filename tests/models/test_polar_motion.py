"""
Test polar motion with the automatic IERS table.

"""

import numpy as np
import pytest
from astropy.time import Time
from astropy.utils import iers
from erfa import ErfaWarning
from thegeodesy import u

import gmeterpy.models.polar_motion as pm


def test_get_polar_motion_auto(monkeypatch):
    """Check the automatic lookup and its historical status labels."""
    monkeypatch.setattr(iers.conf, "auto_download", False)

    # Bulletin B with status
    time = Time("2013-01-01")
    pm_xy = pm.get_polar_motion_auto(time, return_status=True)
    assert len(pm_xy) == 3
    assert pm_xy[-1][0] == "IERS_B"
    assert np.isfinite(pm_xy[0].magnitude)
    assert np.isfinite(pm_xy[1].magnitude)

    # Bulletin B with no status
    pm_xy_without_status = pm.get_polar_motion_auto(time, return_status=False)
    assert len(pm_xy_without_status) == 2
    for unlabelled, labelled in zip(pm_xy_without_status, pm_xy[:2], strict=True):
        assert unlabelled.units == labelled.units == u.arcsec
        np.testing.assert_array_equal(unlabelled.magnitude, labelled.magnitude)

    # Out of range
    with pytest.warns(ErfaWarning, match="dubious year"):
        future_time = Time("2100-01-01")
    with pytest.warns(UserWarning, match="Some pole coordinates are not from IERS"):
        _, _, status = pm.get_polar_motion_auto(future_time, return_status=True)
    assert status[0] == "OUT_OF_RANGE"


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
