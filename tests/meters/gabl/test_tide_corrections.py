"""Apply and replace signed gravity corrections at GABL drop epochs."""

import numpy as np
import pandas as pd

import gmeterpy.units as u
from gmeterpy.meters.gabl.core import GABLProject


def test_replace_solid_tide_preserves_ocean_loading_and_raw_gravity():
    # In drop order, the epochs are 3/4 through the second interval, 1/4
    # through the first, and exactly on the shared midnight sample.
    grid = pd.date_range("2025-01-01 23:59", periods=3, freq="min")
    epochs = grid[0] + pd.to_timedelta([105, 15, 60], unit="s")
    raw = 981_000_000.0 + np.array([8, 10, 2])  # µGal
    project = GABLProject(data=pd.DataFrame({"g": raw}, index=epochs), corrections={})

    project.set_correction("c_tide", pd.Series([-12, 4, 12], index=grid))
    project.set_correction("c_ocean", pd.Series([2, -2, 6], index=grid))
    np.testing.assert_array_equal(project.data.c_tide, [10, -8, 4])
    np.testing.assert_array_equal(project.data.c_ocean, [4, 1, -2])
    np.testing.assert_array_equal(project.data.g_result - raw, [14, -7, 2])

    # A new prediction at the drop epochs replaces the interpolated term.
    project.set_correction("c_tide", [-20, 30, -50] * u.nm / u.s**2)
    pd.testing.assert_index_equal(project.index, epochs)
    np.testing.assert_array_equal(project.data.g, raw)
    np.testing.assert_allclose(project.data.c_tide, [-2, 3, -5], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(project.data.c_ocean, [4, 1, -2])
    np.testing.assert_array_equal(project.data.g_result - raw, [2, 4, -7])
