"""Apply and replace signed gravity corrections at GABL drop epochs."""

import numpy as np
import pandas as pd
import pytest

import gmeterpy.units as u
from gmeterpy.corrections.tides.prolet import prolet
from gmeterpy.meters.gabl.core import GABLProject


@pytest.fixture
def tide_file(tmp_path):
    path = tmp_path / "tide.dat"
    path.write_text("20250101 120000 400 100 20\n20250101 120100 400 100 20\n")
    return path


@pytest.fixture
def drops():
    epochs = pd.to_datetime(["2025-01-01 12:00:30"])
    return pd.DataFrame({"g": [100.0]}, index=epochs)


@pytest.mark.parametrize("ocean_first", [False, True])
@pytest.mark.parametrize(
    ("component", "mode", "message"),
    [
        ("both", None, "Body\\+Ocean"),
        ("solid", None, "Unknown PROLET BODY"),
        ("solid", "embedded", "already includes"),
    ],
)
def test_prolet_overlap_is_rejected_atomically(
    tide_file, drops, component, mode, message, ocean_first
):
    project = GABLProject(data=drops)
    body = prolet(tide_file, component, ocean_loading=mode)
    terms = [("c_tide", body), ("c_ocean", prolet(tide_file, "ocean"))]
    if ocean_first:
        terms.reverse()
    project.set_correction(*terms[0])
    before = project.data.copy()

    with pytest.raises(ValueError, match=message):
        project.set_correction(*terms[1])

    pd.testing.assert_frame_equal(project.data, before)
    assert list(project.corrections) == [terms[0][0]]


@pytest.mark.parametrize(
    ("component", "expected"),
    [("ocean", "c_ocean"), ("solid", "c_tide"), ("both", "c_tide")],
)
def test_prolet_columns_cannot_be_registered_under_aliases(
    tide_file, drops, component, expected
):
    project = GABLProject(data=drops)

    with pytest.raises(ValueError, match=expected):
        project.set_correction("c_extra", prolet(tide_file, component))

    assert not project.corrections


def test_callable_cannot_hide_a_prolet_source(tide_file, drops):
    project = GABLProject(data=drops)
    project.set_correction("c_ocean", -2.0)

    with pytest.raises(ValueError, match="PROLET series directly"):
        project.set_correction(
            "c_tide", prolet, fname=tide_file, which="solid", ocean_loading="embedded"
        )

    assert project.data.g_result.item() == 98


def test_historical_replay_requires_original_ocean_column(tide_file, drops):
    body = prolet(tide_file, "solid", ocean_loading="replay")
    original = prolet(tide_file, "ocean")
    project = GABLProject(
        data=drops, corrections={"c_tide": (body, {}), "c_ocean": (original, {})}
    )
    assert project.data.g_result.item() == 88

    # Identical values from a different file and edited samples from the
    # original file both break the link with the historical pair.
    tide_file.write_text("new header\n" + tide_file.read_text())
    edited = original.copy()
    edited.iloc[0] += 1
    for value in (prolet(tide_file, "ocean"), edited, -2.0):
        with pytest.raises(ValueError, match="same file"):
            project.set_correction("c_ocean", value)

    project.refresh_corrections()
    assert project.data.g_result.item() == 88

    project.del_correction("c_ocean", drop=False)
    with pytest.raises(ValueError, match="same file"):
        project.mean()


def test_replacing_or_removing_a_prolet_term_rechecks_only_active_sources(
    tide_file, drops
):
    project = GABLProject(data=drops)
    project.set_correction("c_ocean", -2.0)
    body = prolet(tide_file, "solid", ocean_loading="separate")
    project.set_correction("c_tide", body)

    edited = body.copy()
    edited.iloc[0] += 1
    with pytest.raises(ValueError, match="edited PROLET"):
        project.set_correction("c_tide", edited)
    assert project.data.g_result.item() == 88

    project.del_correction("c_ocean", drop=False)
    embedded = prolet(tide_file, "solid", ocean_loading="embedded")
    project.set_correction("c_tide", embedded)
    assert project.data.g_result.item() == 90
    with pytest.raises(ValueError, match="already includes"):
        project.set_correction("c_ocean", "c_ocean")
    with pytest.raises(ValueError, match="only as c_ocean"):
        project.set_correction("c_extra", "c_ocean")
    with pytest.raises(ValueError, match="only as c_tide"):
        project.set_correction("c_extra", "c_tide")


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
