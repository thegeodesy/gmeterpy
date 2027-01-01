"""Apply and replace signed gravity corrections at GABL drop epochs."""

import numpy as np
import pandas as pd
import pytest
from thegeodesy import u

from gmeterpy.io import read_prolet
from gmeterpy.meters.gabl import GABLProject


@pytest.fixture
def tide_file(tmp_path):
    path = tmp_path / "tide.dat"
    path.write_text("20250101 120000 400 100 20\n20250101 120100 400 100 20\n")
    return path


@pytest.fixture
def drops():
    epochs = pd.to_datetime(["2025-01-01 12:00:30"])
    return pd.DataFrame({"g": [100.0]}, index=epochs)


@pytest.mark.parametrize("seconds", [-31, 31])
@pytest.mark.parametrize(
    ("component", "name"),
    [("solid", "c_tide"), ("both", "c_tide"), ("ocean", "c_ocean")],
)
def test_prolet_must_cover_every_drop(tide_file, drops, component, name, seconds):
    outside = drops.shift(seconds, freq="s")
    project = GABLProject(data=pd.concat([drops, outside, drops]))
    project.set_correction(name, 1.0)
    before = project.data.copy()

    with pytest.raises(ValueError, match="cover all UTC drop times"):
        project.set_correction(name, read_prolet(tide_file, component))

    pd.testing.assert_frame_equal(project.data, before)
    assert project.corrections[name] == (1.0, {})


def test_prolet_interpolates_in_utc_and_rechecks_coverage_on_refresh(tide_file):
    tide_file.write_text("20250101 120000 120 100 20\n20250101 120100 140 100 40\n")
    start = pd.Timestamp("2025-01-01 12:00", tz="UTC")
    epochs = start + pd.to_timedelta([60, 0, 15, 15], unit="s")
    drops = pd.DataFrame({"g": 100.0}, index=epochs.tz_convert("Europe/Vienna"))
    samples = read_prolet(tide_file, "ocean")

    project = GABLProject(data=drops, corrections={"c_ocean": (samples, {})})

    np.testing.assert_array_equal(project.data.c_ocean, [-4, -2, -2.5, -2.5])
    pd.testing.assert_index_equal(project.index, drops.index)
    assert samples.index.tz is None

    project.data.index += pd.Timedelta(milliseconds=1)
    before = project.data.copy()
    with pytest.raises(ValueError, match="cover all UTC drop times"):
        project.refresh_corrections()
    pd.testing.assert_frame_equal(project.data, before)
    with pytest.raises(ValueError, match="cover all UTC drop times"):
        project.mean()


def test_retained_prolet_grid_follows_reordered_drops_and_refresh(tide_file):
    tide_file.write_text("20250101 120000 120 100 20\n20250101 120100 140 100 40\n")
    epochs = pd.date_range("2025-01-01 12:00", periods=3, freq="15s")
    project = GABLProject(data=pd.DataFrame({"g": 100.0}, index=epochs))
    project.set_correction("c_ocean", read_prolet(tide_file, "ocean"))
    project.del_correction("c_ocean", drop=False)
    tide_file.unlink()

    project.data = project.data.iloc[[2, 0]].copy()
    project.set_correction("c_ocean", "c_ocean")
    np.testing.assert_array_equal(project.data.c_ocean, [-3, -2])

    project.data.index += pd.Timedelta(seconds=15)
    project.refresh_corrections()
    np.testing.assert_array_equal(project.data.c_ocean, [-3.5, -2.5])


def test_prolet_cannot_interpolate_through_missing_samples(tide_file, drops):
    samples = read_prolet(tide_file, "ocean").astype("Float64")
    samples.iloc[0] = pd.NA
    project = GABLProject(data=drops)

    with pytest.raises(ValueError, match="finite PROLET"):
        project.set_correction("c_ocean", samples)
    assert not project.corrections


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
    body = read_prolet(tide_file, component, ocean_loading=mode)
    terms = [("c_tide", body), ("c_ocean", read_prolet(tide_file, "ocean"))]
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
        project.set_correction("c_extra", read_prolet(tide_file, component))

    assert not project.corrections


def test_callable_cannot_hide_a_prolet_source(tide_file, drops):
    project = GABLProject(data=drops)
    project.set_correction("c_ocean", -2.0)

    with pytest.raises(ValueError, match="PROLET series directly"):
        project.set_correction(
            "c_tide",
            read_prolet,
            fname=tide_file,
            which="solid",
            ocean_loading="embedded",
        )

    assert project.data.g_result.item() == 98


def test_copied_prolet_values_cannot_hide_their_source(tide_file, drops):
    project = GABLProject(data=drops)
    body = read_prolet(tide_file, "solid", ocean_loading="embedded")
    project.set_correction("c_tide", body)
    copied = project.measurement("c_tide")
    project.del_correction("c_tide", drop=False)
    project.set_correction("c_ocean", -2.0)

    for name in ("c_tide", "c_extra"):
        with pytest.raises(ValueError, match="PROLET series directly"):
            project.set_correction(name, copied)

    body.iloc[0] += 1
    with pytest.raises(ValueError, match="edited PROLET"):
        project.set_correction("c_extra", body)
    assert project.data.g_result.item() == 98


def test_historical_replay_requires_original_ocean_column(tide_file, drops):
    body = read_prolet(tide_file, "solid", ocean_loading="replay")
    original = read_prolet(tide_file, "ocean")
    project = GABLProject(
        data=drops, corrections={"c_tide": (body, {}), "c_ocean": (original, {})}
    )
    assert project.data.g_result.item() == 88

    # Identical values from a different file and edited samples from the
    # original file both break the link with the historical pair.
    tide_file.write_text("new header\n" + tide_file.read_text())
    edited = original.copy()
    edited.iloc[0] += 1
    for value in (read_prolet(tide_file, "ocean"), edited, -2.0):
        with pytest.raises(ValueError, match="same file"):
            project.set_correction("c_ocean", value)

    project.refresh_corrections()
    assert project.data.g_result.item() == 88

    project.del_correction("c_ocean", drop=False)
    with pytest.raises(ValueError, match="same file"):
        project.mean()

    project.set_correction("c_ocean", "c_ocean")
    assert project.data.g_result.item() == 88


@pytest.mark.parametrize("disable", [False, True])
@pytest.mark.parametrize("by_name", [False, True])
def test_rebinding_prolet_body_preserves_embedded_loading(
    tide_file, drops, disable, by_name
):
    project = GABLProject(data=drops)
    body = read_prolet(tide_file, "solid", ocean_loading="embedded")
    project.set_correction("c_tide", body)
    if disable:
        project.del_correction("c_tide", drop=False)

    source = "c_tide" if by_name else project.data.c_tide
    with pytest.raises(ValueError, match="only as c_tide"):
        project.set_correction("c_extra", source)

    project.set_correction("c_tide", source)
    with pytest.raises(ValueError, match="already includes"):
        project.set_correction("c_ocean", -2.0)

    assert project.data.g_result.item() == 90
    assert list(project.corrections) == ["c_tide"]


def test_retained_body_cannot_hide_loading_or_reuse_edited_values(tide_file, drops):
    project = GABLProject(data=drops)
    project.set_correction("c_tide", read_prolet(tide_file))
    project.del_correction("c_tide", drop=False)
    project.set_correction("c_ocean", -2.0)

    with pytest.raises(ValueError, match=r"Body\+Ocean"):
        project.set_correction("c_tide", "c_tide")
    assert project.data.g_result.item() == 98

    project.del_correction("c_ocean")
    project.data["c_tide"] += 1
    with pytest.raises(ValueError, match="edited PROLET"):
        project.set_correction("c_tide", "c_tide")
    assert project.data.c_tide.item() == -39
    assert not project.corrections

    # Explicit replacement clears the original loading declaration.
    project.set_correction("c_tide", 1.0)
    project.del_correction("c_tide", drop=False)
    project.set_correction("c_tide", "c_tide")
    project.set_correction("c_ocean", -2.0)
    assert project.data.g_result.item() == 99


def test_replacing_or_removing_a_prolet_term_rechecks_only_active_sources(
    tide_file, drops
):
    project = GABLProject(data=drops)
    project.set_correction("c_ocean", -2.0)
    body = read_prolet(tide_file, "solid", ocean_loading="separate")
    project.set_correction("c_tide", body)

    edited = body.copy()
    edited.iloc[0] += 1
    with pytest.raises(ValueError, match="edited PROLET"):
        project.set_correction("c_tide", edited)
    assert project.data.g_result.item() == 88

    project.del_correction("c_ocean", drop=False)
    embedded = read_prolet(tide_file, "solid", ocean_loading="embedded")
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


@pytest.mark.parametrize(
    ("component", "wrong"),
    [("solid", "c_ocean"), ("both", "c_ocean"), ("ocean", "c_tide")],
)
def test_editing_prolet_samples_cannot_switch_effect(
    tide_file, drops, component, wrong
):
    project = GABLProject(data=drops)
    samples = read_prolet(tide_file, component)
    samples.iloc[0] += 1
    before = project.data.copy()
    with pytest.raises(ValueError, match="edited PROLET"):
        project.set_correction(wrong, samples)
    pd.testing.assert_frame_equal(project.data, before)


def test_paired_replay_and_embedded_occupation(fitted_project, tmp_path):
    # The rounded combined column is deliberately distinct from BODY + Ocean.
    path = tmp_path / "tide.dat"
    path.write_text("20250101 000000 120.001 100 20\n20250101 000100 138.001 112 26\n")
    replay = fitted_project.copy()
    replay.set_correction("c_tide", read_prolet(path, "solid", ocean_loading="replay"))
    replay.set_correction("c_ocean", read_prolet(path, "ocean"))
    replay.reprocess()
    baseline = replay.estimate()
    drops = replay.drop_contributions
    seconds = (drops.time - drops.time.min()).dt.total_seconds().to_numpy()
    np.testing.assert_allclose(drops.c_tide, -10 - 0.02 * seconds, atol=1e-13, rtol=0)
    np.testing.assert_allclose(drops.c_ocean, -2 - 0.01 * seconds, atol=1e-13, rtol=0)

    # Hold the original weights fixed before repeating screening and weighting.
    fixed = -np.dot(drops.weight, drops.c_ocean)
    embedded = replay.copy()
    embedded.del_correction("c_ocean")
    embedded.set_correction(
        "c_tide", read_prolet(path, "solid", ocean_loading="embedded")
    )
    embedded.reprocess()
    revised = embedded.estimate()
    assert baseline.drop_ids == revised.drop_ids
    updated = embedded.drop_contributions
    assert updated.id.tolist() == drops.id.tolist()
    np.testing.assert_array_equal(updated.g, drops.g)
    np.testing.assert_allclose(
        updated.g_result - drops.g_result, -drops.c_ocean, atol=2e-7, rtol=0
    )
    reweight = (updated.weight - drops.weight) @ (
        updated.g_result - drops.g_result.mean()
    )
    delta = revised.compare(baseline)
    # Allow several binary64 rounding steps at absolute gravity near 1e9 µGal.
    assert delta.gravity.nominal.m_as(u.uGal) == pytest.approx(
        fixed + reweight, abs=6e-7
    )
    assert "c_ocean" in delta.uncertainty_budget.missing
    with pytest.raises(ValueError, match="Unknown"):
        revised.gravity.covariance(baseline.gravity)
    cross = revised.gravity.covariance(baseline.gravity, known_only=True).m_as(
        u.uGal**2
    )
    assert cross > 0
    original_variance = baseline.uncertainty_budget.known_std.m_as(u.uGal) ** 2
    revised_variance = revised.uncertainty_budget.known_std.m_as(u.uGal) ** 2
    assert delta.uncertainty_budget.known_std.m_as(u.uGal) ** 2 == pytest.approx(
        original_variance + revised_variance - 2 * cross, abs=1e-14
    )


def test_interpolated_body_retains_ocean_restriction(tide_file, drops):
    project = GABLProject(data=drops)
    body = read_prolet(tide_file, "solid", ocean_loading="embedded")
    project.set_correction("c_tide", project.interpolate_from_ts(body))

    with pytest.raises(ValueError, match="ocean loading"):
        project.set_correction("c_ocean", -2.0)
