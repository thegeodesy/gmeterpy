"""Recover gravity from synthetic GABL binary drops."""

import json
import struct
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import astropy_iers_data
import numpy as np
import pandas as pd
import pytest
from thegeodesy import u
from thegeodesy.referencing import Epoch

from gmeterpy.cli import gabl, otl
from gmeterpy.io import read_blq
from gmeterpy.meters.freefall import FreeFallDrop
from gmeterpy.meters.gabl import (
    GABLProject,
    GABLRevision,
    corrections,
    parser,
    process_project,
)
from gmeterpy.meters.gabl.parser import (
    load_from_path,
    read_binary_drop,
    seance_name_handler,
)
from gmeterpy.models.ocean_loading import _eot20, eot20_harmonics, ocean_loading

GRAVITY = 9.81  # m/s², positive downwards
VELOCITY = 0.45  # m/s at the first crossing
TICK = 1 / (150_000_000 * 256)  # seconds


def write_drop(path, *, gravity=GRAVITY, elapsed=0, pressure=750, rng=None):
    """Write a drop and return the unquantised trajectory in SI units."""
    count = 5702
    divider = 250
    wavelength_um = 0.532
    distance = np.arange(count) * (divider * wavelength_um * 1e-6 / 2)
    # Solve z = v₀ t + g t² / 2 without subtracting nearly equal speeds.
    velocity = VELOCITY if rng is None else rng.normal(VELOCITY, 0.01)
    time = 2 * distance / (velocity + np.sqrt(velocity**2 + 2 * gravity * distance))
    if rng is not None:
        # Convert a 3 nm, 30 Hz displacement to a first-order crossing delay
        # at the local speed, then add independent 0.2 ns timing jitter.
        phase = rng.uniform(0, 2 * np.pi)
        displacement = 3e-9 * np.sin(2 * np.pi * 30 * time + phase)
        time += displacement / (velocity + gravity * time)
        time += rng.normal(0, 0.2e-9, count)
        time -= time[0]

    # The fine byte measures how far the crossing precedes the next clock edge.
    ticks = np.rint(time / TICK).astype(np.int64)
    coarse = (ticks + 255) // 256
    fine = coarse * 256 - ticks
    assert np.ptp(fine) == 255  # Full range for the reader's fine normalisation.
    assert coarse[-1] // (1 << 24) == 2  # Two 24-bit counter rollovers.
    words = ((coarse % (1 << 24)) << 8) | fine

    # The serial date counts days from 1899-12-30. The last three fields
    # are vacuum, atmospheric pressure and temperature.
    date = 45658.5 + elapsed / 86400
    header = struct.pack(
        "<4sdiidfff", b"GABL", date, count, divider, wavelength_um, 0.001, pressure, 20
    )
    path.write_bytes(header + words.astype("<u4").tobytes())
    return time, distance


def test_ideal_binary_drop(tmp_path):
    path = tmp_path / "SingleDrop001"
    expected_time, expected_distance = write_drop(path)
    time, distance, meta = read_binary_drop(path, dist_ivals=True)

    assert meta["time"] == datetime(2025, 1, 1, 12)
    assert meta["npoints"] == len(time) == 5702
    assert meta["divider"] == 250
    assert meta["pres"] == 750
    assert meta["temp"] == 20
    np.testing.assert_allclose(time, expected_time, rtol=0, atol=TICK / 2)
    np.testing.assert_allclose(distance, expected_distance, rtol=0, atol=1e-15)

    # The first crossing is exactly on a clock edge. At later crossings the
    # positional error is bounded by the final speed times half a fine tick.
    final_speed = VELOCITY + GRAVITY * expected_time[-1]
    trajectory = VELOCITY * time + GRAVITY * time**2 / 2
    np.testing.assert_allclose(
        distance, trajectory, rtol=0, atol=final_speed * TICK / 2
    )

    fit = FreeFallDrop(time, distance, meta=meta).fit()
    # For this fixed trajectory, rounding the crossing times shifts the
    # least-squares gravity by about 0.008 µGal.
    assert abs(fit.results["g0"] - GRAVITY * 1e8) < 0.02


# Apparent acceleration offsets in µGal, keyed by one-based drop number.
OUTLIERS = {12: 2300, 41: -1400, 67: 480}


def write_session(root, name="North"):
    series = root / "Series001"
    series.mkdir(parents=True)
    (root / "seance.ini").write_text(
        f"""[SeanceParams]
SeanceName={name}
LocateName=Synthetic
GravimeterHeight=0.9
CorrectK=0
X_Polus=0
Y_Polus=0
Latitude=48
Longitude=15
Altitude=250
ActualPressure=750
Temperature=20
""",
        encoding="utf-8",
    )
    return series


def write_series(root):
    """Generate one synthetic session with 80 drops spaced 10 seconds apart."""
    series = write_session(root)
    rng = np.random.default_rng(2025)
    # Treat platform acceleration (100 µGal RMS) as constant during each drop.
    offsets = rng.normal(0, 100, 80)
    for number, offset in OUTLIERS.items():
        offsets[number - 1] += offset
    for number, offset in enumerate(offsets, start=1):
        write_drop(
            series / f"SingleDrop{number:03}",
            gravity=GRAVITY + offset * 1e-8,
            elapsed=10 * (number - 1),
            rng=rng,
        )
    return offsets


@pytest.mark.parametrize(
    ("name", "azimuth"),
    [
        (" N ", "n"),
        ("s", "s"),
        ("E", "e"),
        ("w", "w"),
        ("North_2", "n"),
        ("SOUTH01", "s"),
        ("Сеанс Восток", "e"),
        ("Запад-1", "w"),
    ],
)
def test_session_azimuth(name, azimuth):
    assert seance_name_handler(name) == azimuth


@pytest.mark.parametrize("name", ["", "test", "North-East", "Северо-Запад", "N/S"])
def test_cli_identifies_unusable_session_before_fitting(tmp_path, name, capsys):
    series = write_session(tmp_path / "second", name)
    write_drop(series / "SingleDrop001")

    with pytest.raises(SystemExit) as error:
        gabl.main(
            [str(tmp_path), "--tide-model", "pygtide", "--ellipsoidal-height", "280"]
        )

    assert error.value.code == 2
    message = capsys.readouterr().err
    assert "SeanceName" in message and "second" in message
    assert not (tmp_path / "drops.txt").exists()


def test_each_drop_belongs_to_its_nearest_session(tmp_path):
    for folder, name in [(tmp_path, "North"), (tmp_path / "second", "S")]:
        series = write_session(folder, name)
        write_drop(series / "SingleDrop001")

    drops = load_from_path(str(tmp_path) + "/")

    assert len(drops) == 2
    assert {(d._meta["seance"], d._meta["azimuth"]) for d in drops} == {
        (tmp_path.name, "n"),
        ("second", "s"),
    }


def test_discovery_does_not_decode_files(tmp_path):
    # Neither file has valid contents. The names alone define the inventory.
    (tmp_path / "Seance.INI").touch()
    series = tmp_path / "Series2"
    series.mkdir()
    (series / "singledrop07").touch()

    session, source = parser._discover_files(tmp_path)

    assert session.header == source.header == Path("Seance.INI")
    assert source.binary == Path("Series2/singledrop07")
    assert (source.seance, source.series, source.nn) == (tmp_path.name, 2, 7)


def test_invalid_session_header_is_checked_even_without_drops(tmp_path):
    (tmp_path / "seance.ini").touch()

    with pytest.raises(ValueError, match="Invalid session header"):
        load_from_path(tmp_path)


def test_binary_error_precedes_later_discovery_failure(tmp_path):
    series = write_session(tmp_path)
    (series / "SingleDrop001").touch()
    # This nested session duplicates the parent's label. The top-down walk
    # must let the decoder report the earlier truncated drop first.
    write_session(series / tmp_path.name)

    with pytest.raises(ValueError, match=r"SingleDrop001.*incomplete"):
        load_from_path(tmp_path)


def test_inventory_preserves_identity_through_fitting_and_splitting(tmp_path):
    parent = tmp_path / "A North"
    north = write_session(parent)
    south = write_session(parent / "nested" / "South", "South")
    (parent / "seance.ini").rename(parent / "Seance.INI")
    write_drop(north / "singledrop1")
    write_drop(north / "SingleDrop003", elapsed=-10)
    write_drop(south / "SingleDrop001")

    with (
        patch.object(parser, "read_seanceini", wraps=parser.read_seanceini) as headers,
        patch.object(parser, "read_binary_drop", wraps=read_binary_drop) as binaries,
    ):
        project = GABLProject.load(tmp_path, timezone=1.5)

    # Move the input tree before the first lookup. All paths and metadata
    # must come from the original observations, even after fitting.
    parent.rename(tmp_path / "moved")
    inventory = project.inventory

    assert headers.call_count == 2
    assert binaries.call_count == len(inventory) == 3
    assert inventory.id.is_unique
    assert inventory.id.iloc[0] == ("A_North", 1, 3)
    assert inventory.npoints.tolist() == [5702] * 3
    assert inventory.time.tolist() == [
        datetime(2025, 1, 1, 10, 29, 50),
        datetime(2025, 1, 1, 10, 30),
        datetime(2025, 1, 1, 10, 30),
    ]

    # Equal epochs keep their discovery order. Numbering can have gaps
    # within a session and restart under a nearer header.
    decoded = [
        call.args[0].relative_to(tmp_path.resolve()).as_posix()
        for call in binaries.call_args_list
    ]
    decoded.remove(inventory.source.iloc[0])
    assert inventory.source.iloc[1:].tolist() == decoded
    assert {row.id: (row.source, row.header) for row in inventory.itertuples()} == {
        ("A_North", 1, 1): ("A North/Series001/singledrop1", "A North/Seance.INI"),
        ("A_North", 1, 3): ("A North/Series001/SingleDrop003", "A North/Seance.INI"),
        ("South", 1, 1): (
            "A North/nested/South/Series001/SingleDrop001",
            "A North/nested/South/seance.ini",
        ),
    }

    project.proc_drops(before=2, after=3, progress=False)
    project.data = project.data.iloc[::-1].copy()

    assert not {"id", "source", "binary", "header", "_gabl_source"}.intersection(
        project.data
    )
    pd.testing.assert_frame_equal(project.inventory, inventory, check_exact=True)
    results = project.drop_results
    assert results.id.tolist() == list(
        project.data[["seance", "series", "nn"]].itertuples(index=False, name=None)
    )
    assert results.time.tolist() == project.index.tolist()
    for row in results.itertuples():
        assert row.g == project.fit_for(row.id).results["g0"]

    for row in inventory.itertuples():
        fit = project.fit_for(row.id)
        assert fit.model._gabl_source.binary.as_posix() == row.source

    groups = project.split("seance")
    assert len(groups) == 2
    for group in groups:
        rows = group.data[["seance", "series", "nn"]]
        expected = inventory[inventory.seance == rows.seance.iloc[0]].iloc[::-1]
        actual = group.inventory
        pd.testing.assert_frame_equal(
            actual, expected.reset_index(drop=True), check_exact=True
        )
        assert group.drop_results.id.tolist() == expected.id.tolist()
        assert actual.iloc[group.data["_drop_index"]].id.tolist() == list(
            rows.itertuples(index=False, name=None)
        )

        for row in actual.itertuples():
            fit = group.fit_for(row.id)
            assert fit.model._gabl_source.binary.as_posix() == row.source
        other = inventory[~inventory.id.isin(actual.id)].iloc[0]
        with pytest.raises(KeyError):
            group.fit_for(other.id)


def test_inventory_is_detached_from_observations_and_results(tmp_path, short_session):
    project = GABLProject.load(tmp_path)
    original = project.inventory

    with pytest.raises(AttributeError):
        project.inventory = original
    edited = project.inventory
    edited.loc[0, "source"] = "renamed"
    edited.loc[0, "nn"] = 4
    edited.drop(index=1, inplace=True)

    pd.testing.assert_frame_equal(project.inventory, original, check_exact=True)
    project.proc_drops(progress=False)
    project.data.loc[:, "nn"] = 0
    pd.testing.assert_frame_equal(project.copy().inventory, original, check_exact=True)
    assert project.drop_results.id.tolist() == original.id.tolist()


def test_inventory_does_not_invent_missing_provenance(tmp_path):
    meta = {"seance": "North", "series": 2, "nn": 7}
    drop = FreeFallDrop(np.arange(4), np.arange(4), meta=meta)
    partial = pd.Series({**meta, "nn": pd.NA})
    unidentified = FreeFallDrop(np.arange(4), np.arange(4), meta=partial)

    inventory = GABLProject([drop, unidentified]).inventory

    assert inventory.id.tolist() == [("North", 2, 7), None]
    assert inventory[["source", "header", "time", "npoints"]].isna().all().all()

    table = pd.DataFrame({"g": [981000000.0]}, index=[pd.Timestamp("2025-01-01")])
    for project in (GABLProject.load(tmp_path), GABLProject(data=table)):
        assert project.inventory.empty
        assert project.inventory.columns.equals(inventory.columns)


def test_drop_results_require_fitted_trajectories(tmp_path, short_session):
    raw = GABLProject.load(tmp_path)
    table = pd.DataFrame({"g": [981000000.0]}, index=[pd.Timestamp("2025-01-01")])

    for project in (raw, GABLProject(data=table)):
        with pytest.raises(RuntimeError, match="proc_drops"):
            _ = project.drop_results


def test_reprocess_requires_a_drop_table(tmp_path, short_session):
    project = GABLProject.load(tmp_path)

    with pytest.raises(RuntimeError, match="proc_drops"):
        project.reprocess()

    assert project.data.empty
    assert project.occupation is None


@pytest.mark.parametrize("model", ["OLS", "RLM"])
def test_drop_results_show_stored_fits_and_active_corrections(
    tmp_path, short_session, model
):
    project = GABLProject.load(tmp_path)
    project.proc_drops(model=model, progress=False)
    project.set_correction("c_old", 7.0)
    project.del_correction("c_old", drop=False)
    project.set_correction("offset", [-1.0, 0.0, 2.0])
    project.data.loc[project.data.nn == 2, "accepted"] = False
    project.filter()
    original = project.data.copy()

    with (
        patch.object(
            FreeFallDrop, "fit", side_effect=AssertionError("unexpected refit")
        ),
        patch.object(
            GABLProject,
            "_update_correction",
            side_effect=AssertionError("unexpected correction"),
        ),
        patch.object(
            GABLProject, "filter", side_effect=AssertionError("unexpected screening")
        ),
    ):
        rows = project.drop_results

    assert rows.columns.tolist() == [
        "id",
        "time",
        "seance",
        "azimuth",
        "series",
        "nn",
        "g",
        "err",
        *project.corrections,
        "g_result",
        "accepted",
    ]
    assert "c_old" in original and "c_old" not in rows
    assert rows.offset.tolist() == [-1.0, 0.0, 2.0]
    assert rows.accepted.tolist() == [True, False, True]
    for row in rows.itertuples():
        fit = project.fit_for(row.id)
        assert row.g == fit.results["g0"]
        assert row.err == fit.results["err"]

    expected = rows.g.copy()
    for term in project.corrections:
        np.testing.assert_array_equal(rows[term], original[term])
        expected += rows[term]
    np.testing.assert_array_equal(rows.g_result, expected)

    # Pandas copy-on-write alone can still share writable column arrays.
    assert not np.shares_memory(rows.g.to_numpy(), project.data.g.to_numpy())
    with pytest.raises(AttributeError):
        project.drop_results = rows
    rows.loc[1, "accepted"] = True
    rows.loc[0, "offset"] = 42
    rows.drop(index=2, inplace=True)
    pd.testing.assert_frame_equal(project.data, original, check_exact=True)
    assert project.drop_results.accepted.tolist() == [True, False, True]


@pytest.mark.parametrize("name", ["id", "_drop_index", "_sigma_rejected"])
def test_drop_results_reject_ambiguous_column_names(tmp_path, short_session, name):
    project = GABLProject.load(tmp_path)
    project.proc_drops(progress=False)
    # A permutation could pass the one-row-per-fit check with the wrong IDs.
    project.set_correction(name, [2, 1, 0])

    with pytest.raises(ValueError, match=name):
        _ = project.drop_results


@pytest.mark.parametrize("model", ["OLS", "RLM"])
def test_fit_for_detaches_rejected_drop(tmp_path, model):
    write_series(tmp_path)
    project = GABLProject.load(tmp_path)
    drop_id = (tmp_path.name, 1, 12)
    project.proc_drops(model=model, before=10, after=3, progress=False)
    project.filter(sigma=2.5)

    row = project.data.loc[project.data.nn == 12].iloc[0]
    assert not row.accepted
    stored = project.get_drops(accepted=False)[row._drop_index]
    residuals = stored.stats_results.resid.copy()
    covariance = stored.stats_results.cov_params().copy()
    original = project.data.copy()

    with patch.object(
        FreeFallDrop, "fit", side_effect=AssertionError("unexpected refit")
    ):
        fit = project.fit_for(drop_id)

    assert fit.results["g0"] == row.g
    assert len(fit.model.time) == 5702 - 10 - 3
    np.testing.assert_array_equal(fit.stats_results.resid, residuals)
    np.testing.assert_array_equal(fit.stats_results.cov_params(), covariance)

    fit.results["g0"] = 0
    fit.model._meta["accepted"] = True
    fit.model.time[0] = -1
    fit.model.distance[0] = -1
    fit.stats_results.params[1] = 0
    fit.stats_results.resid[:] = 0
    if model == "RLM":
        fit.stats_results.weights[:] = 0

    fresh = project.fit_for(drop_id)
    assert fresh.results["g0"] == row.g
    assert not fresh.model._meta["accepted"]
    assert fresh.model.time[0] == 0
    assert fresh.model.distance[0] > 0
    assert fresh.stats_results.params[1] > 0
    np.testing.assert_array_equal(fresh.stats_results.resid, residuals)
    np.testing.assert_array_equal(fresh.stats_results.cov_params(), covariance)
    if model == "RLM":
        assert fresh.stats_results.weights.any()
    pd.testing.assert_frame_equal(project.data, original, check_exact=True)


@pytest.mark.parametrize("model", ["OLS", "RLM"])
def test_plot_mean_residuals_in_nanometres(tmp_path, short_session, model):
    project = GABLProject.load(tmp_path)
    project.proc_drops(model=model, before=10, after=3, progress=False)
    project.data.loc[project.data.nn == 2, "accepted"] = False
    project.filter()

    # Reconstruct the two accepted trajectories independently of get_residuals.
    fits = [project.fit_for((tmp_path.name, 1, nn)) for nn in (1, 3)]
    residuals_m = [fit.model.distance - fit.stats_results.fittedvalues for fit in fits]
    expected_nm = (np.mean(residuals_m, axis=0) * u.m).m_as(u.nm)

    ((name, figure),) = project.plot_residuals()

    assert name == f"n_{tmp_path.name}_1"
    (ax,) = figure.axes
    (line,) = ax.lines
    assert ax.get_ylabel() == "Residuals [nm]"
    np.testing.assert_array_equal(line.get_xdata(), np.arange(len(expected_nm)))
    # Allow only roundoff in the metre-to-nanometre conversion.
    np.testing.assert_allclose(line.get_ydata(), expected_nm, rtol=1e-15, atol=0)


@pytest.mark.parametrize("model", ["OLS", "RLM"])
def test_plot_residuals_for_rejected_drop(tmp_path, model):
    from matplotlib import pyplot as plt

    write_series(tmp_path)
    project = GABLProject.load(tmp_path)
    project.proc_drops(model=model, before=10, after=3, progress=False)
    project.filter(sigma=2.5)
    original = project.data.copy()
    assert not original.loc[original.nn == 12, "accepted"].item()
    fit = project.fit_for((tmp_path.name, 1, 12))
    residuals = fit.stats_results.resid.copy()

    with patch.object(
        FreeFallDrop, "fit", side_effect=AssertionError("unexpected refit")
    ):
        ax = fit.plot_residuals()

    try:
        assert plt.fignum_exists(ax.figure.number)
        (line,) = ax.lines
        np.testing.assert_array_equal(line.get_xdata(), fit.model.time)
        np.testing.assert_array_equal(line.get_ydata(), residuals * 1e9)
        pd.testing.assert_frame_equal(project.data, original, check_exact=True)
    finally:
        plt.close(ax.figure)


def test_fit_for_requires_a_unique_fitted_drop(tmp_path, short_session):
    project = GABLProject.load(tmp_path)
    drop_id = project.inventory.id.iloc[0]

    with pytest.raises(RuntimeError, match="proc_drops"):
        project.fit_for(drop_id)

    project.proc_drops(progress=False)
    project.data.loc[:, "nn"] = 0
    assert project.fit_for(drop_id).results["g0"] == project.data.g.iloc[0]

    for invalid in (
        None,
        0,
        (tmp_path.name, 1),
        (tmp_path.name, 1, pd.NA),
        (tmp_path.name, 1, [1, 2]),
        (tmp_path.name, 1, 0),
    ):
        with pytest.raises(KeyError):
            project.fit_for(invalid)


@pytest.mark.parametrize("seance", ["North", Path("North")])
def test_fit_for_uses_manual_drop_identity(seance):
    elapsed = np.linspace(0, 0.2, 10)
    distance = VELOCITY * elapsed + 0.5 * GRAVITY * elapsed**2
    meta = {"seance": seance, "series": 1, "nn": 2}
    fit = FreeFallDrop(elapsed, distance, meta=meta).fit()
    project = GABLProject([fit])
    drop_id = project.inventory.id.item()

    assert project.fit_for(drop_id).results == fit.results
    with pytest.raises(ValueError, match="Ambiguous"):
        GABLProject([fit, fit]).fit_for(drop_id)


def test_session_identity_collision(tmp_path):
    for folder in ["first/A B", "second/A_B"]:
        series = write_session(tmp_path / folder)
        write_drop(series / "SingleDrop001")

    with pytest.raises(ValueError, match=r"Duplicate.*A_B"):
        load_from_path(tmp_path)


def test_case_variants_of_instrument_filenames(tmp_path):
    series = write_session(tmp_path)
    (tmp_path / "seance.ini").rename(tmp_path / "SEANCE.INI")
    write_drop(series / "singledrop001")

    (drop,) = load_from_path(tmp_path)

    assert drop._meta["azimuth"] == "n"
    assert drop._meta["nn"] == 1


def test_ambiguous_series_numbers_cannot_merge(tmp_path):
    series = write_session(tmp_path)
    write_drop(series / "SingleDrop001")
    other = tmp_path / "Series1"
    other.mkdir()
    write_drop(other / "SingleDrop002")

    with pytest.raises(ValueError, match="Duplicate series"):
        load_from_path(tmp_path)


def test_drop_metadata_does_not_leak_between_files(tmp_path):
    series = write_session(tmp_path)
    for number, pressure in enumerate([760, 0, 0, 770], start=1):
        path = series / f"SingleDrop{number:03}"
        write_drop(path, elapsed=10 * number)
        raw = bytearray(path.read_bytes())
        struct.pack_into("<ff", raw, 32, pressure, 15)
        path.write_bytes(raw)

    drops = load_from_path(tmp_path)

    # A header without usable pressure leaves both session defaults intact.
    assert [(d._meta["pres"], d._meta["temp"]) for d in drops] == [
        (760, 15),
        (750, 20),
        (750, 20),
        (770, 15),
    ]


def test_duplicate_drop_number_in_one_series(tmp_path):
    series = write_session(tmp_path)
    write_drop(series / "SingleDrop001")
    write_drop(series / "SingleDrop1", elapsed=10)

    with pytest.raises(ValueError, match=r"Duplicate.*SingleDrop"):
        load_from_path(tmp_path)


def test_orphaned_drop_cannot_be_skipped(tmp_path):
    write_drop(tmp_path / "SingleDrop001")

    with pytest.raises(ValueError, match=r"SingleDrop001.*seance\.ini"):
        load_from_path(tmp_path)


@pytest.mark.parametrize("size", [15, 40, 40 + 4 * 5701, 40 + 4 * 5702 - 1])
def test_truncated_file_cannot_disappear_from_occupation(tmp_path, size):
    series = write_session(tmp_path)
    write_drop(series / "SingleDrop001")
    path = series / "SingleDrop002"
    write_drop(path)
    path.write_bytes(path.read_bytes()[:size])

    with pytest.raises(ValueError, match="SingleDrop002"):
        GABLProject.load(tmp_path)


def test_noisy_series(tmp_path):
    offsets = write_series(tmp_path)
    # Only the simulated motion affects the crossings. No environmental
    # or finite-light-speed corrections are needed to recover the input.
    project = GABLProject(load_from_path(tmp_path), corrections={})
    project.proc_drops()
    np.testing.assert_array_equal(project.data.nn, np.arange(1, 81))
    gravity = project.data.g_result.to_numpy()
    # The oscillation and jitter leave roughly 2 nm RMS after the quadratic
    # fit and perturb each fitted acceleration by less than 15 µGal.
    residuals = [drop.stats_results.resid for drop in project.get_drops()]
    assert 1.8e-9 < np.sqrt(np.mean(np.square(residuals))) < 2.5e-9
    np.testing.assert_allclose(gravity - GRAVITY * 1e8, offsets, rtol=0, atol=15)

    # The two largest disturbances initially mask the third.
    first_pass = np.abs(gravity - gravity.mean()) > 3 * gravity.std()
    assert set(project.data.nn[first_pass]) == {12, 41}
    project.filter().mean()
    assert set(project.data.nn[~project.data.accepted]) == set(OUTLIERS)
    assert len(project.get_drops()) == 77

    clean = ~np.isin(np.arange(1, 81), list(OUTLIERS))
    accepted = gravity[clean]
    assert len(project._set._data) == 1
    result = project._set._data.iloc[0]
    assert result.accepted == 77
    assert result.rejected == 3
    assert abs(result.g_result - accepted.mean()) < 1e-6
    assert abs(result.stdev - accepted.std(ddof=1)) < 1e-6
    assert abs(result.err - accepted.std(ddof=1) / np.sqrt(77)) < 1e-6
    assert abs(result.g_result - GRAVITY * 1e8 - offsets[clean].mean()) < 2
    assert abs(result.g_result - GRAVITY * 1e8) < 3 * result.err


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("LocateName", "Other", "station name"),
        ("Latitude", "49", "latitude"),
        ("Longitude", "16", "longitude"),
        ("Altitude", "251", "elevation"),
    ],
)
def test_mixed_sessions_fail_before_truncating_drops(tmp_path, field, value, message):
    write_series(tmp_path / "first")
    write_series(tmp_path / "second")
    header = tmp_path / "second" / "seance.ini"
    lines = header.read_text().splitlines()
    header.write_text(
        "\n".join(
            f"{field}={value}" if line.startswith(f"{field}=") else line
            for line in lines
        )
    )
    project = GABLProject.load(tmp_path)
    raw = project.get_drops(accepted=False)

    with pytest.raises(ValueError, match=message):
        project.proc_drops(before=3)

    assert project.data.empty
    assert project.get_drops(accepted=False) == raw
    assert all(len(drop.time) == 5702 for drop in raw)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"model": "bad"}, "OLS.*RLM"),
        ({"light_sampling": "bad"}, "light_sampling"),
        ({"after": 2}, "at least 4 samples"),
    ],
)
def test_invalid_fit_preserves_all_raw_drops(tmp_path, options, message):
    series = write_session(tmp_path)
    write_drop(series / "SingleDrop001")
    write_drop(series / "SingleDrop002", elapsed=10)
    project = GABLProject.load(tmp_path)
    raw = project.get_drops(accepted=False)
    # The requested trim would leave only three samples in the second drop.
    raw[1].truncate(after=len(raw[1].time) - 6)
    times = [drop.time.copy() for drop in raw]

    with pytest.raises(ValueError, match=message):
        project.proc_drops(before=1, **options)

    assert project.data.empty
    assert project.get_drops(accepted=False) == raw
    for drop, original in zip(raw, times, strict=True):
        np.testing.assert_array_equal(drop.time, original)


@pytest.fixture
def short_session(tmp_path):
    series = write_session(tmp_path)
    for number in range(1, 4):
        write_drop(
            series / f"SingleDrop{number:03}",
            elapsed=10 * number,
            gravity=GRAVITY + number * 1e-7,
        )
    tide = tmp_path / "tide.dat"
    tide.write_text("20250101 120000 400 100 20\n20250101 121500 400 100 20\n")
    return series, tide


def test_acquisition_survives_renaming_refitting_and_clock_correction(tmp_path):
    root = tmp_path / "North"
    series = write_session(root)
    for j in range(4):
        write_drop(
            series / f"SingleDrop{j + 1:03}", elapsed=10 * j, gravity=GRAVITY + j * 1e-7
        )
    first = GABLProject.load(tmp_path)
    original = first.acquisition
    root.rename(tmp_path / "Renamed")
    second = GABLProject.load(tmp_path, timezone=2.5)

    assert first.inventory.time.iloc[0] != second.inventory.time.iloc[0]
    assert original.drop_ids != second.acquisition.drop_ids
    assert original.id == second.acquisition.id
    first.proc_drops(progress=False)
    second.proc_drops(before=4, after=3, progress=False)
    left = first.reprocess().snapshot()
    right = second.reprocess().snapshot()

    assert left.acquisition == original
    assert right.acquisition.id == original.id
    assert len(right.acquisition.overlap(original)) == 4
    with pytest.raises(ValueError, match="same fitted"):
        left.estimate().compare(right.estimate())
    right.save(tmp_path / "refit")
    restored = GABLRevision.load(tmp_path / "refit")
    assert restored.acquisition == right.acquisition
    assert restored.replay().matches


def test_failed_robust_fit_preserves_drops_and_light_sampling(
    tmp_path, short_session, monkeypatch
):
    project = GABLProject.load(tmp_path)
    raw = project.get_drops(accepted=False)
    times = [drop.time.copy() for drop in raw]
    original_fit = FreeFallDrop.fit

    def fail_second(drop, **kwargs):
        if drop._meta["nn"] == 2:
            raise RuntimeError("did not converge")
        return original_fit(drop, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(FreeFallDrop, "fit", fail_second)
        with pytest.raises(RuntimeError, match=r"series 1, drop 2.*did not converge"):
            project.proc_drops(before=2, model="RLM", progress=False)

    assert project.data.empty
    assert project.get_drops(accepted=False) == raw
    for drop, original in zip(raw, times, strict=True):
        np.testing.assert_array_equal(drop.time, original)

    project.proc_drops(model="OLS", progress=False)
    assert project.metadata("c_dop")["schema"] == "esd"


def test_historical_poles_restore_without_tables(tmp_path, monkeypatch):
    write_series(tmp_path)
    tide = tmp_path / "tide.dat"
    tide.write_text("20250101 120000 400 100 20\n20250101 121500 400 100 20\n")
    project = process_project(tmp_path, tide=tide, prolet_ocean="embedded")
    path = tmp_path / "poles.gabl"
    project.snapshot().save(path)

    for name in ("IERS_A_FILE", "IERS_B_FILE"):
        monkeypatch.setattr(astropy_iers_data, name, str(tmp_path / "missing"))
    restored = GABLRevision.load(path).project

    for column in ("xp", "yp", "c_polar"):
        np.testing.assert_array_equal(restored.data[column], project.data[column])
    for column in ("xp", "yp"):
        assert restored.metadata(column) == project.metadata(column)
        assert set(restored.metadata(column)["inputs_sha256"]) == {"iers_b"}


def test_robust_gravity_and_screening(tmp_path):
    write_series(tmp_path)
    tide = tmp_path / "tide.dat"
    tide.write_text("20250101 120000 400 100 20\n20250101 121500 400 100 20\n")

    project = process_project(
        tmp_path,
        tide=tide,
        prolet_ocean="embedded",
        polar_model="iers",
        ellipsoidal_height=280,
        drop_model="RLM",
    )

    # Reference from fitting OLS residuals in nm with a coefficient test.
    # Compare the accepted raw gravity mean independently of tide and pole data.
    rows = project.data
    assert rows.loc[~rows.accepted, "nn"].tolist() == sorted(OUTLIERS)
    assert abs(rows.loc[rows.accepted, "g"].mean() - 980999994.809772) < 0.0001
    assert project.occupation.final.accepted.item() == 77
    assert project.metadata("c_dop")["schema"] == "est"


@pytest.mark.parametrize("model", ["OLS", "RLM"])
def test_large_initial_trim_keeps_the_correct_crossings(tmp_path, short_session, model):
    series, tide = short_session
    time, distance, meta = read_binary_drop(series / "SingleDrop001", dist_ivals=True)

    project = process_project(
        tmp_path,
        tide=tide,
        prolet_ocean="embedded",
        polar_model="iers",
        ellipsoidal_height=280,
        tdb=3000,
        tda=10,
        drop_model=model,
    )

    first = project.get_drops(accepted=False)[0]
    assert project.data.index[0] == meta["time"]
    np.testing.assert_array_equal(first.model.time, time[3000:-10] - time[3000])
    np.testing.assert_array_equal(first.model.distance, distance[3000:-10])
    assert first.results["drop_duration"] == time[-11] - time[3000]
    expected = "esd" if model == "OLS" else "est"
    assert project.metadata("c_dop")["schema"] == expected
    assert project.occupation.final.accepted.item() == 3
    assert np.isfinite(project.occupation.final.err.item())

    tide.unlink()
    (series / "SingleDrop001").unlink()
    state = project.fitted_state()
    fit = state.fit_for(state.inventory.id.iloc[0])
    assert state.inventory.source.iloc[0].endswith("SingleDrop001")
    assert state.settings["before"] == 3000 and state.settings["after"] == 10
    assert state.settings["model"] == model
    assert state.corrections["c_polar"]["kind"] == "iers"
    assert state.corrections["c_dop"]["constants"]["schema"] == expected
    assert (
        state.corrections["c_tide"]["value"].attrs
        == project.corrections["c_tide"][0].attrs
    )
    assert fit.time_offset == time[3000]
    np.testing.assert_array_equal(fit.time, first.model.time)
    np.testing.assert_array_equal(fit.distance, first.model.distance)
    np.testing.assert_array_equal(fit.residuals, first.stats_results.resid)
    np.testing.assert_array_equal(fit.covariance, first.stats_results.cov_params())
    if model == "RLM":
        assert fit.history["iteration"] == first.stats_results.fit_history["iteration"]
        np.testing.assert_array_equal(fit.weights, first.stats_results.weights)
    else:
        assert fit.history is fit.weights is None

    path = tmp_path / "retained.gabl"
    state.save(path)
    recovered = type(state).load(path)
    saved = recovered.fit_for(fit.id)
    np.testing.assert_array_equal(saved.covariance, fit.covariance)
    np.testing.assert_array_equal(saved.residuals, fit.residuals)
    assert saved.time_offset == fit.time_offset
    assert recovered.inventory.source.tolist() == state.inventory.source.tolist()
    assert (
        recovered.corrections["c_tide"]["value"].attrs
        == state.corrections["c_tide"]["value"].attrs
    )
    if model == "RLM":
        assert saved.history["iteration"] == fit.history["iteration"]
        np.testing.assert_array_equal(saved.weights, fit.weights)


@pytest.mark.parametrize("model", ["OLS", "RLM"])
def test_resume_trimmed_native_fits_after_moving_inputs(tmp_path, short_session, model):
    series, tide = short_session
    project = process_project(
        tmp_path,
        tide=tide,
        prolet_ocean="replay",
        polar_model="iers",
        ellipsoidal_height=280,
        tdb=20,
        tda=10,
        drop_model=model,
    )
    original = project.snapshot()
    path = tmp_path / "original.gabl"
    original.save(path)
    tide.unlink()
    (series / "SingleDrop001").unlink()

    restored = GABLRevision.load(path)
    working = restored.project
    key = working.inventory.id.iloc[0]
    fit = working.fit_for(key)
    initial = project.fit_for(key)
    pd.testing.assert_frame_equal(
        working.inventory, project.inventory, check_exact=True
    )
    np.testing.assert_array_equal(fit.stats_results.resid, initial.stats_results.resid)
    if model == "RLM":
        np.testing.assert_array_equal(
            fit.stats_results.weights, initial.stats_results.weights
        )
    assert working.fitted_state().settings == project.fitted_state().settings
    assert working.metadata("c_dop") == project.metadata("c_dop")
    assert (
        working.corrections["c_tide"][0].attrs == project.corrections["c_tide"][0].attrs
    )
    updated = restored.revise_pressure(751 * u.mmHg, reason="Replacement")
    expected = original.revise_pressure(751 * u.mmHg, reason="Replacement")
    assert updated.gravity == expected.gravity
    assert (
        updated.estimate().compare(expected.estimate()).uncertainty_budget.std.magnitude
        == 0
    )


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (["--tdb", "-1"], "nonnegative"),
        (["--tdb", "3000", "--tda", "2699"], "at least 4 samples"),
    ],
)
def test_cli_invalid_trim_preserves_reports(tmp_path, capsys, options, message):
    series = write_session(tmp_path)
    write_drop(series / "SingleDrop001")
    tide = tmp_path / "tide.dat"
    tide.touch()
    report = tmp_path / "final.txt"
    report.write_text("previous result")
    args = [str(tmp_path), "--tide", str(tide), "--prolet-ocean", "embedded"]

    with pytest.raises(SystemExit) as error:
        gabl.main([*args, *options])

    assert error.value.code == 2
    assert message in capsys.readouterr().err
    assert report.read_text() == "previous result"
    assert not (tmp_path / "drops.txt").exists()


def test_explicit_station_overrides_apply_before_consistency_check(tmp_path):
    write_series(tmp_path / "first")
    write_series(tmp_path / "second")
    header = tmp_path / "second" / "seance.ini"
    header.write_text(
        header.read_text()
        .replace("Synthetic", "Other")
        .replace("Latitude=48", "Latitude=49")
    )

    project = GABLProject.load(tmp_path, add_to_meta={"station": "A", "lat": 48.5})
    project.proc_drops()

    assert project.data.seance.nunique() == 2
    assert project.data.station.unique().tolist() == ["A"]
    np.testing.assert_array_equal(project.data.lat, 48.5)


@pytest.fixture
def reports(monkeypatch):
    """Keep the full-precision project alongside the CLI's rounded reports."""
    projects = []
    report = GABLProject.report

    def capture_report(project):
        projects.append(project)
        report(project)

    monkeypatch.setattr(GABLProject, "report", capture_report)
    with pd.option_context("display.float_format", None):
        yield projects


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"tide_model": "unknown"}, "tide_model"),
        ({"drop_model": "unknown"}, "drop_model"),
        ({"light_sampling": "unknown"}, "light_sampling"),
        ({"mean_by": "epoch"}, "mean_by"),
        ({"sigma": 0}, "sigma"),
        ({"prolet_ocean": None}, "prolet-ocean"),
        ({"ocean_blq": "tide.dat"}, "requires --prolet-ocean separate"),
    ],
)
def test_process_project_rejects_conflicts_before_fitting(
    tmp_path, monkeypatch, capsys, options, message
):
    monkeypatch.chdir(tmp_path)
    Path("tide.dat").touch()
    settings = {"tide": "tide.dat", "prolet_ocean": "embedded", **options}

    with pytest.raises(ValueError, match=message):
        process_project(tmp_path, **settings)

    assert capsys.readouterr() == ("", "")
    assert list(tmp_path.iterdir()) == [tmp_path / "tide.dat"]


def test_light_sampling_and_historical_replay(tmp_path, short_session, reports, capsys):
    _, tide = short_session
    settings = dict(
        tide=tide, prolet_ocean="embedded", polar_model="iers", ellipsoidal_height=280
    )
    current = process_project(tmp_path, **settings)
    replay = process_project(tmp_path, light_sampling="est", **settings)

    # Three equal-distance falls with 0.45 m/s initial speed. The two
    # reductions differ only in c_dop and the corrected gravity.
    rows, old = current.data, replay.data
    pd.testing.assert_frame_equal(
        rows.drop(columns=["c_dop", "g_result"]),
        old.drop(columns=["c_dop", "g_result"]),
        check_exact=True,
    )
    np.testing.assert_allclose(rows.c_dop, -16.618189, rtol=0, atol=1e-6)
    np.testing.assert_allclose(old.c_dop, -15.776534, rtol=0, atol=1e-6)
    np.testing.assert_allclose(
        rows.g_result - old.g_result, rows.c_dop - old.c_dop, rtol=0, atol=1e-6
    )
    shift = (
        current.occupation.final.g_result.item()
        - replay.occupation.final.g_result.item()
    )
    assert shift == pytest.approx(-0.841655, abs=1e-6)

    # The command-line selection overrides the project file.
    config = tmp_path / "gabl.ini"
    config.write_text(
        "[ProjectParams]\ntide = tide.dat\nprolet_ocean = embedded\n"
        "polar_model = iers\nellipsoidal_height = 280\nlight_sampling = esd\n"
    )
    gabl.main([str(tmp_path), "-c", str(config), "--light-sampling", "est"])
    (reported,) = reports
    assert "c_dop uses EST sampling." in capsys.readouterr().err
    pd.testing.assert_frame_equal(reported.data, old, check_exact=True)


@pytest.mark.parametrize("schema", ["esd", "est"])
def test_light_sampling_survives_input_edits(tmp_path, short_session, schema):
    project = GABLProject.load(tmp_path)
    project.proc_drops(light_sampling=schema, progress=False)
    original = project.data.c_dop.copy()

    # A column with the same name as the schema must not become an input.
    project.add_quantity_column(schema, np.ones(3) * u.s)
    project.add_quantity_column("v0", project.quantity("v0") + 0.1 * u.m / u.s)

    assert (project.data.c_dop < original).all()
    assert project.metadata("c_dop") == {
        "effect": "finite_speed_of_light",
        "schema": schema,
        "beam_splitter_above": False,
    }


def test_reprocess_reports_pressure_in_native_units(
    tmp_path, short_session, monkeypatch
):
    _, tide = short_session
    original = process_project(
        tmp_path,
        tide=tide,
        prolet_ocean="embedded",
        polar_model="iers",
        ellipsoidal_height=280,
    )
    revised = original.copy()
    pressure = revised.quantity("pres") + 2 * u.mmHg

    revised.add_quantity_column("pres", pressure.to(u.hPa))
    revised.reprocess()

    # The default 0.3 µGal/mmHg gives +0.6 µGal. Allow for rounding
    # the full gravity estimates near 981 million µGal before subtraction.
    change = (
        revised.occupation.final.g_result.item()
        - original.occupation.final.g_result.item()
    )
    assert change == pytest.approx(0.6, rel=0, abs=1e-6)
    assert revised.quantity("pres").units == u.hPa
    assert revised.group_means.pres.item() == pytest.approx(752, rel=0, abs=1e-12)

    monkeypatch.chdir(tmp_path)
    with pd.option_context("display.float_format", None):
        revised.report()
    final = pd.read_csv("final.txt", sep=r"\s+", index_col=0)
    assert final.pres.item() == 752


@pytest.mark.parametrize("model", ["OLS", "RLM"])
def test_revised_pressure_matches_fresh_occupation(tmp_path, monkeypatch, model):
    data = tmp_path / "data"
    first = write_session(data)
    second = data / "Series002"
    second.mkdir()
    tide = tmp_path / "tide.dat"
    tide.write_text("20250101 120000 400 100 20\n20250101 121500 400 100 20\n")

    def reduce_files(pressures):
        for i, pressure in enumerate(pressures):
            series = first if i < 4 else second
            write_drop(
                series / f"SingleDrop{i % 4 + 1:03}",
                gravity=GRAVITY + i * 1e-8,
                elapsed=10 * i,
                pressure=pressure,
            )

        return process_project(
            data,
            tide=tide,
            prolet_ocean="separate",
            polar_model="iers",
            ellipsoidal_height=280,
            drop_model=model,
            baro_factor=0.5,
            sigma=2.25,
            reject_by="seance",
            mean_by="azimuth",
        )

    # Move the +40 mmHg offset to a different series. At 2.25 sigma the
    # session rejects it, but neither four-drop series could do so alone.
    recorded = np.array([750.0] * 7 + [790.0])
    replacement = np.array([792.0] + [752.0] * 7)
    original = reduce_files(recorded)
    fresh = reduce_files(replacement)
    before = original.drop_results
    revised = original.copy()
    fits = revised.get_drops(accepted=False)
    monkeypatch.chdir(tmp_path)

    revised.add_quantity_column("pres", replacement * u.mmHg)
    assert revised.occupation is None
    assert revised.drop_contributions is None
    assert revised.correction_summary is None
    with (
        patch.object(FreeFallDrop, "fit", side_effect=AssertionError("refit")),
        patch.object(GABLProject, "load", side_effect=AssertionError("reload")),
        patch.object(
            GABLProject, "_update_correction", side_effect=AssertionError("refresh")
        ),
    ):
        assert revised.reprocess() is revised
        contributions = revised.drop_contributions
        summary = revised.correction_summary

    assert not list(tmp_path.glob("*.txt"))
    assert revised.get_drops(accepted=False) == fits
    pd.testing.assert_frame_equal(original.drop_results, before, check_exact=True)
    after = revised.drop_results
    assert before.loc[~before.accepted, "id"].item() == ("data", 2, 4)
    assert after.loc[~after.accepted, "id"].item() == ("data", 1, 1)
    # At fixed elevation the normal pressure cancels. Allow roundoff in
    # the pressure conversion and subtraction of corrections, in µGal.
    np.testing.assert_allclose(
        after.c_atm - before.c_atm, 0.5 * (replacement - recorded), rtol=0, atol=1e-12
    )
    pd.testing.assert_frame_equal(after, fresh.drop_results, check_exact=True)
    pd.testing.assert_frame_equal(
        contributions, fresh.drop_contributions, check_exact=True
    )
    pd.testing.assert_series_equal(summary, fresh.correction_summary, check_exact=True)
    assert contributions.loc[contributions.weight == 0, "id"].item() == ("data", 1, 1)
    assert original.drop_contributions.loc[~before.accepted, "weight"].item() == 0
    pd.testing.assert_frame_equal(
        revised.group_means, fresh.group_means, check_exact=True
    )
    assert revised.occupation.seances is fresh.occupation.seances is None
    for name in ("azimuths", "directions", "final"):
        pd.testing.assert_frame_equal(
            getattr(revised.occupation, name),
            getattr(fresh.occupation, name),
            check_exact=True,
        )

    with pd.option_context("display.float_format", None):
        revised.report()
        reports = {path: path.read_bytes() for path in tmp_path.glob("*.txt")}
        fresh.report()
    assert len(reports) == 4
    for path, contents in reports.items():
        assert path.read_bytes() == contents


def test_process_project_and_cli_share_the_same_reduction(
    tmp_path, monkeypatch, capsys, reports
):
    # Each series has a different mean. Screen them separately, then
    # average all accepted drops in the session with equal weights.
    data = tmp_path / "data"
    first = write_session(data)
    second = data / "Series002"
    second.mkdir()
    for number in range(1, 13):
        for series, shift in [(first, 0), (second, 100)]:
            offset = number + shift
            if series == second and number == 3:
                offset += 100
            write_drop(
                series / f"SingleDrop{number:03}",
                gravity=GRAVITY + offset * 1e-8,
                elapsed=shift + number,
            )

    monkeypatch.chdir(tmp_path)
    tide = tmp_path / "tide.dat"
    tide.write_text("20250101 100000 400 100 20\n20250101 121500 400 100 20\n")
    original = set(tmp_path.rglob("*"))
    notes = []

    project = process_project(
        "data",
        tide="tide.dat",
        prolet_ocean="separate",
        polar_model="iers",
        ellipsoidal_height=280,
        timezone=1.5,
        baro_factor=0.4,
        sigma=2.5,
        mean_by="seance",
        notify=notes.append,
    )

    assert Path.cwd() == tmp_path
    assert set(tmp_path.rglob("*")) == original
    assert not reports
    assert capsys.readouterr() == ("", "")
    assert notes == [
        "PROLET BODY declared to exclude ocean loading.",
        "c_dop uses ESD sampling.",
        "c_polar uses final IERS data.",
        "Incomplete N-S pair. Only N contributes.",
    ]
    assert project.group_means.index.names == ["azimuth", "seance"]
    assert len(project.group_means) == 1
    rows = project.data
    rejected = rows.loc[~rows.accepted, ["series", "nn"]]
    assert rejected.values.tolist() == [[2, 3]]
    assert len(project.get_drops()) == 23
    assert len(project.get_drops(accepted=False)) == 24

    inventory = project.inventory
    assert len(inventory) == 24
    results = project.drop_results
    rejected_id = results.loc[~results.accepted, "id"].item()
    assert rejected_id == ("data", 2, 3)
    assert (
        inventory.loc[inventory.id == rejected_id, "source"].item()
        == "Series002/SingleDrop003"
    )

    accepted = rows.loc[rows.accepted, "g_result"]
    final = project.occupation.final.iloc[0]
    assert final.g_result == pytest.approx(accepted.mean(), rel=0, abs=1e-6)
    assert final.err == pytest.approx(accepted.sem(), rel=0, abs=1e-6)

    config = tmp_path / "gabl.ini"
    config.write_text(
        "[ProjectParams]\ntide = tide.dat\nprolet_ocean = separate\n"
        "polar_model = iers\nellipsoidal_height = 280\ntimezone = 1.5\n"
        "baro_factor = 0.4\nsigma = 3.0\nmean_by = seance\n"
    )
    gabl.main(["data", "-c", str(config), "--sigma", "2.5", "--plot-residuals"])

    (reported,) = reports
    assert Path.cwd() == tmp_path
    assert (data / "plot" / "n_data.png").is_file()
    assert (data / "final.txt").is_file()
    output = capsys.readouterr()
    assert not output.out
    assert output.err.endswith("\n".join(notes) + "\n")
    pd.testing.assert_frame_equal(reported.data, rows, check_exact=True)
    pd.testing.assert_frame_equal(
        reported.group_means, project.group_means, check_exact=True
    )
    for name in ("seances", "azimuths", "directions", "final"):
        pd.testing.assert_frame_equal(
            getattr(reported.occupation, name),
            getattr(project.occupation, name),
            check_exact=True,
        )
    assert reported.occupation.t_test == project.occupation.t_test

    project.filter()
    assert project.group_means is None
    assert project.occupation is None


def test_cli_short_azimuth_keeps_every_drop(tmp_path, reports):
    for name, offset in [("North", 0), ("South", 10)]:
        series = write_session(tmp_path / name, name)
        for nn in range(1, 5):
            write_drop(
                series / f"SingleDrop{nn}",
                gravity=GRAVITY + (offset + nn) * 1e-8,
                elapsed=10 * (offset + nn),
            )

    args = [
        str(tmp_path),
        "--tide-model",
        "pygtide",
        "--polar-model",
        "iers",
        "--ellipsoidal-height",
        "280",
    ]
    gabl.main(args)
    original = (tmp_path / "final.txt").read_bytes()
    header = tmp_path / "South" / "seance.ini"
    header.write_text(header.read_text().replace("SeanceName=South", "SeanceName=S"))
    gabl.main(args)

    assert (tmp_path / "final.txt").read_bytes() == original
    for project in reports:
        final = project._set._final.iloc[0]
        assert final.accepted == project.data.accepted.sum() == 8
        assert final.rejected == 0
        assert final.azimuths == 2


@pytest.mark.parametrize(("start", "end"), [("120001", "121310"), ("120000", "121309")])
def test_cli_prolet_must_bracket_every_drop(tmp_path, capsys, start, end):
    write_series(tmp_path)
    path = tmp_path / "tide.dat"
    path.write_text(f"20250101 {start} 110 100 10\n20250101 {end} 120 100 20\n")

    with pytest.raises(SystemExit) as error:
        gabl.main([str(tmp_path), "--tide", str(path), "--prolet-ocean", "embedded"])

    assert error.value.code == 2
    assert "cover all UTC drop times" in capsys.readouterr().err
    assert not (tmp_path / "drops.txt").exists()


@pytest.mark.parametrize(
    ("tide", "pole", "use_file", "prolet_ocean"),
    [
        ("prolet", "legacy", True, "replay"),
        ("prolet", "iers", True, "separate"),
        ("prolet", "legacy", True, "embedded"),
        ("pygtide", "legacy", True, None),
        ("pygtide", "iers", True, None),
        ("pygtide", "iers", False, None),
    ],
)
def test_cli_correction_sources(
    tmp_path, monkeypatch, capsys, reports, tide, pole, use_file, prolet_ocean
):
    write_series(tmp_path / "data")
    monkeypatch.chdir(tmp_path)
    # Keep the combined column distinct so using it in either term is visible.
    Path("tide.dat").write_text(
        "20250101 100000 400 100 20\n20250101 121500 400 100 20\n"
    )

    args = ["data"]
    if use_file:
        args += ["--tide", "tide.dat"]
    if prolet_ocean:
        args += ["--prolet-ocean", prolet_ocean]
    if tide == "pygtide":
        args += ["--tide-model", "pygtide"]
    if pole == "iers":
        args += ["--polar-model", "iers"]
    elif tide == "pygtide":
        args += ["--polar-iers", "predicted"]
    if tide == "pygtide" or pole == "iers":
        args += ["--ellipsoidal-height", "280", "--timezone", "1.5"]
    if tide == "pygtide" and pole == "iers" and use_file:
        args += ["--tide-iers", "rapid", "--polar-iers", "predicted"]

    gabl.main(args)

    (project,) = reports
    rows = project.data
    assert Path.cwd() == tmp_path
    assert (tmp_path / "data" / "final.txt").is_file()
    assert len(rows) == 80
    assert rows.index[0] == datetime(2025, 1, 1, 12) - pd.Timedelta(
        hours=1.5 if "--timezone" in args else 0
    )
    np.testing.assert_array_equal(rows.height, 250)

    if tide == "prolet":
        np.testing.assert_array_equal(rows.c_tide, -10)
    else:
        assert project.corrections["c_tide"][0] is corrections.solid_earth_tide
        assert project.metadata("c_tide")["ellipsoidal_height_m"] == 280
        policy = "rapid" if "--tide-iers" in args else "final"
        assert project.corrections["c_tide"][1]["earth_orientation"] == policy
    if pole == "legacy":
        # C04 at the UTC midnights of 1 and 2 January 2025, in arcseconds.
        fraction = (rows.index - pd.Timestamp("2025-01-01")) / pd.Timedelta(days=1)
        for name, start, end in (
            ("xp", 0.144115, 0.142956),
            ("yp", 0.305105, 0.305005),
        ):
            np.testing.assert_allclose(
                rows[name], start + fraction * (end - start), atol=1e-12, rtol=0
            )
            metadata = project.metadata(name)
            assert metadata["earth_orientation"]["status"] == "final"
            assert metadata["earth_orientation_policy"] == (
                "predicted" if tide == "pygtide" else "final"
            )
            assert set(metadata["inputs_sha256"]) == {"iers_b"}
    else:
        assert project.corrections["c_polar"][0] is corrections.polar_motion
        policy = "predicted" if "--polar-iers" in args else "final"
        assert project.corrections["c_polar"][1]["earth_orientation"] == policy
        assert project.metadata("c_polar")["earth_orientation"]["status"] == "final"

    output = capsys.readouterr().err
    assert "Incomplete N-S pair. Only N contributes." in output
    assert "c_polar uses final IERS data." in output
    assert project._set._final.azimuths.item() == 1
    assert ("Ocean loading omitted" in output) == (not use_file)
    assert ("may count ocean loading twice" in output) == (prolet_ocean == "replay")
    separate = use_file and prolet_ocean != "embedded"
    assert ("c_ocean" in rows) == separate
    report = json.loads(Path("data/ocean_loading.json").read_text(encoding="utf-8"))
    assert report["body_tide"]["source"] == tide
    if tide == "prolet":
        assert report["body_tide"]["ocean_loading"] == prolet_ocean
    if separate:
        np.testing.assert_array_equal(rows.c_ocean, -2)
        assert report["source"] == "prolet"
        assert report["component"] == "ocean"
        digest = sha256(Path("tide.dat").read_bytes()).hexdigest()
        assert report["source_sha256"] == {"prolet": digest}
    else:
        assert report["source"] == "omitted"
        assert "source_sha256" not in report
    expected = (
        rows.g + rows.c_polar + rows.c_vac + rows.c_atm + rows.c_dop + rows.c_tide
    )
    if separate:
        expected -= 2
    np.testing.assert_array_equal(rows.g_result, expected)


BLQ_HEADER = """$$ Ocean loading gravity
$$ COLUMN ORDER: M2 S2 N2 K2 K1 O1 P1 Q1 Mf Mm Ssa
$$ AMPLITUDES (nm/s2)
$$ PHASES (degrees)
$$ Ocean tide model: Synthetic atlas
$$ Water mass policy: wet
$$ END HEADER
"""
BLQ_SITE = """  Site A
$$ Site A, GRAV lon/lat: 15 48 249.7
  0 20 0 0 0 0 0 0 0 0 0
  720 90 720 720 720 720 720 720 720 720 720
"""
BLQ_TEN = """  Site A
$$ Site A, GRAV lon/lat: 15 48 250
  1 2 3 4 5 6 7 8 9 10 0
  12 34 56 78 91 112 134 156 178 194 720
"""
BLQ_EIGHT = BLQ_TEN.replace("9 10 0", "0 0 0").replace("178 194 720", "720 720 720")


def test_cli_reports_with_and_without_ocean_loading(tmp_path):
    data = tmp_path / "sessions"
    write_series(data)
    blq = tmp_path / "station.blq"
    blq.write_text(BLQ_HEADER + BLQ_TEN)
    args = [
        str(data),
        "--tide-model",
        "pygtide",
        "--polar-model",
        "iers",
        "--ellipsoidal-height",
        "295",
    ]

    gabl.main(args)
    baseline = pd.read_fwf(data / "drops.txt", skiprows=[1])
    gabl.main([*args, "--ocean-blq", str(blq)])
    loaded = pd.read_fwf(data / "drops.txt", skiprows=[1])
    report = json.loads((data / "ocean_loading.json").read_text(encoding="utf-8"))

    assert "c_ocean" not in baseline
    assert report["source"] == "blq"
    assert report["body_tide"]["source"] == "pygtide"
    assert report["requested_admittance"] == "auto"
    assert report["admittance"] == "full"
    assert report["line_count"] == 342
    assert report["ssa_inferred"]
    assert report["earth_orientation"]["status"] == "final"
    assert len(loaded) == report["drop_count"] == 80
    assert loaded.accepted.sum() == 80 - len(OUTLIERS)
    pd.testing.assert_series_equal(loaded.accepted, baseline.accepted)
    pd.testing.assert_series_equal(loaded.g, baseline.g)

    # Each report rounds gravity independently to 0.01 µGal.
    epochs = Epoch.from_iso(
        ["2025-01-01T" + clock for clock in loaded.time], scale="utc"
    )
    site = read_blq(blq).gravity_harmonics()
    expected = ocean_loading(epochs, site, admittance="full").quantity.magnitude
    np.testing.assert_allclose(loaded.c_ocean, expected, atol=0.005, rtol=0)
    np.testing.assert_allclose(
        loaded.g_result - baseline.g_result, expected, atol=0.01, rtol=0
    )


@pytest.mark.parametrize("body", ["prolet", "pygtide"])
def test_cli_predicts_blq_gravity_at_each_drop(tmp_path, capsys, reports, body):
    data = tmp_path / "data"
    write_series(data)
    blq = tmp_path / "station.blq"
    args = [
        str(data),
        "--ocean-blq",
        str(blq),
        "--ocean-recorded-elevation",
        "250",
        "--polar-model",
        "iers",
        "--ellipsoidal-height",
        "280",
        "--timezone",
        "1.5",
    ]

    if body == "prolet":
        # The file's Ocean and combined columns must both be ignored.
        tide = tmp_path / "tide.dat"
        tide.write_text("20250101 100000 400 100 300\n20250101 121500 400 100 300\n")
        other = BLQ_SITE.replace("Site A", "Site B").replace("15 48", "11 47")
        blq.write_text(BLQ_HEADER + other + BLQ_SITE)
        args += [
            "--tide",
            str(tide),
            "--prolet-ocean",
            "separate",
            "--ocean-station",
            "Site A",
            "--ocean-iers",
            "rapid",
        ]
    else:
        blq.write_text(BLQ_HEADER + BLQ_SITE.replace(" 249.7", ""))
        args += [
            "--tide-model",
            "pygtide",
            "--ocean-height",
            "249.7",
            "--tide-iers",
            "predicted",
        ]

    gabl.main(args)

    (project,) = reports
    rows = project.data
    provider, options = project.corrections["c_ocean"]
    assert provider is corrections.ocean_loading
    assert options["earth_orientation"] == ("rapid" if body == "prolet" else "final")
    assert options["admittance"] == "auto"
    assert rows.index[0] == datetime(2025, 1, 1, 10, 30)
    np.testing.assert_array_equal(rows.height, 250)

    # S2 has a 90° Greenwich lag and 20 nm/s² upward amplitude. Its
    # correction is +2 sin(G) µGal, with G increasing twice per UT1 day.
    epochs = project.time
    # UT1 minus UTC in seconds from C04 for 1 and 2 January 2025.
    fraction = (rows.index - pd.Timestamp("2025-01-01")) / pd.Timedelta(days=1)
    dut1 = 0.0463221 + fraction.to_numpy() * (0.0464717 - 0.0463221)
    ut1 = (epochs.jd1 - 2400000.5) + (epochs.jd2 + dut1 / 86400)
    expected = 2 * np.sin(4 * np.pi * (ut1 % 1))
    np.testing.assert_allclose(rows.c_ocean, expected, atol=2e-10, rtol=0)
    total = rows.g + rows.c_polar + rows.c_vac + rows.c_atm + rows.c_dop
    np.testing.assert_array_equal(rows.g_result, total + rows.c_tide + rows.c_ocean)
    accepted = rows.loc[rows.accepted]
    final = project._set._final.iloc[0]
    assert final.g_result == pytest.approx(accepted.g_result.mean(), rel=0, abs=1e-6)
    assert "c_ocean" in (data / "drops.txt").read_text().splitlines()[0].split()

    output = capsys.readouterr().err
    assert "BLQ station 'Site A'" in output and "Synthetic atlas" in output
    assert "water mass policy wet" in output
    assert project.metadata("c_ocean")["mass_policy"] == "wet"
    assert "waves S2." in output
    assert sha256(blq.read_bytes()).hexdigest() in output
    assert "c_ocean uses final IERS data" in output
    assert "Ocean loading omitted" not in output
    report = json.loads((data / "ocean_loading.json").read_text(encoding="utf-8"))
    assert report["source"] == "blq"
    assert report["point"] == "Site A"
    assert report["mass_policy"] == "wet"
    assert report["constituents"] == ["S2"]
    assert report["requested_admittance"] == "auto"
    assert report["admittance"] == "off"
    assert "Automatic ocean admittance selected off." in output
    assert report["earth_orientation_policy"] == options["earth_orientation"]
    assert report["earth_orientation"]["status"] == "final"
    assert report["body_tide"]["source"] == body
    if body == "prolet":
        np.testing.assert_array_equal(rows.c_tide, -10)
        assert "BODY declared to exclude ocean loading" in output
        assert report["body_tide"]["component"] == "body"
        assert report["body_tide"]["ocean_loading"] == "separate"
    else:
        assert project.corrections["c_tide"][0] is corrections.solid_earth_tide


@pytest.mark.parametrize(
    ("waves", "requested", "mode", "count"),
    [
        (BLQ_EIGHT, None, "short", 263),
        (BLQ_TEN, "short", "short", 265),
        (BLQ_TEN, "full", "full", 342),
    ],
    ids=["auto-eight", "explicit-short", "explicit-full"],
)
def test_cli_expands_blq_once_per_drop(
    tmp_path, capsys, reports, waves, requested, mode, count
):
    data = tmp_path / "data"
    write_series(data)
    blq = tmp_path / "station.blq"
    blq.write_text(BLQ_HEADER + waves)
    station = read_blq(blq).gravity_harmonics()
    tide = tmp_path / "tide.dat"
    tide.write_text("20250101 120000 120 100 20\n20250101 121500 120 100 20\n")

    args = [
        str(data),
        "--tide",
        str(tide),
        "--prolet-ocean",
        "separate",
        "--ocean-blq",
        str(blq),
        "--ocean-iers",
        "rapid",
        "--polar-model",
        "iers",
        "--ellipsoidal-height",
        "280",
    ]
    if requested is not None:
        args += ["--ocean-admittance", requested]

    gabl.main(args)

    (project,) = reports
    expected = ocean_loading(project.time, station, admittance=mode).quantity
    rows = project.data
    np.testing.assert_allclose(rows.c_ocean, expected.magnitude, atol=1e-12, rtol=0)
    total = rows.g + rows.c_polar + rows.c_vac + rows.c_atm + rows.c_dop
    np.testing.assert_array_equal(rows.g_result, total + rows.c_tide + rows.c_ocean)
    assert project.corrections["c_ocean"][1]["earth_orientation"] == "rapid"
    assert project.metadata("c_ocean")["line_count"] == count

    report = json.loads((data / "ocean_loading.json").read_text(encoding="utf-8"))
    assert report["requested_admittance"] == (requested or "auto")
    assert report["admittance"] == mode
    output = capsys.readouterr().err
    assert ("Automatic ocean admittance" in output) == (requested is None)
    assert f"Ocean admittance {mode}, {count} lines, HW1995" in output
    assert ("Ssa inferred" in output) == (mode == "full")

    project.refresh_corrections("c_ocean")
    np.testing.assert_allclose(
        project.data.c_ocean, expected.magnitude, atol=1e-12, rtol=0
    )


@pytest.fixture
def eot20_station(tmp_path, monkeypatch):
    """Prepare the same station through the atlas API and the otl CLI."""
    # Only the grid spacing differs from the provider layout.
    atlas = Path(__file__).parents[2] / "models/ocean_loading/data/ocean_tides.zip"
    monkeypatch.setattr(_eot20, "_LAT", np.linspace(-90, 90, 5))
    monkeypatch.setattr(_eot20, "_LON", np.linspace(0, 360, 9))

    station = eot20_harmonics(
        atlas,
        point="Synthetic",
        latitude_deg=48,
        longitude_deg=15,
        height_above_sea_m=249.7,
    )
    blq = tmp_path / "station.blq"
    otl.main(
        [
            "--model",
            "eot20",
            str(atlas),
            str(blq),
            "--station",
            "Synthetic",
            "--lat",
            "48",
            "--lon",
            "15",
            "--height",
            "249.7",
        ]
    )
    return station, blq


def _check_ocean_occupation(data, project, gravity, ocean, accepted):
    """Reduce accepted drops independently and check the rounded text reports."""
    series_number = np.repeat([1, 2], [80, 12])
    np.testing.assert_array_equal(project.data.series, series_number)
    np.testing.assert_array_equal(project.data.nn, np.r_[1:81, 1:13])
    np.testing.assert_array_equal(project.data.accepted, accepted)

    # Both series point north. Each mean has weight n / sample variance.
    groups = [accepted & (series_number == number) for number in (1, 2)]
    samples = [gravity[group] for group in groups]
    means = [sample.mean() for sample in samples]
    weights = [sample.size / sample.var(ddof=1) for sample in samples]
    occupation = np.average(means, weights=weights)
    loading = [ocean[group].mean() for group in groups]

    series = project._set._data
    np.testing.assert_allclose(series.c_ocean, loading, atol=1e-12, rtol=0)
    np.testing.assert_allclose(series.g_result, means, atol=1e-6, rtol=0)
    final = project._set._final.iloc[0]
    assert final.g_result == pytest.approx(occupation, abs=1e-6, rel=0)

    # The second header line names the index columns. Gravity is printed
    # to 0.01 µGal, including for drops excluded from the occupation.
    drops = pd.read_fwf(data / "drops.txt", skiprows=[1])
    sets = pd.read_fwf(data / "set.txt", skiprows=[1])
    summary = pd.read_csv(data / "final.txt", sep=r"\s+", index_col=0).iloc[0]

    np.testing.assert_array_equal(drops.accepted, accepted)
    np.testing.assert_allclose(drops.c_ocean, ocean, atol=0.005, rtol=0)
    np.testing.assert_allclose(drops.g_result, gravity, atol=0.005, rtol=0)
    np.testing.assert_allclose(sets.c_ocean, loading, atol=0.005, rtol=0)
    np.testing.assert_allclose(sets.g_result, means, atol=0.005, rtol=0)
    assert summary["set"] == 2
    assert summary.accepted == accepted.sum()
    assert summary.rejected == (~accepted).sum()
    assert summary.g_result == pytest.approx(occupation, abs=0.005, rel=0)


@pytest.mark.parametrize(
    ("requested", "mode", "lines", "endpoints"),
    [
        ("off", "off", 10, [3.402205193, 2.963370627]),
        ("short", "short", 265, [3.449894661, 2.772822017]),
        (None, "full", 342, [4.761694171, 4.153387921]),
    ],
    ids=["supplied", "short", "auto-full"],
)
def test_cli_eot20_to_gabl_occupation(
    tmp_path, reports, eot20_station, requested, mode, lines, endpoints
):
    station, blq = eot20_station
    data = tmp_path / "data"
    write_series(data)

    # A quiet second series spans the afternoon minimum. Its last drop
    # is 1 µGal low before correction. After loading it lies 2.66 sigma
    # from the mean with the supplied waves and 3.27 with admittance.
    second = data / "Series002"
    second.mkdir()
    for i in range(12):
        write_drop(
            second / f"SingleDrop{i + 1:03}",
            gravity=GRAVITY - 1e-8 if i == 11 else GRAVITY,
            elapsed=16_200 + 900 * i,
        )

    tide = tmp_path / "tide.dat"
    tide.write_text("20250101 100000 400 100 300\n20250101 180000 400 100 300\n")
    args = [
        str(data),
        "--tide",
        str(tide),
        "--prolet-ocean",
        "separate",
        "--ocean-blq",
        str(blq),
        "--ocean-recorded-elevation",
        "250",
        "--polar-model",
        "iers",
        "--ellipsoidal-height",
        "280",
        "--timezone",
        "1.5",
    ]
    if requested is not None:
        args += ["--ocean-admittance", requested]

    gabl.main(args)

    (project,) = reports
    rows = project.data
    utc = pd.date_range("2025-01-01 10:30", periods=80, freq="10s").append(
        pd.date_range("2025-01-01 15:00", periods=12, freq="15min")
    )
    np.testing.assert_array_equal(rows.index, utc)
    meta = project.metadata("c_ocean")
    assert meta["point"] == "Synthetic"
    assert (meta["latitude_deg"], meta["longitude_deg"]) == (48, 15)
    assert (meta["height_above_sea_m"], meta["recorded_elevation_m"]) == (249.7, 250)
    assert (meta["model"], meta["mass_policy"]) == ("EOT20 v1.0.0", "native")
    assert meta["earth_orientation"]["source"] == "IERS B"
    assert meta["requested_admittance"] == (requested or "auto")
    assert (meta["admittance"], meta["line_count"]) == (mode, lines)
    assert meta["source_sha256"]["blq"] == sha256(blq.read_bytes()).hexdigest()

    # The report separates the imported file, the preparation inputs
    # declared in its header and the tables used for this prediction.
    text = (data / "ocean_loading.json").read_text(encoding="utf-8")
    assert str(tmp_path) not in text
    report = json.loads(text)
    assert report["schema_version"] == 1
    assert report["source"] == "blq"
    assert report["instrument_minus_utc_hours"] == 1.5
    assert report["first_drop_utc"] == "2025-01-01T10:30:00Z"
    assert report["last_drop_utc"] == "2025-01-01T17:45:00Z"
    assert report["drop_count"] == len(utc)
    assert report["method"] == station.method
    assert report["declared_sha256"] == dict(station.source_sha256)
    assert report["source_sha256"] == {"blq": sha256(blq.read_bytes()).hexdigest()}
    assert "iers_b" in report["inputs_sha256"]
    assert ("hw1995_tab.txt" in report["inputs_sha256"]) == (mode != "off")
    assert report["ssa_inferred"] == (mode == "full")
    assert report["reports_sha256"] == {
        name: sha256((data / name).read_bytes()).hexdigest()
        for name in ("drops.txt", "set.txt", "seances.txt", "azimuths.txt", "final.txt")
    }
    for key, value in meta.items():
        assert report[key] == json.loads(json.dumps(value))

    # Compare every drop with the prediction before BLQ conversion. The
    # signed endpoints use the Greenwich cell's (3 - 4i) cm load per wave
    # index, a direct degree-16384 Legendre sum (0.025618573077615 µGal/cm
    # including attraction), pyTMD 3.1.0 and IERS B from astropy-iers-data
    # 0.2026.12.21.0.35.56.
    epochs = Epoch.from_datetime64(utc.to_numpy(), scale="utc")
    ocean = ocean_loading(epochs, station, admittance=mode).quantity.m_as(u.uGal)
    np.testing.assert_allclose(rows.c_ocean, ocean, atol=1e-12, rtol=0)
    np.testing.assert_allclose(rows.c_ocean.iloc[[0, -1]], endpoints, atol=2e-9, rtol=0)

    # Only PROLET BODY contributes. The BLQ replaces the file's Ocean term.
    np.testing.assert_array_equal(rows.c_tide, -10)
    base = rows.g + rows.c_polar + rows.c_vac + rows.c_atm + rows.c_dop
    gravity = base.to_numpy() - 10 + ocean
    np.testing.assert_allclose(rows.g_result, gravity, atol=1e-6, rtol=0)

    accepted = np.ones(len(utc), dtype=bool)
    accepted[np.array(list(OUTLIERS)) - 1] = False
    accepted[-1] = mode == "off"
    _check_ocean_occupation(data, project, gravity, ocean, accepted)


@pytest.mark.parametrize(
    ("site", "options", "message"),
    [
        (BLQ_SITE + BLQ_SITE.replace("Site A", "Site B"), [], "--ocean-station"),
        (BLQ_SITE, ["--ocean-station", "B"], "Unknown BLQ station"),
        (BLQ_SITE.replace(" 249.7", ""), [], "--ocean-height"),
        (BLQ_SITE, ["--ocean-height", "250"], "conflicts"),
        (BLQ_SITE, [], "Recorded elevation differs"),
        (BLQ_SITE.replace("15 48", "15 49"), [], "coordinates differ"),
        (BLQ_SITE, ["--ocean-admittance", "short"], "Missing waves"),
        (BLQ_EIGHT, ["--ocean-admittance", "full"], "MM, MF or SSA"),
    ],
)
def test_cli_blq_errors_leave_reports_untouched(
    tmp_path, capsys, site, options, message
):
    data = tmp_path / "data"
    write_series(data)
    blq = tmp_path / "station.blq"
    blq.write_text(BLQ_HEADER + site)
    tide = tmp_path / "tide.dat"
    tide.write_text("20250101 120000 120 100 20\n20250101 121500 120 100 20\n")

    args = [str(data), "--tide", str(tide), "--prolet-ocean", "separate"]
    with pytest.raises(SystemExit) as error:
        gabl.main([*args, "--ocean-blq", str(blq), *options])

    assert error.value.code == 2
    assert message in capsys.readouterr().err
    assert not list(data.glob("*.txt"))
    assert not (data / "ocean_loading.json").exists()


def test_cli_blq_preserves_the_station_check_across_sessions(tmp_path, capsys):
    # A second session with the same coordinates can still be a different point.
    write_series(tmp_path / "first")
    write_series(tmp_path / "second")
    header = tmp_path / "second" / "seance.ini"
    header.write_text(header.read_text().replace("Synthetic", "Other"))

    blq = tmp_path / "station.blq"
    blq.write_text(BLQ_HEADER + BLQ_SITE.replace("249.7", "250"))
    tide = tmp_path / "tide.dat"
    tide.write_text("20250101 120000 120 100 20\n20250101 121500 120 100 20\n")

    args = [str(tmp_path), "--tide", str(tide), "--prolet-ocean", "separate"]
    with pytest.raises(SystemExit) as error:
        gabl.main([*args, "--ocean-blq", str(blq)])

    assert error.value.code == 2
    assert "one GABL station" in capsys.readouterr().err
    assert not (tmp_path / "final.txt").exists()


def test_pressure_units_in_occupation(tmp_path):
    write_series(tmp_path)
    tide = tmp_path / "tide.dat"
    tide.write_text("20250101 120000 400 100 20\n20250101 121500 400 100 20\n")
    settings = dict(tide=tide, prolet_ocean="embedded")
    legacy = process_project(tmp_path, **settings)
    factor = 0.3 * u.uGal / u.hPa
    project = process_project(tmp_path, baro_factor=factor, **settings)
    revised = legacy.revise_pressure(baro_factor=factor)

    # Independent pressure in hPa at the session elevation of 250 m.
    reference = 1013.25 * (1 - 0.0065 * 250 / 288.15) ** 5.2559
    observed = legacy.data.pres * 1.33322387415
    expected = 0.3 * (observed - reference)
    np.testing.assert_array_equal(project.data.pres, legacy.data.pres)
    # Allow rounding in the pressure subtraction and conversions.
    np.testing.assert_allclose(project.data.c_atm, expected, atol=2e-12, rtol=0)
    np.testing.assert_allclose(
        legacy.data.c_atm, expected / 1.33322387415, atol=2e-12, rtol=0
    )
    pd.testing.assert_frame_equal(
        project.occupation.final, revised.occupation.final, check_exact=True
    )
    assert project.estimate().drop_ids == revised.estimate().drop_ids


@pytest.mark.parametrize(
    "factor",
    [
        True,
        np.nan,
        np.inf,
        u.Quantity(np.ma.array(0.4, mask=True), u.uGal / u.hPa),
        u.Quantity(np.array(True), u.uGal / u.hPa),
        1 * u.m,
        [0.3] * u.uGal / u.hPa,
    ],
)
def test_invalid_pressure_factor_before_loading(tmp_path, factor):
    with pytest.raises(ValueError, match="baro_factor"):
        process_project(tmp_path, tide_model="pygtide", baro_factor=factor)


def test_pressure_unit_overrides(tmp_path):
    config = tmp_path / "settings.ini"
    config.write_text("[ProjectParams]\nbaro_factor = 0.3uGal/hPa\n")
    args = ["data", "-c", str(config)]
    assert gabl._parse_args(args)[1].baro_factor == 0.3 * u.uGal / u.hPa
    for text in ("0.4", "0.4uGal/mmHg"):
        value = gabl._parse_args([*args, "--baro-factor", text])[1].baro_factor
        assert value == (0.4 if text == "0.4" else 0.4 * u.uGal / u.mmHg)
    with pytest.raises(SystemExit):
        gabl._parse_args([*args, "--baro-factor", "0.3hPa"])


def test_narrow_pressure_coefficient(tmp_path):
    write_series(tmp_path)
    tide = tmp_path / "tide.dat"
    tide.write_text("20250101 120000 400 100 20\n20250101 121500 400 100 20\n")
    value = np.float16(1e-6)
    factor = u.Quantity(value, u.m / u.s**2 / u.hPa)
    project = process_project(
        tmp_path, tide=tide, prolet_ocean="embedded", baro_factor=factor
    )

    # The conversion scale alone exceeds the binary16 range.
    expected = float(value) * 1e8 * 1.33322387415
    np.testing.assert_allclose(project.data.baro_factor, expected, rtol=1e-14, atol=0)


def test_andrews_session_reports(tmp_path, monkeypatch):
    data = tmp_path / "data"
    write_series(data)
    tide = tmp_path / "tide.dat"
    tide.write_text("20250101 120000 400 100 20\n20250101 121500 400 100 20\n")

    def forbid_occupation(*args, **kwargs):
        pytest.fail("Andrews sessions must bypass clipping and occupation averaging")

    monkeypatch.setattr(GABLProject, "reprocess", forbid_occupation)
    result = process_project(
        data, tide=tide, prolet_ocean="embedded", andrews_sessions=True
    )
    assert result.summary.used.item() == 80
    assert result.summary.drops.item() < 80

    config = tmp_path / "gabl.ini"
    config.write_text(
        "[ProjectParams]\ntide = tide.dat\nprolet_ocean = embedded\nandrews_sessions = yes\n"
    )
    args = [str(data), "-c", str(config)]
    with pytest.raises(SystemExit, match="2"):
        gabl.main([*args, "--plot-residuals"])
    assert not gabl._parse_args([*args, "--no-andrews-sessions"])[1].andrews_sessions
    gabl.main(args)

    assert not (data / "final.txt").exists()
    summary = pd.read_csv(data / "andrews_sessions.csv", index_col="seance")
    drops = pd.read_csv(data / "andrews_drops.csv", parse_dates=["time"])
    pd.testing.assert_frame_equal(summary, result.summary, rtol=0, atol=2e-7)
    pd.testing.assert_frame_equal(
        drops, result.drops, rtol=0, atol=2e-7, check_dtype=False
    )
    report = json.loads((data / "andrews_ocean_loading.json").read_text())
    assert report["body_tide"]["ocean_loading"] == "embedded"
    for name in ("andrews_sessions.csv", "andrews_drops.csv"):
        assert (
            report["reports_sha256"][name]
            == sha256((data / name).read_bytes()).hexdigest()
        )
