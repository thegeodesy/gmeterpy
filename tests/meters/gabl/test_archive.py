"""Offline inspection of self-contained GABL occupation files."""

import hashlib
import json
import zipfile

import numpy as np
import pandas as pd
import pytest

import gmeterpy.units as u
from gmeterpy.meters.freefall import FreeFallDrop
from gmeterpy.meters.gabl import GABLFittedState, GABLProject, GABLSet, _archive
from gmeterpy.models import Measurement, VerticalGravityProfile


def test_inspect_after_moving_without_processing(tmp_path, fitted_project, monkeypatch):
    profile = VerticalGravityProfile(
        [3, -304, 10], station="A", height_datum="pillar", height_range=(0, 1.4)
    )
    target = fitted_project.transfer(
        height=1.3 * u.m, profile=profile, height_datum="pillar"
    )
    trial = target.revise_screening(reject=("first", 1, 3), reason="motion")
    trial.data = trial.data.iloc[::-1].copy()
    state = trial.fitted_state()
    path = tmp_path / "result.gabl"
    state.save(path)
    moved = path.rename(tmp_path / "moved")

    def forbidden(*args, **kwargs):
        pytest.fail("Loading must only inspect stored data")

    monkeypatch.setattr(GABLProject, "load", forbidden)
    monkeypatch.setattr(GABLProject, "reprocess", forbidden)
    monkeypatch.setattr(GABLProject, "_evaluate_model", forbidden)
    monkeypatch.setattr(GABLSet, "proc", forbidden)
    monkeypatch.setattr(FreeFallDrop, "fit", forbidden)
    monkeypatch.setattr(np.linalg, "eigh", forbidden)
    recovered = GABLFittedState.load(moved)

    assert recovered.source_id == state.source_id
    assert recovered.transfer.profile._source_id == profile._source_id
    assert recovered.transfer == state.transfer
    assert recovered.units == state.units
    assert recovered.settings == state.settings
    assert recovered.column_metadata == state.column_metadata
    assert recovered.corrections == state.corrections
    assert recovered.drop_review.explanation.eq("motion").sum() == 1
    for name in ("inventory", "drop_review", "contributions", "group_means", "data"):
        pd.testing.assert_frame_equal(
            getattr(recovered, name), getattr(state, name), check_exact=True
        )
    for name in ("final", "azimuths", "directions", "seances"):
        pd.testing.assert_frame_equal(
            getattr(recovered.occupation, name),
            getattr(state.occupation, name),
            check_exact=True,
        )
    np.testing.assert_array_equal(recovered.fit_basis, state.fit_basis)
    for expected in state.fits:
        actual = recovered.fit_for(expected.id)
        assert actual.metadata == expected.metadata
        assert actual.results == expected.results
        for key in ("time", "distance", "residuals", "params", "bse", "covariance"):
            np.testing.assert_array_equal(getattr(actual, key), getattr(expected, key))


def test_archive_preserves_subsecond_times_and_missing_fields(tmp_path, fitted_project):
    index = fitted_project.data.index.as_unit("ns")
    fitted_project.data.index = index + pd.Timedelta(17, "ns")
    fitted_project.data["other"] = np.nan
    fitted_project.data["label"] = pd.Series(
        ["A", None] * 12, index=fitted_project.data.index, dtype=object
    )
    fitted_project.meta["epoch"] = np.datetime64("2025-01-01T00:00:01.123456789")
    fitted_project.meta["gradient"] = 300 * u.E
    fitted_project.meta["tag"] = ["inspect", 1, True, None, complex(1, 2)]
    state = fitted_project.reprocess().fitted_state()
    path = tmp_path / "example"

    state.save(path)
    recovered = GABLFittedState.load(path)

    pd.testing.assert_frame_equal(recovered.data, state.data, check_exact=True)
    assert recovered.metadata == state.metadata
    assert recovered.data.label.iloc[1] is None
    assert recovered.metadata["epoch"].dtype == np.dtype("datetime64[ns]")


def test_failed_overwrite_protects_the_last_result(
    tmp_path, fitted_project, monkeypatch
):
    state = fitted_project.fitted_state()
    path = tmp_path / "occupation"
    state.save(path)
    original = path.read_bytes()
    with pytest.raises(FileExistsError):
        state.save(path)
    with pytest.raises(TypeError, match="boolean"):
        state.save(path, overwrite="no")

    state.metadata["unsupported"] = lambda: None
    with pytest.raises(TypeError, match="Unsupported"):
        state.save(path, overwrite=True)
    del state.metadata["unsupported"]
    assert path.read_bytes() == original

    def fail(*args):
        raise OSError("interrupted write")

    with monkeypatch.context() as patch:
        patch.setattr(_archive.os, "replace", fail)
        with pytest.raises(OSError, match="interrupted"):
            state.save(path, overwrite=True)

    assert list(tmp_path.iterdir()) == [path]
    assert path.read_bytes() == original
    state.metadata["trial"] = True
    state.save(path, overwrite=True)
    assert GABLFittedState.load(path).metadata["trial"]


@pytest.mark.parametrize(
    "change", ["array", "manifest", "version", "unknown", "extra", "missing"]
)
def test_corruption_and_incompatible_files(tmp_path, fitted_project, change):
    path = tmp_path / "occupation"
    fitted_project.fitted_state().save(path)
    with zipfile.ZipFile(path) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}

    if change == "array":
        name = next(k for k, v in members.items() if k.startswith("arrays/") and v)
        members[name] = bytes([members[name][0] ^ 1]) + members[name][1:]
    elif change == "manifest":
        members["manifest.json"] += b" "
    elif change == "extra":
        members["unrelated"] = b""
    elif change == "missing":
        del members["manifest.json"]
    else:
        manifest = json.loads(members["manifest.json"])
        if change == "unknown":
            manifest["state"][1] = "UnknownRecord"
        else:
            manifest["version"] += 1
        raw = json.dumps(manifest).encode()
        members["manifest.json"] = raw
        members["manifest.sha256"] = hashlib.sha256(raw).hexdigest().encode()

    with zipfile.ZipFile(path, "w") as archive:
        for name, value in members.items():
            archive.writestr(name, value)

    with pytest.raises(ValueError):
        GABLFittedState.load(path)
    path.write_bytes(b"interrupted")
    with pytest.raises(ValueError):
        GABLFittedState.load(path)


def test_supplied_measurement_keeps_its_source_through_inspection(
    tmp_path, fitted_project
):
    bias = Measurement(20 * u.nm / u.s**2, {"source": {"station": "A"}})
    fitted_project.set_correction("c_bias", bias)
    fitted_project = fitted_project.reprocess()
    state = fitted_project.fitted_state()

    path = tmp_path / "measured.gabl"
    state.save(path)
    loaded = GABLFittedState.load(path)
    supplied = loaded.corrections["c_bias"]["value"]

    assert supplied.metadata == loaded.column_metadata["c_bias"] == bias.metadata
    assert supplied.quantity == bias.quantity
    np.testing.assert_allclose(loaded.data.c_bias, 2.0)
    supplied.metadata["source"]["station"] = "other"
    assert loaded.column_metadata["c_bias"]["source"]["station"] == "A"
