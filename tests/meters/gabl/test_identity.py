"""Distinguish acquisition provenance from a fit, reduction or local name."""

import hashlib
import json
import zipfile

import numpy as np
import pytest
from thegeodesy import u

from gmeterpy.meters.freefall import FreeFallDrop
from gmeterpy.meters.gabl import (
    GABLAcquisition,
    GABLFittedState,
    GABLProject,
    GABLRevision,
)


def test_subsets_review_and_standalone_fits(tmp_path, fitted_project):
    original = fitted_project.acquisition
    first, second = fitted_project.split("seance")

    assert len(set(original.observation_ids)) == 24
    assert len(original.overlap(first.acquisition)) == 12
    assert not first.acquisition.overlap(second.acquisition)
    assert first.acquisition.id != original.id
    assert (
        GABLAcquisition(original.drop_ids[::-1], original.observation_ids[::-1]).id
        == original.id
    )

    change = fitted_project.revise_screening(reject=("first", 1, 2), reason="Trial")
    assert change.acquisition == original
    path = tmp_path / "fits"
    change.fitted_state().save(path)
    state = GABLFittedState.load(path)

    assert state.acquisition == original
    assert tuple(fit.observation_id for fit in state.fits) == original.observation_ids
    assert original.drop_ids == tuple(fitted_project.inventory.id)


def test_duplicate_fingerprints_with_distinct_local_names(fitted_project):
    value = fitted_project.acquisition.observation_ids[0]
    observations = [value, value]
    recording = GABLAcquisition([("x", 1, 1), ("x", 1, 2)], observations)
    observations.clear()
    assert recording.duplicates == {value}
    assert not fitted_project.acquisition.duplicates


def test_manual_clock_and_samples():
    t = np.arange(5, dtype=float)
    d = np.square(t)

    def key(time, distance, stamp):
        drop = FreeFallDrop(time, distance, meta={"time": stamp})
        return GABLProject([drop]).acquisition.id

    value = key(t, d, "2025-01-01")
    assert value == key(t.astype(">f8"), d, "2025-01-01T01:00:00+01:00")
    assert value != key(t, d, "2025-01-01T00:00:00.000000001")
    assert value != key(t, d + 1, "2025-01-01")
    assert value != key(t * 2, d, "2025-01-01")
    assert key(t, d, None) is None
    with pytest.raises(ValueError, match="one fingerprint"):
        GABLAcquisition((), ("a" * 64,))
    with pytest.raises(ValueError, match="fingerprint"):
        GABLAcquisition((None,), ("X" * 64,))


def _earlier_units(value, files):
    """Recreate the unit spellings and physical metadata slot of versions 1–3."""
    if not isinstance(value, list):
        return
    if value[:2] == ["record", "QuantityState"]:
        items = value[2][1]
        items[:] = [item for item in items if item[0] != "origin"]
    if value[:1] in (["physical"], ["unit"]):
        if isinstance(value[1], dict):
            scale = value[1]["scale"]
            tokens = {name: power for name, power in value[1]["powers"]}
            if scale != 1.0:
                # Earlier writers saved vacuum scales as physical scalars.
                data = np.asarray(scale, dtype="<f8").tobytes()
                key = hashlib.sha256(data).hexdigest()
                files["arrays/" + key] = data
                unit = {1e-5: "mmHg", 1e5: "uGal / mmHg"}[scale]
                value[:] = ["physical", unit, ["array", "<f8", [], key], None]
                return
            if tokens == {"m": 1, "s": -1}:
                value[1] = "m / s"
            else:
                assert tokens == {"uGal": 1, "mmHg": -1}
                value[1] = "uGal / mmHg"
        if value[0] == "physical":
            value.append(None)
        return
    for item in value:
        _earlier_units(item, files)


def test_earlier_archive_does_not_invent_provenance(tmp_path, fitted_project):
    path = tmp_path / "old"
    fitted_project.snapshot().save(path)
    with zipfile.ZipFile(path) as archive:
        files = {name: archive.read(name) for name in archive.namelist()}
    manifest = json.loads(files["manifest.json"])
    manifest["version"] = 1
    _earlier_units(manifest["state"], files)
    # Version 1 retained fit windows only. Remove the new field on every fit.
    records = manifest["state"][1][0][1]
    assert len(records) == len(fitted_project.inventory)
    for _, name, mapping in records:
        assert name == "FittedDrop"
        mapping[1][:] = [entry for entry in mapping[1] if entry[0] != "observation_id"]
    raw = json.dumps(manifest).encode()
    files["manifest.json"] = raw
    files["manifest.sha256"] = hashlib.sha256(raw).hexdigest().encode()
    with zipfile.ZipFile(path, "w") as archive:
        for name, value in files.items():
            archive.writestr(name, value)

    old = GABLRevision.load(path)
    assert old.replay().matches
    assert old.acquisition.id is None
    np.testing.assert_array_equal(
        old.project.quantity("vac").m_as(u.mmHg),
        fitted_project.quantity("vac").m_as(u.mmHg),
    )
    np.testing.assert_array_equal(
        old.project.quantity("aero_coeff").m_as(u.uGal / u.mmHg),
        fitted_project.quantity("aero_coeff").m_as(u.uGal / u.mmHg),
    )
    with pytest.raises(ValueError, match="Incomplete"):
        old.acquisition.overlap(fitted_project.acquisition)
    old.save(path, overwrite=True)
    assert GABLRevision.load(path).acquisition.id is None


def test_previous_archive_has_no_empirical_variances(tmp_path, layered_revision):
    path = tmp_path / "legacy"
    layered_revision.save(path)
    with zipfile.ZipFile(path) as archive:
        files = {name: archive.read(name) for name in archive.namelist()}
    manifest = json.loads(files["manifest.json"])
    manifest["version"] = 2
    _earlier_units(manifest["state"], files)

    def remove_field(value):
        if not isinstance(value, list):
            return
        if value[:2] == ["record", "UncertaintyInputs"]:
            items = value[2][1]
            items[:] = [entry for entry in items if entry[0] != "repeatability"]
        for item in value:
            remove_field(item)

    remove_field(manifest["state"])
    raw = json.dumps(manifest).encode()
    files["manifest.json"] = raw
    files["manifest.sha256"] = hashlib.sha256(raw).hexdigest().encode()
    with zipfile.ZipFile(path, "w") as archive:
        for name, value in files.items():
            archive.writestr(name, value)

    old = GABLRevision.load(path)
    assert old.inputs.repeatability is None
    assert old.replay().matches
