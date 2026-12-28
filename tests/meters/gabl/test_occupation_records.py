"""Portable absolute values, ordered parents and signed reductions."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose
from thegeodesy import u
from thegeodesy.data.records import load_record, save_record
from thegeodesy.metrology import Quantity, SourceRegistry

from gmeterpy.analysis import AbsoluteOccupation
from gmeterpy.io import occupation_record


def _visits():
    zero = Quantity(0 * u.uGal, uncertainty=2)
    return {
        name: AbsoluteOccupation(
            station=name,
            point="bolt",
            instrument="G",
            start="2025-01-01",
            end="2025-01-01T01:00:00",
            height=100 * u.cm,
            height_datum="mark",
            tide_system="zero tide",
            correction_basis="static",
            reference=f"report-{name}",
            acquisition_id=name,
            gravity=zero + Quantity((980000000 + offset) * u.uGal, uncertainty=1),
        )
        for name, offset in zip("CAB", [14, -4, 2], strict=True)
    }


def test_gabl_lineage_and_signed_terms(repeated_campaign, survey_mark, tmp_path):
    sources = SourceRegistry()
    values = []
    for key, visit in repeated_campaign.items():
        data = occupation_record({key: visit}, {key: survey_mark()})
        path = tmp_path / key
        save_record(path, data)
        saved = load_record(path, sources=sources)
        values.append(saved["observations"].values[0])
        e = saved["evidence"][key]
        assert e["revisions"][-1] == visit.reference
        assert tuple(d["id"] for d in e["drops"]) == visit.observation_ids
        assert sum(d["accepted"] for d in e["drops"]) == 48
        expected = 0.0
        for d in e["drops"]:
            if not d["accepted"]:
                assert d["weight"] == 0
                continue
            assert_allclose(
                d["changes_ugal"]["c_height"],
                -300 * (1.3 - d["sensor_m"]),
                atol=1e-13,
                rtol=0,
            )
            expected += d["weight"] * (
                d["initial_ugal"] + sum(d["changes_ugal"].values())
            )
        assert_allclose(values[-1].nominal.m_as(u.uGal), expected, rtol=0, atol=1e-6)

    q = Quantity.stack(values)
    cov = q.covariance(q).m_as(u.uGal**2)
    assert_allclose(cov[np.tril_indices(3, -1)], 4, rtol=0, atol=2e-14)


def test_directed_and_weighted_rows(survey_mark, tmp_path):
    visits = _visits()
    marks = {k: survey_mark(k) for k in visits}
    record = occupation_record(
        visits,
        marks,
        differences={"ab": ("A", "B"), "bc": ("B", "C")},
        means={"mean": dict.fromkeys("ABC", 1 / 3)},
    )
    save_record(tmp_path / "summary", record)
    saved = load_record(tmp_path / "summary")

    assert saved["observations"].ids == ("ab", "bc", "mean")
    assert saved["parents"].ids == tuple("CAB")
    assert saved["rows"]["ab"]["samples"] == ("A", "B")
    assert saved["samples"]["C"]["offset"].mark == "C-bolt"
    assert saved["evidence"]["A"]["drops"] is None
    assert saved["samples"]["A"]["epoch"].isoformat().startswith("2025-01-01T00:30:00")
    q = saved["observations"].values
    assert_allclose(q.nominal.m_as(u.uGal), [6, 12, 980000004], rtol=0, atol=1e-7)
    assert_allclose(
        q.covariance(q).m_as(u.uGal**2),
        [[2, -1, 0], [-1, 2, 0], [0, 0, 13 / 3]],
        rtol=0,
        atol=1e-14,
    )


def test_reject_ambiguous_reductions(survey_mark):
    v = _visits()
    marks = {k: survey_mark(k) for k in v}
    for options in [
        dict(differences={"d": ("A", "B")}),
        dict(means={"m": dict.fromkeys("ABC", 0.3)}),
        dict(means={"m": dict.fromkeys("ABC", np.nan)}),
        dict(differences={"d": ("A", "A")}),
        dict(differences={"d": ("A", "B")}, means={"d": {"C": 1}}),
    ]:
        with pytest.raises(ValueError):
            occupation_record(v, marks, **options)

    for change in [
        dict(tide_system="mean-tide"),
        dict(acquisition_id="B"),
        dict(correction_basis="other"),
    ]:
        with pytest.raises(ValueError, match=r"Incompatible|Reused"):
            occupation_record({**v, "A": replace(v["A"], **change)}, marks)
    with pytest.raises(ValueError, match="frame"):
        occupation_record(v, {**marks, "B": survey_mark("B", frame="other")})


def test_custom_correction_columns(layered_revision, survey_mark, tmp_path):
    project = layered_revision.project
    project.set_correction("loading", 3.5)
    project.set_correction("c_ocean-load", -1.5)
    revision = project.reprocess().snapshot(layered_revision.inputs)
    visit = AbsoluteOccupation.from_gabl(
        revision,
        point="bolt",
        instrument="G",
        tide_system="zero tide",
        correction_basis="local",
    )
    data = occupation_record({"A": visit}, {"A": survey_mark()})
    save_record(tmp_path / "custom", data)
    evidence = load_record(tmp_path / "custom")["evidence"]["A"]

    assert evidence["terms"][-3:] == ("loading", "c_ocean-load", "c_height")
    for drop in evidence["drops"]:
        assert drop["changes_ugal"]["loading"] == 3.5
        assert drop["changes_ugal"]["c_ocean-load"] == -1.5


def test_mean_has_unit_gain_on_common_unknown(survey_mark):
    common = Quantity(980000000 * u.uGal)
    v = {k: replace(item, gravity=common) for k, item in _visits().items() if k != "C"}
    marks = {k: survey_mark(k) for k in v}
    record = occupation_record(
        v, marks, means={"m": {"A": 0.5, "B": 0.500000000000009}}
    )
    residual = record["observations"].values[0] - common

    assert sum(record["rows"]["m"]["weights"]) == 1.0
    assert not residual.uncertainty.missing
    assert residual.uncertainty.std == 0 * u.uGal
    v["B"] = replace(v["B"], station="A")
    with pytest.raises(ValueError, match="one station history"):
        occupation_record(v, {"A": marks["A"], "B": survey_mark(x=6371020)})
