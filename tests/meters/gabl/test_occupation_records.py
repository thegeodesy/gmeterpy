"""Portable absolute values, ordered parents and signed reductions."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose
from thegeodesy import u
from thegeodesy.data.records import load_record, save_record
from thegeodesy.metrology import Quantity, SourceRegistry
from thegeodesy.referencing import Epoch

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
        assert saved["observable"] == "gravity-magnitude"
        assert saved["direction"] == "downward"
        assert saved["centrifugal"] == "included"
        assert saved["correction_sign"] == "additive"
        assert saved["correction_basis"] == visit.correction_basis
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

    assert saved["observable"] == "gravity-magnitude"
    assert saved["correction_basis"] == "static"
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


def test_replay_gabl_at_tied_mark(repeated_campaign, tied_mark, tmp_path):
    from gmeterpy.io import replay_marks

    key, visit = next(iter(repeated_campaign.items()))
    tie = Quantity([2, 0, 0] * u.m, uncertainty=[0.001, 0, 0])
    mark = tied_mark("A", tie)
    data = occupation_record({key: visit}, {key: mark})
    save_record(tmp_path / "tied", data)

    loaded = load_record(tmp_path / "tied")
    restored = replay_marks(loaded)[key]
    loc = visit.locate(restored)
    assert loc.origin.id == "A-mark"
    assert restored.ties[0].reference == "tie 0"
    assert loc.origin.position.xyz.nominal.m_as(u.m)[0] == 6371002
    assert_allclose(
        loc.site.position.xyz.covariance(tie).m_as(u.mm**2),
        np.diag([1, 0, 0]),
        rtol=1e-14,
        atol=1e-14,
    )
    assert loaded["observations"].values.nominal[0] == visit.gravity.nominal

    moved = replace(restored.ties[0], delta=Quantity.exact(tie.nominal))
    loaded["marks"][key]["ties"] = (moved,)
    with pytest.raises(ValueError, match="geometry"):
        replay_marks(loaded)


def test_local_measured_tie_replays_as_cartesian(
    repeated_campaign, survey_mark, tmp_path
):
    from gmeterpy.io import replay_marks
    from gmeterpy.survey import LocalOffset

    key, visit = next(iter(repeated_campaign.items()))
    base = survey_mark("origin")
    t = base.history.segments[0].start
    delta = Quantity([0, 0, -2] * u.m, uncertainty=[0, 0, 0.001])
    tie = LocalOffset(base.id, "A-mark", delta, t, "field note 7", "NED")
    mark = replace(base, station=visit.station, ties=[tie])

    save_record(tmp_path / "local", occupation_record({key: visit}, {key: mark}))
    restored = replay_marks(load_record(tmp_path / "local"))[key]
    origin = visit.locate(restored).origin.position

    assert restored.ties[0].reference == "field note 7"
    assert restored.ties[0].epoch == t
    assert origin.xyz.nominal.m_as(u.m)[0] == 6371002
    assert_allclose(origin.xyz[0].covariance(delta[2]).m_as(u.mm**2), -1, rtol=1e-14)


def test_ties_are_scoped_to_dated_solutions(tied_mark):
    from thegeodesy.referencing import Epoch

    change = Epoch.from_iso("2025-01-01", scale="utc")
    mark = tied_mark(
        "A", [3, 0, 0] * u.m, change=change, velocity=[1, 0, 0] * u.mm / u.year
    )
    first, last = mark.ties

    with pytest.raises(ValueError, match="per segment"):
        replace(mark, ties=(first,))
    with pytest.raises(ValueError, match="outside"):
        replace(mark, ties=(last, first))
    with pytest.raises(ValueError, match="start mark"):
        replace(mark, ties=(first.reversed(), last))
    with pytest.raises(ValueError, match="frame"):
        replace(mark, ties=(first, replace(last, frame="other")))
    actual = mark.locate(change, 0 * u.m, point="test")
    assert actual.reference == "solution 1"
    displacement = actual.origin.position.xyz - mark.history.at(change).position.xyz
    assert_allclose(displacement.nominal.m_as(u.m), [3, 0, 0], atol=1e-9, rtol=0)


def test_same_velocity_cancels_even_for_a_later_tie(tied_mark):
    from thegeodesy.referencing import Epoch

    rate = Quantity([0.01, 0, 0] * u.m / u.year, name="unknown rate")
    origin = tied_mark("A", [1, 2, 3] * u.m, velocity=rate)
    tie = replace(origin.ties[0], epoch=Epoch.from_iso("2020-01-01", scale="utc"))
    mark = replace(origin, ties=(tie,))
    epoch = Epoch.from_iso("2025-01-01", scale="utc")
    delta = mark.solution.at(epoch).position.xyz - mark.history.at(epoch).position.xyz

    assert_allclose(delta.nominal.m_as(u.m), [1, 2, 3], rtol=0, atol=1e-9)
    assert not delta.uncertainty.missing


def test_unique_anchor_and_target_identity_and_report_height(tied_mark, survey_mark):
    from gmeterpy.io import replay_marks

    visits = _visits()
    a = tied_mark("A", [1, 0, 0] * u.m)
    marks = {"A": a, "B": survey_mark("B"), "C": survey_mark("C")}
    record = occupation_record(visits, marks)
    sample = record["samples"]["A"]
    sample["offset"] = replace(sample["offset"], height=200 * u.m)
    with pytest.raises(ValueError, match="geometry"):
        replay_marks(record)

    b = survey_mark("B")
    clash = replace(a, ties=(replace(a.ties[0], end=b.id),))
    with pytest.raises(ValueError, match="one station history"):
        occupation_record(visits, marks | {"A": clash})


def test_signed_rows_at_binary64_resolution(survey_mark, tmp_path):
    # Changes are in last-place units at terrestrial gravity. A matrix
    # product on the uncentred absolutes can lose a step here.
    base = 980000000.0
    step = np.spacing(base)
    common = Quantity(base * u.uGal)
    steps = {"A": 1, "B": 5, "C": 13}
    visits = {
        key: replace(
            v, gravity=common + Quantity(steps[key] * step * u.uGal, uncertainty=1)
        )
        for key, v in _visits().items()
    }
    marks = {key: survey_mark(key) for key in visits}
    record = occupation_record(
        visits,
        marks,
        differences={"ba": ("B", "A")},
        means={"signed": {"C": 1.25, "A": -0.5, "B": 0.25}},
        epochs={"B": Epoch.from_iso("2025-01-01T00:12:00", scale="utc")},
    )
    save_record(tmp_path / "weighted", record)
    saved = load_record(tmp_path / "weighted")

    assert saved["samples"]["B"]["epoch"].isoformat().startswith("2025-01-01T00:12:00")
    q = saved["observations"].values
    assert q[1].uncertainty.missing
    # Remove the same unknown from the stored parents. The two finite
    # contrasts now have rows (1,-1,0) and (-1.5,0.25,1.25) in ABC order.
    a = saved["parents"].take(("A",)).values[0]
    delta = Quantity.stack([q[0], q[1] - a])
    np.testing.assert_array_equal(delta.nominal.m_as(u.uGal) / step, [-4, 16])
    assert_allclose(
        delta.covariance(delta).m_as(u.uGal**2),
        [[2, -1.75], [-1.75, 3.875]],
        rtol=0,
        atol=1e-14,
    )
    with pytest.raises(ValueError, match="sum to one"):
        occupation_record(
            visits, marks, means={"m": {"A": -0.5, "B": 0.25, "C": 1.25 + 2e-14}}
        )


def test_repeated_gabl_reduction_uses_visits_as_samples(repeated_campaign, survey_mark):
    visits = dict(repeated_campaign.items())
    record = occupation_record(
        visits,
        dict.fromkeys(visits, survey_mark()),
        differences={"ac": ("A", "C")},
        means={"m": {"B": 0.5, "C": 0.25, "A": 0.25}},
    )

    samples = record["samples"]
    assert len({s["epoch"].isoformat() for s in samples.values()}) == 3
    assert len({s["offset"].mark for s in samples.values()}) == 1
    a, b, c = (visits[key].gravity for key in "ABC")
    q = record["observations"].values
    assert_allclose((q[0] - (c - a)).uncertainty.std.m_as(u.uGal), 0, atol=1e-14)
    expected = b + ((c - b) + (a - b)) * 0.25
    assert_allclose((q[1] - expected).uncertainty.std.m_as(u.uGal), 0, atol=1e-14)
    assert_allclose((q[1] - expected).nominal.m_as(u.uGal), 0, atol=1.2e-7)


def test_signed_reference_cancels_in_exchange(survey_mark, tmp_path):
    source = Quantity(0 * u.uGal, name="common")
    gains = {"A": 1, "B": -2, "C": 0}
    visits = {
        k: replace(v, gravity=v.gravity + gains[k] * source)
        for k, v in _visits().items()
    }
    marks = {k: survey_mark(k) for k in visits}
    terms = {"A": 0.6, "B": 0.3, "C": 0.1}
    record = occupation_record(visits, marks, means={"weighted": terms})

    save_record(tmp_path / "signed", record)
    saved = load_record(tmp_path / "signed")
    assert saved["rows"] == {
        "weighted": dict(
            kind="mean", samples=tuple(terms), weights=tuple(terms.values())
        )
    }
    assert saved["parents"].values.uncertainty.missing
    q = saved["observations"].values
    assert not q.uncertainty.missing
    # A common 2 µGal zero and three independent 1 µGal errors remain.
    assert_allclose(q.covariance(q).m_as(u.uGal**2), [[4.46]], rtol=2e-15)


def test_replay_reporting_corrections(repeated_campaign, tied_mark, tmp_path):
    from thegeodesy.data import ObservationVector
    from thegeodesy.fields import ScalarField

    from gmeterpy.io import gravity_corrections, reporting_sites

    campaign = dict(repeated_campaign.items())
    visits = {key: campaign[key] for key in "CAB"}
    tie = Quantity([2, 0, 0] * u.m, uncertainty=[0.001, 0, 0])
    marks = dict.fromkeys(visits, tied_mark("A", tie))
    data = occupation_record(
        visits,
        marks,
        differences={"ba": ("B", "A")},
        means={"m": {"A": 0.25, "B": 0.5, "C": 0.25}},
    )
    save_record(tmp_path / "visits", data)
    record = load_record(tmp_path / "visits")
    sites = reporting_sites(record)
    assert len({p.id for p in sites.points.values()}) == 1
    assert len({t.isoformat() for t in sites.epochs}) == 3
    assert sites.ids == reporting_sites(data).ids == ("C", "A", "B")

    with pytest.raises(ValueError, match="visit parents"):
        reporting_sites(record | {"parents": record["parents"].take(("C", "A"))})
    with pytest.raises(ValueError, match="observation rows"):
        reporting_sites(record | {"rows": {"ba": record["rows"]["ba"]}})

    def changes(points):
        base = (points.radii - 6371000 * u.m) * (-0.3 * u.mGal / u.m)
        # External corrections follow the original visit order C, A, B.
        return ObservationVector(points.ids, base + [9, 1, 4] * u.uGal)

    original = record["observations"]
    result = gravity_corrections(record, ScalarField(u.mGal, changes))
    assert result.ids == ("ba", "m")
    assert record["observations"] is original
    assert_allclose(
        result.values.nominal.magnitude, [-3, -300 * 3.3 + 4.5], atol=1e-6, rtol=0
    )
    assert_allclose(
        result.values.covariance(tie).m_as(u.uGal * u.mm),
        [[0, 0, 0], [-0.3, 0, 0]],
        atol=1e-14,
        rtol=0,
    )
    with pytest.raises(ValueError, match="unmasked"):
        gravity_corrections(
            record,
            ScalarField(u.mGal, lambda s: changes(s).with_mask([True, False, False])),
        )
    with pytest.raises(ValueError, match="additive"):
        gravity_corrections(
            record | {"correction_sign": "subtract"}, ScalarField(u.mGal, changes)
        )


def test_reject_reversed_occupation_field_before_sampling(survey_mark):
    from thegeodesy.fields import ScalarField

    from gmeterpy.io import gravity_corrections

    visits = _visits()
    marks = {key: survey_mark(key) for key in visits}
    data = occupation_record(
        visits, marks, differences={"ab": ("A", "B"), "bc": ("B", "C")}
    )
    data["rows"]["ab"]["samples"] = ("B", "A")
    model = ScalarField(u.uGal, lambda sites: pytest.fail("Invalid field support"))
    with pytest.raises(ValueError, match="reduction"):
        gravity_corrections(data, model)
