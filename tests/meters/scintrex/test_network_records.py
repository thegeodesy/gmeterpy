"""Independent checks on adjusted differences and reading evidence."""

from unittest.mock import patch

import numpy as np
import pytest
from numpy.testing import assert_allclose
from thegeodesy import analysis, u
from thegeodesy.data import ObservationVector
from thegeodesy.data.records import load_record, save_record
from thegeodesy.fields import ScalarField
from thegeodesy.metrology import Quantity
from thegeodesy.referencing import Epoch

from gmeterpy.analysis import RelativeGravityModel, network_reliability
from gmeterpy.io import gravity_corrections, network_record, reporting_sites
from gmeterpy.meters.scintrex import ScintrexCG5, ScintrexCG6


def test_shared_gain_for_fit_influence_and_export(prepared, survey_mark):
    item = prepared(
        "AABBA", [1, 99, 10, 20, 6], error=[1, 5, 2, 4, 2] * u.uGal, reject=[1]
    )
    model = RelativeGravityModel(reference="A", drift="none", weighting="covariance")
    marks = {key: survey_mark(key) for key in "AB"}

    with patch.object(analysis, "adjust_linear", wraps=analysis.adjust_linear) as solve:
        fit = model.adjust([item], epoch="day")
        diagnostic = network_reliability(fit, ("A", "B"))
        record = network_record(
            fit,
            marks,
            {"ab": ("A", "B")},
            epoch=Epoch.from_iso("2020-01-01T02:00:00", scale="utc"),
            correction_basis="static",
            reference="survey",
        )

    # Each first retained reading has four times the weight of the second.
    # The meter zero cancels between the means 2 and 12 µGal. Allow for
    # subtraction at 102,000 µGal and roundoff in the four-row solve.
    solve.assert_called_once()
    expected = [-0.8, 0.8, 0.2, -0.2]
    assert record["parents"].ids == item.traverse.readings.accepted
    assert_allclose(diagnostic.table.influence, expected, rtol=0, atol=1e-14)
    assert_allclose(record["reduction"]["coefficients"], [expected], rtol=0, atol=1e-14)
    assert_allclose(fit.table.residual_ugal, [-1, -2, 8, 4], rtol=0, atol=1e-9)
    assert_allclose(fit.chi_square, 10, rtol=0, atol=1e-9)
    tie = record["observations"].values
    assert_allclose(tie.nominal.m_as(u.uGal), [10], rtol=0, atol=1e-9)
    assert_allclose(tie.covariance(tie).m_as(u.uGal**2), [[4]], rtol=0, atol=1e-13)


def test_adjusted_pairs_and_provenance(prepared, survey_mark, tmp_path):
    scale = Quantity(1.0, uncertainty=0.001)
    west = prepared(
        "AAB",
        [0, 80, 10],
        meter=ScintrexCG5,
        scale=scale,
        offset=0,
        reject=[1],
        reverse=True,
    )
    east = prepared(
        "BC",
        [0, -20],
        meter=ScintrexCG6,
        loop="east",
        scale=scale,
        offset=0,
        error=2 * u.uGal,
    )
    model = RelativeGravityModel(reference="B", drift="none", weighting="covariance")
    fit = model.adjust([east, west], epoch="day")
    marks = {k: survey_mark(k) for k in "ABC"}
    pairs = {"CB": ("C", "B"), "AB": ("A", "B")}
    t = Epoch.from_iso("2020-01-01T01:00:00", scale="utc")
    data = network_record(
        fit, marks, pairs, epoch=t, correction_basis="static", reference="survey"
    )
    save_record(tmp_path / "ties", data)
    saved = load_record(tmp_path / "ties")

    assert saved["observable"] == "gravity-magnitude"
    assert saved["direction"] == "downward"
    assert saved["centrifugal"] == "included"
    assert saved["correction_basis"] == "static"
    assert saved["correction_sign"] == "additive"
    assert saved["tide_system"] == "zero-tide"
    assert saved["observations"].ids == ("CB", "AB")
    assert reporting_sites(saved).ids == reporting_sites(data).ids == ("C", "B", "A")
    assert saved["rows"]["CB"]["samples"] == ("C", "B")

    def changes(sites):
        return ObservationVector(sites.ids, Quantity.exact([10, 20, 40] * u.uGal))

    correction = gravity_corrections(saved, ScalarField(u.uGal, changes))
    assert correction.ids == ("CB", "AB")
    assert_allclose(correction.values.nominal.m_as(u.uGal), [10, -20], atol=0, rtol=0)

    assert saved["samples"]["C"]["epoch"] == t
    assert len(saved["evidence"]) == 5
    rejected = west.traverse.readings.ids[1]
    assert rejected not in saved["parents"].ids
    assert not saved["evidence"][rejected]["accepted"]
    assert saved["evidence"][rejected]["installation"] == (*west.traverse.key, 1)
    for item in saved["evidence"].values():
        assert_allclose(
            item["initial_ugal"] + sum(item["changes_ugal"].values()),
            item["result_ugal"],
            atol=1e-10,
            rtol=0,
        )
    q = saved["observations"].values
    expected = [20, 10]
    cov = np.diag([8, 2]) + 1e-6 * np.outer(expected, expected)
    assert_allclose(q.nominal.m_as(u.uGal), expected, rtol=0, atol=1e-9)
    assert_allclose(q.covariance(q).m_as(u.uGal**2), cov, rtol=0, atol=2e-12)
    assert_allclose(q.covariance(scale).m_as(u.uGal), [2e-5, 1e-5], rtol=0, atol=1e-15)
    matrix = np.array(saved["reduction"]["coefficients"])
    parents = saved["parents"].values
    assert_allclose(
        matrix @ (parents.nominal.m_as(u.uGal) - saved["reduction"]["centres_ugal"]),
        expected,
        rtol=0,
        atol=1e-9,
    )
    assert_allclose(
        matrix @ parents.covariance(parents).m_as(u.uGal**2) @ matrix.T,
        cov,
        rtol=0,
        atol=2e-12,
    )


def test_network_epoch_must_cover_adjustment(prepared, survey_mark):
    model = RelativeGravityModel(reference="A", drift="none")
    fit = model.adjust([prepared("AB", [0, 5])], epoch="day")
    t = Epoch.from_iso("2020-01-01T01:00:00", scale="utc")
    marks = {"A": survey_mark(change=t), "B": survey_mark("B")}
    args = dict(correction_basis="test", reference="report")
    with pytest.raises(ValueError, match="single station"):
        network_record(fit, marks, {"AB": ("A", "B")}, epoch=t, **args)
    with pytest.raises(ValueError, match="outside"):
        network_record(
            fit,
            marks,
            {"AB": ("A", "B")},
            epoch=Epoch.from_iso("2020-01-02", scale="utc"),
            **args,
        )


def test_tied_setups_both_meters_and_unreported_points(prepared, tied_mark, tmp_path):
    from dataclasses import replace

    from gmeterpy.io import replay_marks

    west = prepared("AAB", [0, 80, 10], meter=ScintrexCG5, reject=[1])
    east = prepared("BC", [0, -20], meter=ScintrexCG6, loop="east")
    fit = RelativeGravityModel(
        reference="B", drift="none", weighting="covariance"
    ).adjust([east, west], epoch="day")
    common = Quantity([0, 0, 0] * u.m, uncertainty=[0.002, 0, 0])
    marks = {
        key: tied_mark(key, common + [i, 0, 0] * u.m) for i, key in enumerate("ABC")
    }
    epoch = Epoch.from_iso("2020-01-01T01:00:00", scale="utc")
    data = network_record(
        fit,
        marks,
        {"AC": ("A", "C")},
        epoch=epoch,
        correction_basis="static",
        reference="ties",
    )
    save_record(tmp_path / "network", data)

    loaded = load_record(tmp_path / "network")
    restored = replay_marks(loaded)
    assert set(restored) == set("ABC")
    assert "B" not in loaded["samples"]
    assert len(loaded["evidence"]) == 5
    a, c = [restored[k].solution.at(epoch).position.xyz for k in "AC"]
    assert_allclose(a.covariance(c).m_as(u.mm**2), np.diag([4, 0, 0]), rtol=1e-14)
    assert_allclose((c - a).uncertainty.std.m_as(u.m), 0)
    with pytest.raises(ValueError, match="reporting geometry"):
        replay_marks(loaded | {"samples": {"A": loaded["samples"]["A"]}})
    rejected = loaded["evidence"][west.traverse.readings.ids[1]]
    assert not rejected["accepted"]
    rejected["sensor"] = replace(rejected["sensor"], id="wrong")
    with pytest.raises(ValueError, match="reading position"):
        replay_marks(loaded)


def test_mixed_meter_directed_closure(prepared, survey_mark):
    first = prepared("AB", [5, 17], meter=ScintrexCG5, error=1 * u.uGal)
    second = prepared("BC", [10, 7], loop="east", meter=ScintrexCG6, error=2 * u.uGal)
    fit = RelativeGravityModel(
        reference="C", drift="none", weighting="covariance"
    ).adjust([second, first], epoch="day")
    data = network_record(
        fit,
        {k: survey_mark(k) for k in "CBA"},
        {"CA": ("C", "A"), "AB": ("A", "B"), "BC": ("B", "C")},
        epoch=Epoch.from_iso("2020-01-01T01:00:00", scale="utc"),
        correction_basis="static",
        reference="closure",
    )

    obs = data["observations"]
    assert obs.ids == ("CA", "AB", "BC")
    q = obs.values
    assert_allclose(q.nominal.m_as(u.uGal), [-9, 12, -3], rtol=0, atol=1e-9)
    # The closing difference is minus the sum of both independent legs.
    assert_allclose(
        q.covariance(q).m_as(u.uGal**2),
        [[10, -2, -8], [-2, 2, 0], [-8, 0, 8]],
        rtol=0,
        atol=2e-12,
    )
    assert_allclose((q[0] + q[1] + q[2]).uncertainty.std.m_as(u.uGal), 0, atol=1e-13)


def test_network_reporting_field(prepared, survey_mark, tmp_path):
    west = prepared("AB", [0, 7], meter=ScintrexCG5)
    east = prepared("BC", [3, 2], meter=ScintrexCG6, loop="east")
    fit = RelativeGravityModel(reference="B", drift="none").adjust(
        [west, east], epoch="day"
    )
    epoch = Epoch.from_iso("2020-01-01T01:00:00", scale="utc")
    marks = {key: survey_mark(key, x=6371000 + i) for i, key in enumerate("ABC")}
    record = network_record(
        fit,
        marks,
        {"ca": ("C", "A")},
        epoch=epoch,
        correction_basis="static",
        reference="tie",
    )

    save_record(tmp_path / "pair", record)
    record = load_record(tmp_path / "pair")
    sites = reporting_sites(record)
    assert sites.ids == ("C", "A")
    assert sites.epochs == (epoch, epoch)
    zero = Quantity(0 * u.uGal)

    def gradient(points):
        q = (points.radii - 6371000 * u.m) * (-300 * u.uGal / u.m)
        return ObservationVector(points.ids, q + zero)

    change = gravity_corrections(record, ScalarField(u.uGal, gradient))
    assert change.ids == ("ca",)
    assert not change.values.uncertainty.missing
    assert_allclose(change.values.nominal.magnitude, [600], rtol=0, atol=1e-6)
    record["rows"]["ca"]["samples"] = ("A", "C")
    with pytest.raises(ValueError, match="direction"):
        gravity_corrections(record, ScalarField(u.uGal, gradient))
    record["rows"]["ca"]["samples"] = ("C", "A")
    record["rows"]["ca"]["weights"] = (1, -1)
    with pytest.raises(ValueError, match="direction"):
        gravity_corrections(record, ScalarField(u.uGal, gradient))


def test_verify_fitted_endpoints_and_original_readings(prepared, survey_mark, tmp_path):
    from dataclasses import replace

    scale = Quantity(1.0, name="scale")
    line = prepared("ABCA", [0, 7, 6, 0], scale=scale, meter=ScintrexCG6)
    fit = RelativeGravityModel(reference="B", drift="none").adjust([line], epoch="day")
    data = network_record(
        fit,
        {key: survey_mark(key) for key in "ABC"},
        {"ca": ("C", "A")},
        epoch=Epoch.from_iso("2020-01-01T01:00:00", scale="utc"),
        correction_basis="static",
        reference="tie",
    )
    save_record(tmp_path / "line", data)
    record = load_record(tmp_path / "line")
    saved = record["observations"]
    q = saved.values
    assert_allclose(q.nominal.m_as(u.uGal), [-6], rtol=0, atol=1e-9)
    assert "scale" in q.uncertainty.missing

    def offsets(sites):
        return ObservationVector(sites.ids, Quantity.exact([1, 3] * u.uGal))

    correction = gravity_corrections(record, ScalarField(u.uGal, offsets))
    assert_allclose(correction.values.nominal.m_as(u.uGal), [2], rtol=0, atol=0)

    invalid = ScalarField(
        u.uGal, lambda _: pytest.fail("Invalid network reached the field")
    )
    for bad in (
        q.with_nominal(-q.nominal),
        Quantity.exact(q.nominal),
        (-q).with_nominal(q.nominal),  # Same covariance, opposite signed responses.
    ):
        altered = record | {"observations": replace(saved, values=bad)}
        with pytest.raises(ValueError, match="Network"):
            gravity_corrections(altered, invalid)

    parents = record["parents"]
    # Reconstruct the converted values so no original µGal representation
    # survives the conversion to SI. Rounding precedes zero removal.
    si = parents.values.to(u.m / u.s**2)
    converted = Quantity.from_responses(si.nominal, si.responses)
    restored = record | {"parents": replace(parents, values=converted)}
    checked = gravity_corrections(restored, ScalarField(u.uGal, offsets))
    assert_allclose(checked.values.nominal.m_as(u.uGal), [2], rtol=0, atol=0)

    for altered in (
        Quantity.exact(parents.values.nominal),
        parents.values + [0, 0, 1, 0] * u.uGal,
    ):
        with pytest.raises(ValueError, match="Network"):
            gravity_corrections(
                record | {"parents": replace(parents, values=altered)}, invalid
            )

    reduction = record["reduction"]
    beta = reduction["parameters"]
    centres = np.array(reduction["centres_ugal"])
    coefficients = np.array(reduction["coefficients"])
    for change in (
        {"coefficients": coefficients * u.m},
        {"coefficients": [np.ma.array(coefficients[0], mask=True)]},
        {"coefficients": coefficients.astype(complex)},
        {"centres_ugal": centres * u.s},
        {"centres_ugal": centres.astype(str)},
        {"parameters": beta.with_nominal(-beta.nominal)},
        {"parameters": Quantity.exact(beta.nominal)},
        {"centres_ugal": centres + np.array([1, 0, 0, 0])},
        {"centres_ugal": centres[:-1]},
        {"centres_ugal": centres * np.nan},
        {"datum": "C"},
    ):
        with pytest.raises(ValueError, match=r"[Nn]etwork"):
            gravity_corrections(record | {"reduction": reduction | change}, invalid)
