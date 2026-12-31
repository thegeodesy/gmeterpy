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


@pytest.fixture
def reporting_network(prepared, survey_mark):
    west = prepared("AB", [0, 7], meter=ScintrexCG5)
    east = prepared("BC", [3, 2], meter=ScintrexCG6, loop="east")
    fit = RelativeGravityModel(reference="B", drift="none").adjust(
        [west, east], epoch="day"
    )
    epoch = Epoch.from_iso("2020-01-01T01:00:00", scale="utc")
    marks = {key: survey_mark(key, x=6371000 + i) for i, key in enumerate("ABC")}

    def build(pairs):
        return network_record(
            fit, marks, pairs, epoch=epoch, correction_basis="static", reference="tie"
        )

    return build


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
@pytest.mark.parametrize("unit", [u.uGal, u.mGal])
def test_network_sample_precision(reporting_network, tmp_path, dtype, unit):
    # C to A, its reverse and a difference ending at the fitted datum.
    # The datum constrains the fit, not the correction sampled at B.
    pairs = {"ca": ("C", "A"), "ac": ("A", "C"), "ab": ("A", "B")}
    path = tmp_path / "directions"
    save_record(path, reporting_network(pairs))
    record = load_record(path)
    assert reporting_sites(record).ids == ("C", "A", "B")
    raw = np.array([1 + np.finfo(dtype).eps, 4, -2], dtype=dtype)
    shared = Quantity(0 * unit, uncertainty=1)
    source = shared + Quantity(raw * unit, uncertainty=1)
    values = Quantity.from_responses(u.Quantity(raw, unit), source.responses)
    field = ScalarField(unit, lambda p: ObservationVector(p.ids, values))
    result = gravity_corrections(record, field)
    c, a, b = values.to(u.uGal).nominal.magnitude.astype(float)
    expected = np.array([a - c, c - a, b - a])
    assert result.ids == tuple(pairs)
    assert result.values.nominal.units == u.uGal
    np.testing.assert_array_equal(
        result.values.nominal.magnitude, expected, strict=True
    )
    transform = np.array([[-1, 1, 0], [1, -1, 0], [0, -1, 1]])
    for key, matrix in values.to(u.uGal).responses.items():
        signed = transform @ matrix.toarray()
        np.testing.assert_array_equal(result.values.responses[key].toarray(), signed)


def test_network_integer_and_masked_samples(reporting_network):
    record = reporting_network({"ca": ("C", "A")})
    levels = u.Quantity(np.array([4, 1], dtype=np.uint64), u.uGal)
    values = Quantity.from_responses(levels, {})
    field = ScalarField(u.uGal, lambda p: ObservationVector(p.ids, values))
    assert gravity_corrections(record, field).values.nominal.magnitude.tolist() == [-3]
    masked = ScalarField(
        u.uGal, lambda p: ObservationVector(p.ids, values, (True, False))
    )
    with pytest.raises(ValueError, match="mask"):
        gravity_corrections(record, masked)


def test_network_reporting_field(reporting_network, tmp_path):
    epoch = Epoch.from_iso("2020-01-01T01:00:00", scale="utc")
    record = reporting_network({"ca": ("C", "A")})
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

    with patch.object(
        analysis, "verify_linear_map", wraps=analysis.verify_linear_map
    ) as verify:
        correction = gravity_corrections(record, ScalarField(u.uGal, offsets))
    fitted, original = verify.call_args_list
    assert fitted.kwargs["summation_length"] == 2
    assert original.kwargs["summation_length"] == 4
    assert original.kwargs["conversion_basis"] == "recorded"
    assert original.kwargs["centres"].units == u.uGal
    ((matrix, parameters),) = original.kwargs["intermediates"]
    assert matrix is fitted.args[0] and parameters is fitted.args[1]
    assert not any(call.kwargs["include_output"] for call in (fitted, original))
    assert_allclose(correction.values.nominal.m_as(u.uGal), [2], rtol=0, atol=0)

    invalid = ScalarField(
        u.uGal, lambda _: pytest.fail("Invalid network reached the field")
    )
    with patch.object(
        analysis,
        "verify_linear_map",
        side_effect=[None, RuntimeError("reading replay")],
    ):
        with pytest.raises(RuntimeError, match="reading replay"):
            gravity_corrections(record, invalid)

    # Reverse just one nonzero response. Its variance is unchanged.
    responses = dict(q.responses)
    source = next(key for key, effect in responses.items() if effect.count_nonzero())
    responses[source] = -responses[source]
    reversed_source = Quantity.from_responses(q.nominal, responses)
    for bad in (
        reversed_source,
        q.with_nominal(-q.nominal),
        Quantity.exact(q.nominal),
        (-q).with_nominal(q.nominal),  # Same covariance, opposite signed responses.
    ):
        altered = record | {"observations": replace(saved, values=bad)}
        with pytest.raises(ValueError, match="Network"):
            gravity_corrections(altered, invalid)

    parents = record["parents"]
    renamed = replace(parents, ids=("unknown", *parents.ids[1:]))
    with pytest.raises(ValueError, match="Network parents"):
        gravity_corrections(record | {"parents": renamed}, invalid)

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
    shift = np.zeros(len(beta.nominal))
    shift[reduction["labels"].index(("gravity", "A"))] = 1
    for change in (
        {"parameters": beta + shift * u.uGal},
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


@pytest.mark.parametrize("samples", [(1, 2**26), (-3e38, 3e38)])
def test_promoted_network_correction(reporting_network, samples):
    record = reporting_network({"ca": ("C", "A")})
    raw = np.array(samples, dtype=np.float32)
    values = Quantity.from_responses(u.Quantity(raw, u.uGal), {})
    result = gravity_corrections(
        record, ScalarField(u.uGal, lambda p: ObservationVector(p.ids, values))
    )
    expected = np.array([float(raw[1]) - float(raw[0])])
    np.testing.assert_array_equal(
        result.values.nominal.magnitude, expected, strict=True
    )
