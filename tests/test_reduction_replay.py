"""Rounding limits for synthetic downward gravity and signed source effects."""

from dataclasses import replace

import numpy as np
import pytest
from thegeodesy import analysis, u
from thegeodesy.data import ObservationVector
from thegeodesy.data.records import load_record, save_record
from thegeodesy.metrology import Quantity

from gmeterpy.io.gravity import _verify_reduction

EPS = np.finfo(float).eps


@pytest.mark.parametrize("size", [1, 10])
@pytest.mark.parametrize("steps", [32, 33, 48, 420])
@pytest.mark.parametrize("response", [False, True])
def test_one_term_archive(tmp_path, size, steps, response):
    ids = tuple(str(i) for i in range(size))
    rows = {key: analysis.ObservationRow("absolute", (key,), (1,)) for key in ids}
    operator = analysis.ObservationOperator(ids, rows)
    values = Quantity(np.ones(size) * u.uGal, uncertainty=1)
    # Each row selects exactly one input. Only the first row changes.
    factors = np.ones(size)
    factors[0] += steps * EPS
    saved = (
        (values * factors).with_nominal(values.nominal)
        if response
        else values.with_nominal(factors * u.uGal)
    )
    record = dict(
        parents=ObservationVector(ids, values),
        observations=ObservationVector(ids, saved),
        reduction=dict(kind="occupations"),
    )
    path = tmp_path / "occupation"
    save_record(path, record)
    restored = load_record(path)
    if steps == 32:
        _verify_reduction(restored, operator)
    else:
        reason = "uncertainty" if response else "gravity"
        with pytest.raises(ValueError, match=f"Occupation {reason}"):
            _verify_reduction(restored, operator)


def test_rounded_endpoints_and_centred_readings():
    # B - A = 1 µGal. D is the zero datum. The fitted endpoints are
    # large relative to the difference, even after removing the meter zero.
    centre = 2.0**40
    level = 2.0**30
    values = Quantity.exact((centre + np.array([0, 1, -level])) * u.uGal)
    parents = ObservationVector(("a", "b", "d"), values)
    operator = analysis.ObservationOperator(
        ("A", "B"), {"ab": analysis.ObservationRow("difference", ("A", "B"), (-1, 1))}
    )
    reduction = dict(
        kind="network",
        coefficients=[[-1, 1, 0]],
        centres_ugal=[centre] * 3,
        labels=(("gravity", "A"), ("gravity", "B")),
        parameters=Quantity.exact([level, level + 1] * u.uGal),
        datum="D",
    )
    record = dict(
        parents=parents,
        observations=ObservationVector(
            ("ab",), Quantity.exact([1 + np.spacing(level)] * u.uGal)
        ),
        reduction=reduction,
        evidence={
            key: dict(point=key.upper(), accepted=True, state="meter")
            for key in parents.ids
        },
    )
    _verify_reduction(record, operator)
    # A nominal change larger than the intermediate allowance is visible
    # in native units, but within the conversion bound for SI display.
    moved = values + [0, np.spacing(centre), 0] * u.uGal
    with pytest.raises(ValueError, match="Network gravity"):
        _verify_reduction(
            record | {"parents": replace(parents, values=moved)}, operator
        )
    displayed = replace(parents, values=moved.to(u.m / u.s**2))
    _verify_reduction(record | {"parents": displayed}, operator)


def test_unsigned_difference_and_source_identity(tmp_path):
    ids = ("A", "B")
    operator = analysis.ObservationOperator(
        ids, {"ab": analysis.ObservationRow("difference", ids, (-1, 1))}
    )

    def unsigned(levels):
        array = np.asarray(levels, dtype=np.uint64)
        return Quantity.from_responses(u.Quantity(array, u.uGal), {})

    def archive(name, saved):
        record = dict(
            parents=ObservationVector(ids, unsigned([2, 1])),
            observations=ObservationVector(("ab",), saved),
            reduction=dict(kind="occupations"),
        )
        path = tmp_path / name
        save_record(path, record)
        restored = load_record(path)
        parents = restored["parents"].values.nominal
        assert parents.dtype == np.uint64
        assert parents.magnitude.tolist() == [2, 1]
        return restored

    _verify_reduction(archive("signed", Quantity.exact([-1] * u.uGal)), operator)
    wrapped = archive("wrapped", unsigned([2**64 - 1]))
    nominal = wrapped["observations"].values.nominal
    assert nominal.dtype == np.uint64
    assert int(nominal.magnitude[0]) == 2**64 - 1
    with pytest.raises(ValueError, match="Occupation gravity"):
        _verify_reduction(wrapped, operator)
    unexplained = archive("unexplained", Quantity([-1] * u.uGal, uncertainty=1))
    with pytest.raises(ValueError, match="unexplained uncertainty source"):
        _verify_reduction(unexplained, operator)


@pytest.mark.parametrize("steps", [64, 65])
def test_single_fitted_gravity_against_zero_datum(steps):
    operator = analysis.ObservationOperator(
        ("A", "B"), {"ab": analysis.ObservationRow("difference", ("A", "B"), (-1, 1))}
    )
    record = dict(
        parents=ObservationVector(("a", "b"), Quantity.exact([0, 1] * u.uGal)),
        observations=ObservationVector(
            ("ab",), Quantity.exact([1 + steps * EPS] * u.uGal)
        ),
        reduction=dict(
            kind="network",
            coefficients=[[-1, 1]],
            centres_ugal=[0, 0],
            labels=(("gravity", "B"),),
            parameters=Quantity.exact([1] * u.uGal),
            datum="A",
        ),
        evidence={
            key: dict(point=key.upper(), accepted=True, state="meter") for key in "ab"
        },
    )
    if steps == 64:
        _verify_reduction(record, operator)
    else:
        with pytest.raises(ValueError, match="Network gravity"):
            _verify_reduction(record, operator)
