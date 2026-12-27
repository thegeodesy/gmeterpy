"""Independent covariance checks across detached quantity records."""

from dataclasses import replace

import numpy as np
import pytest
from astropy import units as u

from gmeterpy import Quantity
from gmeterpy.uncertainty import QuantityState, SourceRegistry


@pytest.mark.parametrize("reverse", [True, False])
def test_independent_restore_in_both_orders(reverse):
    shared = Quantity(0 * u.mm, uncertainty=0.6, name="zero")
    independent = Quantity(0 * u.mm, uncertainty=0.6, name="zero")
    readings = Quantity([400, 401] * u.mm, uncertainty=0.8, name="observations")
    states = [
        QuantityState.capture((readings[0] + shared).to(u.cm)),
        QuantityState.capture(readings[1] - shared),
        QuantityState.capture(readings[1] + independent),
    ]
    sources = SourceRegistry()
    ordered = states[::-1] if reverse else states
    results = [record.restore(sources) for record in ordered]
    a, b, c = results[::-1] if reverse else results

    assert a.covariance(b).to_value(u.mm**2) == pytest.approx(-0.36, abs=1e-15)
    assert a.covariance(c).value == 0
    assert b.covariance(c).value == pytest.approx(0.64, abs=1e-15)
    assert (a + b).uncertainty.std.to_value(u.mm) == pytest.approx(
        np.sqrt(1.28), abs=1e-15
    )
    assert (a - b).uncertainty.std.to_value(u.mm) == pytest.approx(
        np.sqrt(1.28 + 1.2**2), abs=1e-15
    )
    assert b.uncertainty.table().signed.iloc[-1] == -0.6
    # Neither the live quantity nor the restored result aliases record arrays.
    states[1].effects[1].data[:] = 0
    states[1].nominal[...] = -100 * u.mm
    assert b.nominal == 401 * u.mm
    assert shared.covariance(b).value == -0.36


def test_permuted_correlated_vector_retains_source_basis():
    cov = np.array([[9, -2, 0], [-2, 4, 1], [0, 1, 1]])
    x = Quantity([1, 2, 3] * u.uGal, covariance=cov)
    a = QuantityState.capture(x[[2, 0]]).restore()
    b = QuantityState.capture(x[[1, 0]]).restore()

    np.testing.assert_allclose(
        a.covariance(b).value, [[1, 0], [-2, 9]], rtol=0, atol=1e-14
    )
    assert (a[1] - b[1]).uncertainty.std.value == 0
    assert (a[0] - x[2]).uncertainty.std.value == 0


def test_unresolved_signed_directions_and_constants():
    sensor = Quantity([1, 2], name="unresolved")
    a = QuantityState.capture(sensor[0]).restore()
    b = QuantityState.capture(-sensor).restore()
    exact = QuantityState.capture(Quantity.exact(1)).restore()

    assert a.uncertainty.missing == ("unresolved",)
    assert (a + b[0]).uncertainty.std.value == 0
    assert (a + b[1]).uncertainty.missing == ("unresolved",)
    assert (a - b[0]).uncertainty.missing == ("unresolved",)
    with pytest.raises(ValueError, match="Unknown covariance"):
        a.covariance(b)
    assert exact.uncertainty.std.value == 0


def test_definition_conflicts_are_transactional():
    sources = SourceRegistry()
    known = QuantityState.capture(Quantity(0, uncertainty=1, name="standard"))
    new = QuantityState.capture(Quantity(1, name="unresolved"))
    first = known.restore(sources)
    effect = known.effects[0]
    for change in (dict(name="other"), dict(width=2), dict(known=False)):
        conflict = replace(effect, **change)
        with pytest.raises(ValueError, match="Conflicting"):
            replace(known, effects=(*new.effects, conflict)).restore(sources)
        standalone = replace(known, effects=(conflict,)).restore()
        with pytest.raises(ValueError, match="Conflicting"):
            Quantity.stack([known.restore(), standalone])
        with pytest.raises(ValueError, match="Conflicting"):
            first.covariance(standalone)
        with pytest.raises(ValueError, match="Conflicting"):
            first - standalone

    # The early entry from the failed load was never registered.
    revised = replace(new, effects=(replace(new.effects[0], name="revised"),))
    assert revised.restore(sources).uncertainty.missing == ("revised",)
    assert known.restore(sources).covariance(first).value == 1


def test_invalid_records_do_not_construct_sparse_matrices():
    value = QuantityState.capture(Quantity(0, uncertainty=1))
    effect = value.effects[0]
    for changes in (
        dict(key="invalid"),
        dict(width=0),
        dict(known="no"),
        dict(name=" "),
        dict(indices=np.array([1])),
        dict(indices=np.array([0.0])),
        dict(data=np.array([np.nan])),
        dict(indptr=np.array([1, 1])),
        dict(indptr=np.array([0, 2])),
        dict(indices=np.array([0, 0]), indptr=np.array([0, 2]), data=np.ones(2)),
    ):
        with pytest.raises(ValueError):
            replace(value, effects=(replace(effect, **changes),)).restore()
    with pytest.raises(ValueError, match="Duplicate"):
        replace(value, effects=(effect, effect)).restore()
    with pytest.raises(ValueError, match="finite"):
        replace(value, nominal=np.nan * u.mm).restore()
    with pytest.raises(TypeError):
        QuantityState.capture(1 * u.mm)
    with pytest.raises(TypeError):
        value.restore({})
    with pytest.raises(TypeError):
        replace(value, effects=("invalid",)).restore()
