"""Absolute gravity controls for transfer, reordering and joint use."""

import numpy as np
from numpy.testing import assert_allclose
from thegeodesy import u

from gmeterpy.analysis import Occupations


def test_reordered_fitted_visits_and_common_reference(repeated_campaign, tmp_path):
    for key, visit in repeated_campaign.items():
        visit.save(tmp_path / key)

    visits = Occupations.from_files({k: tmp_path / k for k in "CAB"})
    assert tuple(visits) == ("C", "A", "B")

    expected = []
    independent = []
    for key, restored in visits.items():
        original = repeated_campaign[key]
        assert restored.acquisition_id == original.acquisition_id
        assert restored.observation_ids == original.observation_ids
        assert len(restored.observation_ids) == 60
        assert (restored.station, restored.point, restored.instrument) == (
            "A",
            "bolt",
            "G1",
        )
        assert (restored.start, restored.end) == (original.start, original.end)
        assert restored.height == 1.3 * u.m and restored.height_datum == "mark"
        assert (
            restored.tide_system == "zero-tide" and restored.correction_basis == "test"
        )

        rows = restored.revision.drop_contributions
        before = original.revision.drop_contributions
        for name in (
            "id",
            "accepted",
            "weight",
            "c_polar",
            "c_atm",
            "c_dop",
            "c_vac",
            "c_height",
        ):
            np.testing.assert_array_equal(
                rows[name].to_numpy(), before[name].to_numpy()
            )
        assert rows.accepted.sum() == 48
        assert (rows.weight[~rows.accepted] == 0).all()
        assert_allclose(rows.weight.sum(), 1, atol=5e-16, rtol=0)

        # Downward gravity, height positive upwards, gradient -300 µGal/m.
        height = -300 * (1.3 - rows.h_eff)
        assert_allclose(rows.c_height, height, rtol=0, atol=1e-13)
        corrected = rows.g + rows.c_polar + rows.c_vac + rows.c_atm + rows.c_dop
        expected.append(rows.weight @ (corrected + height))

        # Remove the 2 µGal reference common to every corrected drop. The
        # remaining within-visit covariance includes correlated corrections.
        drops = original.revision.diagnostics().drops
        noise = drops.covariance().m_as(u.uGal**2) - 4
        accepted = rows.loc[rows.accepted].set_index("id")
        weights = accepted.weight.reindex(drops.table.id).to_numpy()
        independent.append(weights @ noise @ weights)

    values = visits.gravity
    covariance = np.diag(independent) + 4
    # A few binary64 rounding steps at about 10^9 µGal.
    assert_allclose(values.nominal.m_as(u.uGal), expected, atol=1e-6, rtol=0)
    assert_allclose(
        values.covariance(values).m_as(u.uGal**2), covariance, atol=2e-14, rtol=0
    )
    cross = values.covariance(repeated_campaign["A"].gravity)
    assert_allclose(cross.m_as(u.uGal**2), covariance[:, 1], atol=2e-14, rtol=0)

    ties = visits.differences([("A", "B"), ("B", "C")])
    assert ties.pairs == (("A", "B"), ("B", "C"))
    incidence = np.array([[0, -1, 1], [1, 0, -1]])
    assert_allclose(
        ties.gravity.nominal.m_as(u.uGal), incidence @ expected, atol=2e-6, rtol=0
    )
    assert_allclose(
        ties.covariance().m_as(u.uGal**2),
        incidence @ np.diag(independent) @ incidence.T,
        atol=2e-14,
        rtol=0,
    )

    fit = visits.consistency()
    precision = 1 / np.array(independent)
    weights = precision / precision.sum()
    assert_allclose(fit.table.weight, weights, rtol=0, atol=5e-13)
    assert_allclose(
        fit.gravity.nominal.m_as(u.uGal), weights @ expected, atol=1e-6, rtol=0
    )
    variance = fit.gravity.covariance(fit.gravity).m_as(u.uGal**2)
    assert_allclose(variance, 4 + 1 / precision.sum(), atol=2e-14, rtol=0)
