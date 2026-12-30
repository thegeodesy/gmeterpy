"""End-to-end vertical survey inspection."""

from io import StringIO
from pathlib import Path

import numpy as np
import pytest
from thegeodesy import u

from gmeterpy.analysis import fit_vertical_survey, vertical_closures
from gmeterpy.io import read_vertical_ties

EXAMPLES = Path(__file__).parents[3] / "examples/vgfit"


def test_graph_and_campaigns():
    rows = read_vertical_ties(
        StringIO(
            "campaign_id,runn,a,b,d,tie_id\nA,01,0,1,-.3,x\nA,01,1,2,-.3,y\nA,01,2,0,.601,z\nB,01,0,1,-.31,w\nB,01,2,3,-.29,q"
        ),
        columns=dict(level_1="a", level_2="b", delta_g="d"),
        height_unit="m",
        gravity_unit="mGal",
    )
    checks = vertical_closures(rows)
    assert rows.runn.iloc[0] == ("A", "01")
    assert checks.components.tolist() == [1, 1, 1, 2, 2]
    assert checks.tree_edge.tolist() == [True, True, False, True, True]
    assert checks.loc["z", "closure_ugal"] == pytest.approx(1)
    assert rows.loc["y", "level_1"] == 1000


def test_aboa_graph():
    rows = read_vertical_ties(EXAMPLES / "makinen2010_table1.csv")
    checks = vertical_closures(rows)
    assert checks.index[~checks.tree_edge].tolist() == [6, 9]
    np.testing.assert_allclose(checks.closure_ugal.dropna(), 0, atol=1e-10)
    fit = fit_vertical_survey(
        rows[checks.tree_edge], station="Aboa", height_datum="marker"
    )
    assert fit.dof == 5
    assert fit.difference(0.1 * u.m, 1 * u.m).nominal.magnitude < 0


@pytest.mark.parametrize("degree", [1, 2])
def test_profile_review(degree):
    rows = read_vertical_ties(EXAMPLES / "sochi.csv")
    fit = fit_vertical_survey(rows, station="Sochi", height_datum="mark", degree=degree)
    h = np.array([0.7, 1.1])
    gradient = fit.gradient(70 * u.cm)
    assert fit.profile.gradient(h)[0] == pytest.approx(gradient.nominal.magnitude)
    np.testing.assert_allclose(
        fit.profile.curvature(h), fit.curvature().nominal.magnitude
    )
    # The midpoint rule integrates a linear gradient exactly, including its errors.
    delta = fit.difference(0.4 * u.m, 1 * u.m) - gradient * (0.6 * u.m)
    assert abs(delta.nominal.magnitude) < 1e-10
    assert delta.uncertainty.std.magnitude < 1e-10
    with pytest.raises(ValueError, match="range"):
        fit.gradient(2 * u.m)
    assert fit.set_diagnostics["count"].tolist() == [2] + [1] * 7
    d = fit.diagnostics
    np.testing.assert_allclose(
        d.prediction_ugal,
        fit.profile.difference(
            rows.level_1.to_numpy() / 1000, rows.level_2.to_numpy() / 1000
        ),
        atol=1e-10,
        rtol=0,
    )
    assert np.isfinite(d.standardised).all()
