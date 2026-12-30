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
