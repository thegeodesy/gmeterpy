"""Compare the directed-tie fit with independent floating-level and analytical controls."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose
from thegeodesy import u
from thegeodesy.metrology import Quantity

from gmeterpy.analysis import (
    fit_floating_gravity,
    fit_vertical_survey,
    transfer_traverse,
)
from gmeterpy.survey import RelativeTraverse


def sochi():
    return pd.read_csv(Path(__file__).parents[3] / "examples/vgfit/sochi.csv")


def fit(rows, **kwargs):
    return fit_vertical_survey(rows, station="Sochi", height_datum="mark", **kwargs)


def test_sochi_and_fixed_level_wls():
    rows = sochi()
    levels, control = fit_floating_gravity(rows)
    result = fit(rows)
    assert len(levels) == 17 and result.dof == 7
    # Direct contrasts and floating offsets differ only by dense solve roundoff.
    assert_allclose(
        result.amplitudes.nominal.m_as(u.uGal),
        control.params[-2:],
        rtol=0,
        atol=1e-9,
    )
    assert_allclose(
        result.amplitudes.covariance(result.amplitudes).magnitude,
        control.cov_params().to_numpy()[-2:, -2:],
        atol=1e-9,
        rtol=0,
    )
    assert_allclose(
        result.level_std.magnitude, np.sqrt(control.scale), atol=1e-10, rtol=0
    )
    assert_allclose(
        result.table.residual_ugal,
        result.residuals.nominal.magnitude,
        atol=1e-10,
        rtol=0,
    )
    change = result.difference(80 * u.cm, 1.2 * u.m)
    assert_allclose(
        [change.nominal.magnitude, change.uncertainty.std.magnitude],
        [-131.611768, 0.831721],
        rtol=0,
        atol=5e-7,
    )
    with pytest.raises(ValueError, match="range"):
        result.difference(0.8 * u.m, 1.3 * u.m)
    out = result.difference(0.8 * u.m, 1.3 * u.m, allow_extrapolation=True)
    assert_allclose(out.nominal.magnitude, -163.95228, rtol=0, atol=5e-6)


def test_correlated_levels_and_ties():
    rows = sochi()
    levels, _ = fit_floating_gravity(rows)
    keys = pd.MultiIndex.from_arrays([levels.ci, (1000 * levels.h).round()])
    h = levels.h.to_numpy()
    run = levels.ci.to_numpy()
    cov = np.diag((0.8 + 0.6 * h) ** 2) + 0.25 * np.outer(h, h) * (run[:, None] == run)
    block = pd.DataFrame(cov, index=keys, columns=keys)
    known = fit(rows, level_covariance=block.iloc[::-1])
    change = known.difference(0.8 * u.m, 1.2 * u.m)
    assert_allclose(
        [change.nominal.magnitude, change.uncertainty.std.magnitude],
        [-131.603906, 0.690379],
        atol=5e-7,
        rtol=0,
    )
    assert known.level_std is None
    ties = pd.DataFrame(np.eye(len(rows)), index=rows.index, columns=rows.index)
    a = fit(rows, tie_covariance=ties)
    b = fit(rows.iloc[::-1], tie_covariance=ties.iloc[:, ::-1] * 4)
    assert_allclose(
        b.amplitudes.uncertainty.std.m_as(u.uGal),
        2 * a.amplitudes.uncertainty.std.m_as(u.uGal),
    )
    assert_allclose(
        b.amplitudes.nominal.m_as(u.uGal), a.amplitudes.nominal.m_as(u.uGal)
    )
    with pytest.raises(ValueError, match="axes"):
        fit(rows, level_covariance=block.iloc[1:])
    with pytest.raises(ValueError, match="positive definite"):
        fit(rows, tie_covariance=ties * 0)
    with pytest.raises(ValueError, match="only one"):
        fit(rows, tie_covariance=ties, level_covariance=block)


def test_profile_validation():
    rows = sochi()
    with pytest.raises(ValueError, match="degree"):
        fit(rows, degree=3)
    with pytest.raises(ValueError, match="station"):
        fit(rows.assign(station="B"))
    with pytest.raises(ValueError, match="heights"):
        fit(rows.assign(level_2=rows.level_1))
    with pytest.raises(ValueError, match="redundant"):
        fit(rows.iloc[:2])
    with pytest.raises(ValueError, match="rank"):
        fit(rows.assign(level_1=0, level_2=1, runn=range(len(rows))))


def test_shared_profile_and_height(traverse):
    from dataclasses import replace

    data = pd.DataFrame(
        dict(
            runn=[1, 2], level_1=[0, 0], level_2=[1000, 1000], delta_g=[-301.0, -299.0]
        )
    )
    a = fit_vertical_survey(data, station="A", height_datum="mark", degree=1)
    b = replace(a.profile, station="B")
    rows = traverse("AABA")
    t = RelativeTraverse(rows, "one", "zero tide", "log")
    h = Quantity(0.2 * u.m, uncertainty=1 * u.mm)
    options = dict(
        heights={1: h, 2: h, 3: 0.2 * u.m},
        height=0.7 * u.m,
        profiles={"A": a, "B": b},
        height_datum="mark",
    )

    moved = transfer_traverse(t, **options)
    assert_allclose(moved.table.transfer_ugal, -150.0)
    # Shared coefficient contributes 0.25, shared sensor height 0.09 µGal².
    change = moved.correction
    assert_allclose(
        change[0].covariance(change).magnitude, [0.34, 0.34, 0.09, 0.25], atol=1e-12
    )
    assert_allclose((change[0] - change[1]).uncertainty.std.magnitude, 0)
    assert rows.table.columns.isin(["transfer_ugal"]).sum() == 0
    with pytest.raises(ValueError, match="datum"):
        transfer_traverse(t, **(options | dict(height_datum="other")))
    with pytest.raises(ValueError, match="setup"):
        transfer_traverse(t, **(options | dict(heights={})))
    with pytest.raises(ValueError, match="already"):
        transfer_traverse(
            replace(t, readings=replace(rows, active_corrections=("c_height",))),
            **options,
        )


def test_no_independent_information_from_a_closed_triangle():
    ties = pd.DataFrame(
        dict(
            runn=[1] * 3,
            level_1=[0, 1000, 0],
            level_2=[1000, 2000, 2000],
            delta_g=[-300, -300, -600],
        )
    )
    with pytest.raises(ValueError, match="positive definite"):
        fit(ties, degree=1)


def test_floating_plot_shows_one_standard_uncertainty_without_changing_data():
    from matplotlib.figure import Figure

    fit = fit_floating_gravity(sochi())
    rows = fit.observations.copy()
    left, right = Figure().subplots(1, 2)

    assert fit.plot("Sochi", ax=left, h_ref=0.8) is left

    assert not right.lines
    curve, lower, upper = left.lines[-3:]
    heights = curve.get_ydata()
    design = np.column_stack([heights - 0.8, heights**2 - 0.8**2])
    cov = fit.results.cov_params().to_numpy()[-2:, -2:]
    expected = np.sqrt(np.sum((design @ cov) * design, axis=1))
    # Allow for subtraction of nearby plotted coordinates in µGal.
    assert_allclose(upper.get_xdata() - curve.get_xdata(), expected, atol=1e-12)
    assert_allclose(curve.get_xdata() - lower.get_xdata(), expected, atol=1e-12)
    pd.testing.assert_frame_equal(fit.observations, rows, check_exact=True)


def test_vgfit_outputs(tmp_path, monkeypatch):
    import sys

    from gmeterpy.cli import vgfit

    path = tmp_path / "values.csv"
    sochi().to_csv(path, index=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["vgfit", "-i", str(path), "-n", "Sochi"])
    original_format = pd.options.display.float_format

    vgfit.main()

    assert pd.options.display.float_format is original_format
    assert (tmp_path / "Sochi_all.png").read_bytes().startswith(b"\x89PNG")
    report = (tmp_path / "vg_Sochi_fit_all.txt").read_text()
    assert "Sochi" in report
    assert "Prediction table" in report


def test_opposite_ties_and_shared_height_origin():
    """A common unknown datum cancels even after separate unit conversions."""
    rows = pd.DataFrame(
        dict(runn=[1, 2], level_1=[0, 1000], level_2=[1000, 0], delta_g=[-303, 294]),
        index=["up", "down"],
    )
    covariance = pd.DataFrame([[4, 1], [1, 9]], index=rows.index, columns=rows.index)
    result = fit(rows, degree=1, tie_covariance=covariance.iloc[::-1])
    origin = Quantity(0 * u.mm, name="height origin")
    lower = origin + 25 * u.cm
    upper = (origin + 750 * u.mm).to(u.m)

    up = result.difference(lower, upper)
    down = result.difference(upper, lower)
    changes = Quantity.stack([up, down])

    # For design [1, -1], the gain is [2/3, -1/3] and variance is
    # 7/3 µGal² at 1 m. The half-metre transfers have opposite signs.
    # Allow dense solve and unit conversion roundoff in µGal and µGal².
    assert result.dof == 1
    assert result.table.index.tolist() == ["up", "down"]
    assert_allclose(result.residuals.nominal.m_as(u.uGal), [-3, -6], rtol=0, atol=1e-11)
    assert_allclose(changes.nominal.m_as(u.uGal), [-150, 150], rtol=0, atol=1e-11)
    assert_allclose(
        changes.covariance(changes).m_as(u.uGal**2),
        np.array([[1, -1], [-1, 1]]) * (7 / 12),
        rtol=0,
        atol=1e-13,
    )
    assert (up + down).uncertainty.std.magnitude == 0
    independent = Quantity(750 * u.mm, name="height origin")
    assert result.difference(lower, independent).uncertainty.missing


def test_aboa_centred_levels():
    # Mäkinen (2010), Table 1. Eliminate each offset by centring within sets.
    blocks = []
    for heights, gravity in [
        ([0.047, 0.982], [0, -398]),
        ([0.047, 0.982], [0, -396.4]),
        ([0.047, 0.982], [0, -402.1]),
        ([0.049, 0.788, 1.311], [0, -312.9, -527]),
        ([0.049, 0.788, 1.311], [0, -311.5, -524]),
    ]:
        block = np.column_stack([heights, np.square(heights), gravity])
        blocks.append(block - block.mean(axis=0))
    x, y = np.vstack(blocks)[:, :2], np.vstack(blocks)[:, 2]
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    covariance = np.linalg.inv(x.T @ x) * np.sum((y - x @ beta) ** 2) / 5

    raw = pd.read_csv(
        Path(__file__).parents[3] / "examples/vgfit/makinen2010_table1.csv"
    )
    rows = pd.DataFrame(
        dict(
            runn=raw.set_id,
            level_1=1000 * raw.lower_height_m,
            level_2=1000 * raw.upper_height_m,
            delta_g=raw.gravity_difference_ugal,
        )
    ).drop(index=[5, 8])
    for direction in (1, -1):
        result = fit_vertical_survey(rows, station="Aboa", height_datum="marker")
        assert result.dof == 5
        # Dense solver roundoff in µGal and µGal² for the same seven contrasts.
        assert_allclose(result.amplitudes.nominal.magnitude, beta, rtol=0, atol=1e-9)
        assert_allclose(
            result.amplitudes.covariance(result.amplitudes).magnitude,
            covariance,
            rtol=0,
            atol=1e-9,
        )
        change = result.difference(0.05 * u.m, 1.2 * u.m)
        assert_allclose(
            change.nominal.magnitude, [1.15, 1.4375] @ beta, rtol=0, atol=1e-9
        )
        if direction == 1:
            residuals = result.table.residual_ugal
            rows = rows.assign(
                level_1=rows.level_2, level_2=rows.level_1, delta_g=-rows.delta_g
            )
        else:
            assert_allclose(result.table.residual_ugal, -residuals, rtol=0, atol=1e-9)
