"""Run the GABL ocean loading example as a user would from a checkout."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from astropy.time import Time

from gmeterpy.io import read_blq
from gmeterpy.models.ocean_loading import ocean_loading


def test_gabl_ocean_loading_example(tmp_path):
    root = Path(__file__).resolve().parents[3]
    if not (root / "pyproject.toml").exists():
        pytest.skip("Isolated distribution checks copy only the tests directory")

    script = root / "examples" / "gabl" / "ocean_loading.py"
    output = tmp_path / "example run"
    subprocess.run(
        [sys.executable, str(script), "--output", str(output)],
        cwd=tmp_path,
        check=True,
    )

    loaded = output / "with_loading"
    control = output / "without_loading"
    report = json.loads((loaded / "ocean_loading.json").read_text(encoding="utf-8"))
    assert report["source"] == "blq"
    assert report["body_tide"]["source"] == "pygtide"
    assert report["point"] == "DEMO"
    assert report["requested_admittance"] == "auto"
    assert report["admittance"] == "full"
    assert report["line_count"] == 342
    assert report["ssa_inferred"]
    assert report["earth_orientation"]["status"] == "final"

    drops = pd.read_fwf(loaded / "drops.txt", skiprows=[1])
    baseline = pd.read_fwf(control / "drops.txt", skiprows=[1])
    assert "c_ocean" not in baseline
    assert len(drops) == report["drop_count"] == 80
    assert drops.accepted.sum() == 79
    pd.testing.assert_series_equal(drops.accepted, baseline.accepted)
    pd.testing.assert_series_equal(drops.g, baseline.g)

    # These synthetic drops fall on whole UTC seconds. Each text report
    # rounds independently to 0.01 µGal, including both gravity columns.
    epochs = Time(["2025-01-01T" + clock for clock in drops.time], scale="utc")
    site = read_blq(output / "DEMO.blq").gravity_harmonics()
    expected = ocean_loading(epochs, site, admittance="full").value
    np.testing.assert_allclose(drops.c_ocean, expected, atol=0.005, rtol=0)
    np.testing.assert_allclose(
        drops.g_result - baseline.g_result, expected, atol=0.01, rtol=0
    )
