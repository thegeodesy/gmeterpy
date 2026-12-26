"""Public imports used by scripts and by the command-line tools."""

import subprocess
import sys
from importlib.util import find_spec

import numpy as np
import pandas as pd
import pytest

import gmeterpy as gm


def test_package_alias_in_fresh_interpreter(tmp_path):
    # An earlier import in the test suite could already have bound every
    # submodule on the package, masking a broken first access through gm.
    script = """
import sys
import gmeterpy as gm

assert gm.__version__
assert {"analysis", "core", "io", "meters", "models"} <= set(dir(gm))
assert "gmeterpy.meters" not in sys.modules

assert gm.meters.GABLProject is gm.meters.gabl.GABLProject
assert issubclass(gm.meters.GABLProject, gm.core.Readings)
assert callable(gm.io.read_prolet)
assert callable(gm.io.read_tsf)
assert callable(gm.models.ocean_loading.ocean_loading)
assert callable(gm.meters.gabl.corrections.ocean_loading)
assert callable(gm.meters.gabl.process_project)
assert "gmeterpy.cli.gabl" not in sys.modules
assert "gmeterpy.models.tides._pygtide" not in sys.modules
assert "gmeterpy.plotting.absolute" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", script], cwd=tmp_path, check=True)


@pytest.mark.parametrize(
    "path",
    [
        "core.adjustment",
        "core.dmatrices",
        "core.gvalues",
        "corrections",
        "meters.tsoft",
        "stats",
    ],
)
def test_removed_imports(path):
    spec = find_spec(f"gmeterpy.{path}")

    # A local checkout can retain an empty namespace containing __pycache__.
    assert spec is None or spec.origin is None


def test_fit_and_evaluate_vertical_profile():
    heights = np.array([0.0, 0.2, 0.5, 1.0])
    gravity = -300 * heights + 2 * heights**2
    observations = pd.DataFrame({"level": heights, "g": gravity})

    fit = gm.analysis.fit_gravity(observations, deg=2)
    profile = np.poly1d([fit.params["b"], fit.params["a"], 0.0])
    change = gm.models.polynomial_vgg_correction(0.5, 1.0, profile)

    np.testing.assert_allclose(fit.params, [-300, 2])
    assert change == pytest.approx(-148.5)
