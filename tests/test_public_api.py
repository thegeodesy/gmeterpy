"""Public imports used by scripts and by the command-line tools."""

import subprocess
import sys
from importlib.util import find_spec
from pkgutil import iter_modules

import numpy as np
import pandas as pd
import pytest

import gmeterpy as gm


def test_package_owners():
    packages = {module.name for module in iter_modules(gm.__path__) if module.ispkg}
    assert packages == {
        "analysis",
        "cli",
        "io",
        "meters",
        "models",
        "survey",
    }
    assert packages <= set(gm.__all__)
    assert {"core", "data", "corrections", "stats", "plotting"}.isdisjoint(dir(gm))


def test_package_alias_in_fresh_interpreter(tmp_path):
    # An earlier import in the test suite could already have bound every
    # submodule on the package, masking a broken first access through gm.
    script = """
import sys
import gmeterpy as gm

import thegeodesy
assert gm.u is thegeodesy.u
assert "Quantity" not in dir(gm)
assert gm.__version__
assert {"analysis", "survey", "io", "meters", "models"} <= set(dir(gm))
assert "gmeterpy.meters" not in sys.modules

assert "freefall" in dir(gm.meters)
assert callable(gm.meters.freefall.FreeFallDrop)
assert "gmeterpy.meters.gabl" not in sys.modules
assert gm.meters.GABLProject is gm.meters.gabl.GABLProject
assert issubclass(gm.meters.GABLProject, gm.survey.Readings)
assert "gmeterpy.io.resources" not in sys.modules
assert callable(gm.io.read_prolet)
from gmeterpy.io import resources
assert gm.io.resources is resources
assert {"data", "core"}.isdisjoint(dir(gm))
assert callable(gm.io.read_tsf)
assert callable(gm.models.ocean_loading.ocean_loading)
assert callable(gm.meters.gabl.corrections.ocean_loading)
assert callable(gm.meters.gabl.process_project)
assert "gmeterpy.cli.gabl" not in sys.modules
assert "gmeterpy.models.tides._pygtide" not in sys.modules
assert "plotting" not in dir(gm)
assert "matplotlib.pyplot" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", script], cwd=tmp_path, check=True)


@pytest.mark.parametrize(
    "path",
    [
        "constants",
        "units",
        "uncertainty",
        "core",
        "corrections",
        "data",
        "meters.tsoft",
        "meters.gabl._archive",
        "plotting",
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


@pytest.mark.parametrize(
    ("action", "unrelated"),
    [
        (
            "from gmeterpy.meters.scintrex import ScintrexCG5, ScintrexCG6\n"
            "assert gm.meters.ScintrexCG5 is ScintrexCG5\n"
            "assert gm.meters.ScintrexCG6 is ScintrexCG6",
            [
                "meters.gabl",
                "meters.gphone",
                "analysis.table_network",
                "analysis",
            ],
        ),
        (
            "mean, std = gm.analysis.weighted_mean([2., 5.], [1., 2.], method='propagated')\n"
            "assert abs(mean - 2.6) < 1e-14 and abs(std**2 - 0.8) < 1e-14",
            ["meters", "models", "survey", "analysis.network", "analysis.reml"],
        ),
        (
            "from gmeterpy.survey import Readings\n"
            "assert gm.survey.Readings is Readings",
            ["survey.stations", "survey.relative", "meters", "models", "analysis"],
        ),
        (
            "assert callable(gm.analysis.FloatingGravityFit.plot)\n"
            "assert callable(gm.analysis.RelativeReadingsResults.plot_processing)",
            ["analysis._reading_plots", "analysis._vgrad_plot", "meters", "models"],
        ),
        (
            "assert callable(gm.analysis.TableNetwork)",
            ["meters", "models", "analysis.network", "analysis.reml"],
        ),
        (
            "assert callable(gm.io.resources.check)",
            ["io.blq", "io.prolet", "io.tsoft", "meters", "models", "analysis"],
        ),
        (
            "assert callable(gm.models.VerticalGravityProfile)",
            ["meters", "models.ocean_loading", "models.tides", "analysis"],
        ),
    ],
)
def test_independent_imports(tmp_path, action, unrelated):
    script = f"""
import sys
import gmeterpy as gm

{action}
for name in {unrelated!r}:
    assert 'gmeterpy.' + name not in sys.modules, name
for module in ('matplotlib.pyplot','statsmodels.api','gmeterpy.cli'):
    assert module not in sys.modules, module
"""
    subprocess.run([sys.executable, "-c", script], cwd=tmp_path, check=True)


@pytest.mark.parametrize(
    "package",
    [gm.analysis, gm.models, gm.meters, gm.meters.scintrex, gm.survey],
)
def test_public_names_resolve(package):
    assert set(package.__all__) <= set(dir(package))
    for name in package.__all__:
        assert getattr(package, name) is getattr(package, name)
    with pytest.raises(AttributeError, match="absent_name"):
        _ = package.absent_name


def test_instruments_share_one_readings_class():
    from gmeterpy.survey.readings import Readings

    assert gm.survey.Readings is Readings
    assert "core" not in gm.__all__
    for instrument in (
        gm.meters.ScintrexCG5,
        gm.meters.ScintrexCG6,
        gm.meters.GABLProject,
        gm.meters.gPhone,
    ):
        assert issubclass(instrument, Readings)
