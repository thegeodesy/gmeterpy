"""Verify an installed gravity distribution with and without data retrieval."""

import sys
import sysconfig
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path

import gmeterpy
from gmeterpy.io import resources

assert (
    Path(gmeterpy.__file__)
    .resolve()
    .is_relative_to(Path(sysconfig.get_path("purelib")).resolve())
)
assert gmeterpy.__version__ == version("gmeterpy")
assert gmeterpy.__version__ not in ("0.0.0", "0+unknown", "0.0.0.dev0")
assert resources.DATASETS and "pooch" not in sys.modules
assert (find_spec("pooch") is not None) == (sys.argv[1] == "fetch")
