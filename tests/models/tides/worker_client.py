"""Exercise the lifetime of a prediction worker in a standalone script."""

import multiprocessing
import sys
import tempfile
from pathlib import Path

from astropy.time import Time
from thegeodesy import u

from gmeterpy.models.tides import _pygtide, solid_earth_tide


def predict():
    return solid_earth_tide(Time("2020-06-01"), 45 * u.deg, 12 * u.deg, 100 * u.m)


def predict_in_child():
    predict()
    Path("child.txt").write_text(str(_pygtide._worker.directory), encoding="utf-8")


def run():
    tempfile.tempdir = str(Path.cwd())
    before = predict()
    parent = _pygtide._worker
    Path("directory.txt").write_text(str(parent.directory), encoding="utf-8")

    if sys.platform == "linux":
        child = multiprocessing.get_context("fork").Process(target=predict_in_child)
        child.start()
        child.join(timeout=60)
        if child.is_alive():
            child.kill()
            child.join()
        assert child.exitcode == 0

        directory = Path(Path("child.txt").read_text(encoding="utf-8"))
        assert directory != parent.directory
        assert not directory.exists()
        assert parent.directory.exists()
        assert predict().quantity.magnitude == before.quantity.magnitude
        assert _pygtide._worker is parent
