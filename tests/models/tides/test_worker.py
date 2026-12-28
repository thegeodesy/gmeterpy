"""End-to-end checks of ETERNA's data source and process lifetime."""

import os
import subprocess
import sys
from pathlib import Path
from shutil import copyfile

import astropy_iers_data as iers
import numpy as np
import pygtide
import pytest
from thegeodesy import u
from thegeodesy.referencing import Epoch

from gmeterpy.models._iers import installed_orientation
from gmeterpy.models.tides import _pygtide, solid_earth_tide
from gmeterpy.models.tides._worker import _check_binary


def _correction(times, longitude=12):
    return solid_earth_tide(times, 45 * u.deg, longitude * u.deg, 100 * u.m)


def test_source_change_replaces_worker(tmp_path, monkeypatch):
    # Retain a short piece of C04 and perturb only one UT1-UTC entry. This
    # detects a worker reusing a previous file even if both cover the dates.
    table = installed_orientation(
        Epoch.from_iso("2020-06-01", scale="utc"), "final", component="ut1"
    )
    index = int(np.flatnonzero(table.days == np.datetime64("2020-06-01"))[0])
    lines = Path(iers.IERS_B_FILE).read_text(encoding="ascii").splitlines(keepends=True)
    rows = lines[6 + index - 1 : 6 + index + 4]
    source = tmp_path / "iers-b"
    source.write_text("".join(lines[:6] + rows), encoding="ascii")
    monkeypatch.setattr(iers, "IERS_B_FILE", str(source))

    hours = Epoch.from_iso(
        [f"2020-06-01T{hour:02d}:00:00" for hour in range(24)], scale="utc"
    )
    tomorrow = Epoch.from_iso("2020-06-02", scale="utc")
    before = _correction(hours)
    worker = _pygtide._worker
    following = _correction(tomorrow)

    # One UT1 second rotates the tidal argument by 15 arcseconds.
    shift = 0.25
    reference = _correction(hours, longitude=12 + shift / 240)
    assert _pygtide._worker is worker

    dut1 = table.ut1_utc[index]
    rows[1] = rows[1].replace(f"{dut1:12.7f}", f"{dut1 + shift:12.7f}")
    source.write_text("".join(lines[:6] + rows), encoding="ascii")
    after = _correction(hours)

    assert worker.process.poll() is not None
    assert not worker.directory.exists()
    assert _pygtide._worker is not worker
    for key in ("iers_b", "etpolut1.bin"):
        assert (
            before.metadata["inputs_sha256"][key]
            != after.metadata["inputs_sha256"][key]
        )

    assert np.max(np.abs(after.quantity.magnitude - before.quantity.magnitude)) > 1e-4
    np.testing.assert_allclose(
        after.quantity.magnitude, reference.quantity.magnitude, atol=2e-7, rtol=0
    )
    np.testing.assert_array_equal(
        _correction(tomorrow).quantity.magnitude, following.quantity.magnitude
    )


def test_installed_files_are_read_only(tmp_path, monkeypatch):
    _pygtide._close_worker()
    installed = Path(pygtide.__file__).parent / "commdat"
    data = tmp_path / "commdat"
    data.mkdir()

    # Supply only the required catalogue and TT offsets. Neither of
    # PyGTide's bundled pole files should be needed by the staging code.
    for name in ("ksm03.bin", "ksm03.dat", "etddt.dat"):
        copyfile(installed / name, data / name)
        (data / name).chmod(0o444)
    monkeypatch.setattr(pygtide, "__file__", str(tmp_path / "__init__.py"))

    try:
        result = _correction(Epoch.from_iso("2020-06-01", scale="utc"))
        directory = _pygtide._worker.directory
        assert result.quantity.magnitude == pytest.approx(-76.64710036, abs=2e-6)
        assert not (data / "etpolut1.bin").exists()
        assert not (data / "etpolut1.dat").exists()
        assert (directory / "etpolut1.bin").is_file()
    finally:
        _pygtide._close_worker()
        for path in data.iterdir():
            path.chmod(0o644)

    assert not directory.exists()


def test_corrupt_native_table(tmp_path):
    table = installed_orientation(
        Epoch.from_iso("2020-06-01", scale="utc"), "final", component="ut1"
    )
    _correction(Epoch.from_iso("2020-06-01", scale="utc"))
    path = tmp_path / "etpolut1.bin"
    copyfile(_pygtide._worker.directory / path.name, path)

    with path.open("r+b") as stream:
        stream.seek(32 + 2 * 8)
        stream.write(np.float64(1.25).tobytes())

    with pytest.raises(RuntimeError, match="disagree with IERS B"):
        _check_binary(path, table)

    path.write_bytes(b"")
    with pytest.raises(RuntimeError, match="coverage"):
        _check_binary(path, table)


def test_worker_recovery():
    time = Epoch.from_iso("2020-06-01", scale="utc")
    before = _correction(time)
    worker = _pygtide._worker
    worker.process.kill()
    worker.process.wait(timeout=10)

    after = _correction(time)

    assert not worker.directory.exists()
    assert before.quantity.magnitude == after.quantity.magnitude


def test_unguarded_script_and_cleanup(tmp_path):
    # Run in a fresh, single-threaded interpreter. The caller also exercises
    # the fork start method on Linux, where the parent may own a live worker.
    work = tmp_path / "pole μGal"
    work.mkdir()
    # Deliberately call run() at module scope, without a __main__ guard.
    client = Path(__file__).with_name("worker_client.py")
    script = work / "predict.py"
    script.write_text(
        client.read_text(encoding="utf-8") + "\nrun()\n", encoding="utf-8"
    )
    environment = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")

    subprocess.run(
        [sys.executable, str(script)], cwd=work, check=True, timeout=90, env=environment
    )

    directory = Path((work / "directory.txt").read_text(encoding="utf-8"))
    assert directory.parent == work.resolve()
    assert not directory.exists()
