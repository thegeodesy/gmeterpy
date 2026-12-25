"""Own a private PyGTide data directory and the interpreter that uses it."""

import json
import shutil
import subprocess
import sys
from contextlib import suppress
from hashlib import file_digest
from multiprocessing.util import Finalize
from pathlib import Path
from struct import unpack
from tempfile import mkdtemp

import numpy as np
import pygtide


def _write_earth_orientation(path, table):
    """Write ETERNA's ETPOLC format 17004 at the precision of IERS C04."""
    tai_ut1 = table.tai_utc - table.ut1_utc
    columns = (table.days, table.mjd, table.x, table.y, table.ut1_utc, tai_ut1)

    with path.open("w", encoding="ascii", newline="\n") as stream:
        stream.write(
            "IERS B at UTC midnight. Pole coordinates in arcsec, offsets in seconds.\n"
        )
        stream.write("C" + "*" * 64 + "\n")

        for day, mjd, x, y, dut1, dtai in zip(*columns, strict=True):
            date = str(day).replace("-", "")
            line = f"{date} 000000{mjd:10.3f}{x:10.6f}{y:10.6f}{dut1:10.7f}{dtai:10.7f}"
            if len(line) != 65:
                raise ValueError(f"IERS B record exceeds ETERNA field width on {day}")
            stream.write(line + "\n")

        stream.write("99999999\n")


def _check_binary(path, table):
    """Check every midnight ETERNA converted before returning any prediction."""
    # ETPOLC uses 32-byte direct-access records in native byte order. The
    # header gives the first MJD and the record count including the header.
    with path.open("rb") as stream:
        header = stream.read(32)
        if len(header) != 32 or unpack("=ii", header[:8]) != (
            table.mjd[0],
            len(table.days) + 1,
        ):
            raise RuntimeError("Unexpected ETERNA UT1 coverage")

        values = np.fromfile(stream, dtype="=f8")

    expected = np.column_stack(
        (table.x, table.y, table.ut1_utc, table.tai_utc - table.ut1_utc)
    )
    if values.size != expected.size or not np.allclose(
        values, expected.ravel(), rtol=0, atol=1e-10
    ):
        raise RuntimeError("ETERNA time data disagree with IERS B")


class TideWorker:
    """Keep ETERNA's saved Fortran file state confined to one data snapshot."""

    def __init__(self, table):
        self.table = table
        self.directory = Path(mkdtemp(prefix="gmeterpy-tides-"))
        self.inputs = None

        try:
            source = Path(pygtide.__file__).parent / "commdat"
            for name in ("ksm03.bin", "ksm03.dat", "etddt.dat"):
                shutil.copyfile(source / name, self.directory / name)

            # With no binary present ETPOLC builds one from this file on
            # its first prediction. The installed package stays read-only.
            _write_earth_orientation(self.directory / "etpolut1.dat", table)

            # A new interpreter avoids inheriting an open Fortran unit via
            # fork and does not execute the caller's top-level script again.
            self.process = subprocess.Popen(
                [sys.executable, "-m", f"{__package__}._etpred"],
                cwd=self.directory,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
                encoding="utf-8",
            )
        except BaseException:
            shutil.rmtree(self.directory)
            raise

        # Forked multiprocessing clients may exit without running atexit
        # handlers. Finalize also ties cleanup to the creating process.
        self._finalize = Finalize(None, self._shutdown, exitpriority=10)

    def close(self):
        """Stop this worker and release its private files once."""
        self._finalize()

    def _shutdown(self):
        # communicate() may create reader threads on Windows, which is
        # unsafe at interpreter shutdown. EOF tells the idle worker to exit.
        with suppress(OSError):
            self.process.stdin.close()
        self.process.stdout.close()

        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()

        shutil.rmtree(self.directory)

    def _inputs(self):
        _check_binary(self.directory / "etpolut1.bin", self.table)

        inputs = {"iers_b": self.table.source_sha256}
        for name in ("ksm03.bin", "etddt.dat", "etpolut1.bin"):
            with (self.directory / name).open("rb") as stream:
                inputs[name] = file_digest(stream, "sha256").hexdigest()

        return inputs

    def periodic(self, station, latitude, start, hours, step):
        """Request one regular UTC grid and its wave groups from ETERNA.

        Parameters
        ----------
        station : tuple of float
            Geodetic latitude and east longitude in degrees, followed by
            ellipsoidal height in metres, all referred to WGS84.
        latitude : float
            Geocentric latitude in radians for the DDW99 response.
        start : pandas.Timestamp
            UTC midnight at the start of the prediction.
        hours : int
            Positive number of hours to the final grid point.
        step : int
            Sampling interval in seconds, either 60 or 3600.

        Returns
        -------
        values : numpy.ndarray
            Periodic additive corrections in µGal, including both endpoints.
        groups : list of list
            Frequency bounds, amplitude factor and phase for each band.

        Raises
        ------
        ValueError
            If the engine rejects a station or a wave's response.
        RuntimeError
            If the worker exits unexpectedly or its generated time file,
            prediction grid or wave selection is inconsistent.
        """
        request = [station, latitude, start.isoformat(), hours, step]
        try:
            self.process.stdin.write(json.dumps(request, allow_nan=False) + "\n")
            self.process.stdin.flush()
            line = self.process.stdout.readline()
        except OSError as exc:
            raise RuntimeError("Lost connection to the PyGTide worker") from exc

        if not line:
            raise RuntimeError("PyGTide worker exited without a result")

        response = json.loads(line)
        if "error" in response:
            error = ValueError if response["error"] == "ValueError" else RuntimeError
            raise error(response["message"])

        if self.inputs is None:
            self.inputs = self._inputs()

        values = np.asarray(response["values"], dtype=float)
        if values.shape != (hours * 3600 // step + 1,):
            raise RuntimeError("Unexpected PyGTide time grid")

        return values, response["groups"]
