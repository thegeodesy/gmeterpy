"""Rebuild the synthetic GOT5.5 and RE14 archives with h5netcdf and h5py.

Only the Greenwich node at the equator carries a load. A second node at
90° E has zero amplitude but is ocean. The two meshes differ in resolution
and in the longitude index of Greenwich. No NASA values are included.
"""

from gzip import GzipFile
from io import BytesIO
from pathlib import Path
from tarfile import TarInfo
from tarfile import open as open_tar

import h5netcdf
import numpy as np


def ocean_grid(wave, index, long_period):
    n = 6 if long_period else 4
    lat = np.linspace(-90, 90, n + 1, dtype="f4")
    lon = np.arange(2 * n, dtype="f4") * (180 / n)
    if long_period:
        lon += 180 / n

    fill = np.float32(9.96921e36)
    amp = np.full((lat.size, lon.size), fill)
    lag = amp.copy()
    amp[n // 2, lon % 360 == 0] = index * 10
    lag[n // 2, lon % 360 == 0] = 90
    amp[n // 2, lon == 90] = 0
    lag[n // 2, lon == 90] = 360

    stream = BytesIO()
    with h5netcdf.File(stream, "w") as grid:
        grid.attrs["Constituent"] = wave
        if long_period:
            grid.attrs["Name"] = "Model RE14 :: Dynamic long-period ocean tides"
        else:
            grid.attrs["Title"] = "GOT5.5 ocean tidal elevations"
        grid.attrs["example"] = "Artificial ocean heights"
        grid.dimensions = {"lat": lat.size, "lon": lon.size}

        north = grid.create_variable("latitude", ("lat",), data=lat)
        east = grid.create_variable("longitude", ("lon",), data=lon)
        north.attrs["units"] = "degrees north"
        east.attrs["units"] = "degrees east"

        for name, values, units in (
            ("amplitude", amp, "cm"),
            ("phase", lag, "degrees"),
        ):
            var = grid.create_variable(
                name, ("lat", "lon"), data=values, fillvalue=fill
            )
            var.attrs["units"] = units
    return stream.getvalue()


def write_example(stream, long_period):
    waves = (
        ("Mm", "Mf", "Ssa")
        if long_period
        else ("Q1", "O1", "P1", "K1", "N2", "M2", "S2", "K2")
    )
    with open_tar(fileobj=stream, mode="w") as archive:
        # Reverse order tests that wave names, not positions, determine output.
        for index, wave in reversed(
            list(enumerate(waves, start=9 if long_period else 1))
        ):
            if long_period:
                name = f"./RE14_LongPeriodTides/oceantides/{wave}_RE14_oceantide.nc"
            else:
                name = f"./GOT5.5/ocean_tides/{wave.lower()}.nc"
            raw = ocean_grid(wave, index, long_period)
            member = TarInfo(name)
            member.size = len(raw)
            archive.addfile(member, BytesIO(raw))


if __name__ == "__main__":
    directory = Path(__file__).parent
    with GzipFile(directory / "got5.5.tar.gz", "wb", mtime=0) as stream:
        write_example(stream, False)
    with (directory / "re14.tar").open("wb") as stream:
        write_example(stream, True)
