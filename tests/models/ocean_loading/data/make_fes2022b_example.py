"""Rebuild the artificial FES2022b grids with h5netcdf and h5py.

The two Greenwich half cells at the equator carry a load. The wet node
at 90° E has zero amplitude. No AVISO data are included.
"""

from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import h5netcdf
import numpy as np


def ocean_grid(wave, index):
    lat = np.linspace(-90, 90, 5)
    lon = np.linspace(0, 360, 9)
    fill = np.float32(2**64)
    amplitude = np.full((lat.size, lon.size), fill)
    phase = amplitude.copy()
    amplitude[2, [0, 2, -1]] = [6 * index, 0, 14 * index]
    phase[2, [0, 2, -1]] = [-90, 180, -90]
    if wave == "Ssa":
        phase[2, [0, -1]] = [-180, 180]

    stream = BytesIO()
    with h5netcdf.File(stream, "w") as grid:
        grid.attrs["title"] = "FES2022 tide elevations"
        grid.attrs["product_version"] = "b"
        grid.attrs["example"] = "Artificial ocean heights"
        grid.dimensions = {"lat": lat.size, "lon": lon.size}

        north = grid.create_variable("lat", ("lat",), data=lat)
        east = grid.create_variable("lon", ("lon",), data=lon)
        north.attrs["units"] = "degrees_north"
        east.attrs["units"] = "degrees_east"
        east.attrs["valid_max"] = 0.0

        for name, values, units, label in (
            ("amplitude", amplitude, "cm", "amplitude"),
            ("phase", phase, "degrees", "phaselag"),
        ):
            field = grid.create_variable(
                name,
                ("lat", "lon"),
                data=values,
                fillvalue=fill,
                chunks=(3, 4),
                compression="gzip",
                shuffle=True,
            )
            field.attrs["units"] = units
            field.attrs["long_name"] = (
                f"Sea surface height {label} due to non equilibrium ocean tide at {wave} frequency"
            )

    return stream.getvalue()


if __name__ == "__main__":
    waves = ("Q1", "O1", "P1", "K1", "N2", "M2", "S2", "K2", "Mm", "Mf", "Ssa")
    with ZipFile(Path(__file__).with_name("fes2022b.zip"), "w") as atlas:
        for index, wave in enumerate(waves, start=1):
            member = ZipInfo(f"{wave.lower()}_fes2022.nc")
            atlas.writestr(member, ocean_grid(wave, index), compress_type=ZIP_DEFLATED)
