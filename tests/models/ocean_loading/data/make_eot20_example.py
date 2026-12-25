"""Rebuild the synthetic ocean_tides.zip with h5netcdf and h5py.

The ten tiny NetCDF-4 files use an artificial 45° grid. Only the two
copies of the equatorial Greenwich node are wet. Different heights there
test the meridian weights, phase sign and handling of a zero quadrature.
No observations or atlas values are included.
"""

from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import h5netcdf
import numpy as np


def ocean_grid(wave, index):
    height = np.zeros((5, 9), dtype=complex)
    height[2, 0] = 6 * index
    height[2, -1] = -8j * index
    fields = {
        "real": height.real,
        "imag": -height.imag,
        "amplitude": abs(height),
        "phase": -np.angle(height, deg=True),
    }

    stream = BytesIO()
    with h5netcdf.File(stream, "w") as grid:
        grid.attrs["project"] = "EOT20"
        grid.attrs["product_version"] = "1.0.0"
        grid.attrs["title"] = "Synthetic example, ocean tide component"
        grid.dimensions = {"lat": 5, "lon": 9}

        lat = grid.create_variable("lat", ("lat",), data=np.linspace(-90, 90, 5))
        lon = grid.create_variable("lon", ("lon",), data=np.linspace(0, 360, 9))
        lat.attrs["units"] = "degrees_north"
        lon.attrs["units"] = "degrees_east"

        for name, values in fields.items():
            var = grid.create_variable(name, ("lat", "lon"), data=values, fillvalue=0.0)
            component = "imaginary" if name == "imag" else name
            var.attrs["long_name"] = (
                f"Ocean tide {component} component at {wave} frequency"
            )
            var.attrs["units"] = "degrees" if name == "phase" else "cm"
    return stream.getvalue()


if __name__ == "__main__":
    waves = ("Q1", "O1", "P1", "K1", "N2", "M2", "S2", "K2", "MM", "MF")
    with ZipFile(Path(__file__).with_name("ocean_tides.zip"), "w") as archive:
        for index, wave in enumerate(waves, start=1):
            path = ZipInfo(f"ocean_tides/{wave}_ocean_eot20.nc")
            archive.writestr(path, ocean_grid(wave, index), compress_type=ZIP_DEFLATED)
