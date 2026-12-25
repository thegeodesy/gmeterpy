"""Compatibility imports and the historical automatic pole lookup."""

import warnings

import numpy as np
from astropy.utils import iers

from gmeterpy.models.polar_motion import polar_motion_correction

__all__ = ["get_polar_motion", "polar_motion_correction"]

STATUS = {
    iers.FROM_IERS_B: "IERS_B",
    iers.FROM_IERS_A: "IERS_A",
    iers.FROM_IERS_A_PREDICTION: "IERS_A",
    iers.TIME_BEFORE_IERS_RANGE: "OUT_OF_RANGE",
    iers.TIME_BEYOND_IERS_RANGE: "OUT_OF_RANGE",
}


NOT_FROM_IERS_B = """\
Some pole coordinates are not from IERS Bulletin B and are not final.
They will change in the future. This may affect precision depending on the time
elapsed since the latest release of the IERS Bulletin B.

Please check your dates, update IERS tables or redo calculations
when the Bulletin B will be released on your dates.
"""


def get_polar_motion(time, return_status=False):
    """Look up pole coordinates using Astropy's automatic IERS table.

    This preserves the lookup used by existing GABL reductions. For an
    offline calculation restricted to final coordinates, use
    `gmeterpy.models.polar_motion.get_polar_motion`.

    Parameters
    ----------
    time : astropy.time.Time or array_like
        Observation epochs. Numeric inputs are Julian dates in UTC.
    return_status : bool, optional
        Include the source of each coordinate pair. Default is False.

    Returns
    -------
    xp, yp : astropy.units.Quantity
        Terrestrial pole coordinates in arcseconds, shaped like the input.
    status : list of str, optional
        Flat list in observation order when requested. The legacy labels
        are `"IERS_B"` for final values, `"IERS_A"` for rapid or predicted
        values and `"OUT_OF_RANGE"` for the nearest endpoint outside coverage.

    Warns
    -----
    UserWarning
        If any coordinate pair lacks final IERS B status. Astropy may
        download updated tables when its automatic downloads are enabled.
    """
    xp, yp, status = iers.IERS_Auto.open().pm_xy(time, return_status=True)

    if np.any(status != iers.FROM_IERS_B):
        warnings.warn(NOT_FROM_IERS_B, stacklevel=2)

    if return_status:
        return xp, yp, [STATUS.get(code, code) for code in status.ravel()]

    return xp, yp
