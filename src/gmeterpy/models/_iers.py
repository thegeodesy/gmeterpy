"""Select local Earth orientation files for gravity predictions."""

from functools import lru_cache
from hashlib import file_digest
from pathlib import Path

import astropy_iers_data as data
import numpy as np
from thegeodesy.data import read_iers_a, read_iers_b
from thegeodesy.referencing import Epoch, select_orientation


@lru_cache(maxsize=4)
def _read(reader, path, version, checksum):
    return reader(path, version=version, expected_sha256=checksum)


def _installed(reader, path):
    """Cache parsed tables by content, including in-place data updates."""
    with Path(path).open("rb") as stream:
        checksum = file_digest(stream, "sha256").hexdigest()
    return _read(reader, path, data.__version__, checksum)


def installed_orientation(epochs, policy, *, component, previous_day=False):
    """Use installed C04 and read Bulletin A only when an extension is needed."""
    if policy not in ("final", "rapid", "predicted"):
        raise ValueError(
            "Expected earth_orientation to be 'final', 'rapid' or 'predicted'"
        )
    final = _installed(read_iers_b, data.IERS_B_FILE)
    bulletin = None
    if policy in ("rapid", "predicted"):
        last = Epoch.from_mjd(final.mjd[-1], scale="utc")
        if not np.all(epochs < last):
            bulletin = _installed(read_iers_a, data.IERS_A_FILE)

    return select_orientation(
        epochs,
        final,
        bulletin=bulletin,
        component=component,
        policy=policy,
        previous_day=previous_day,
    )
