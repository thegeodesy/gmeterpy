#!/usr/bin/env python

"""Read gravity effects tabulated by PROLET."""

from math import isfinite

import pandas as pd

_COLUMNS = {"both": (2, "body_ocean"), "solid": (3, "body"), "ocean": (4, "ocean")}


def prolet(fname, which="both"):
    """Read one PROLET effect as an additive gravity correction.

    Parameters
    ----------
    fname : str or path-like
        PROLET text file. Each sample begins with a calendar date
        (``YYYYMMDD``) and time (``HHMMSS``), followed by the combined,
        body and ocean effects in nm/s². Whitespace separates the fields.
    which : {'both', 'solid', 'ocean'}, optional
        Read the combined column by default. Select ``'solid'`` for BODY
        or ``'ocean'`` for Ocean. The column labels describe the file.
        Check which loading terms the prediction included before combining
        a component with another model.

    Returns
    -------
    pandas.Series
        One signed correction in µGal per sample, indexed by the file's
        timestamps without any clock conversion. For GABL processing the
        file must use UTC. Add these values once to observed gravity.

    Raises
    ------
    ValueError
        If the component is unknown, there are no samples, an epoch is
        invalid or repeated, or the requested values are missing or nonfinite.
    OSError
        If the file cannot be opened.

    Notes
    -----
    PROLET gives the gravity effect, positive downwards. Negating the
    selected column and dividing by ten gives the correction in µGal.

    Examples
    --------
    >>> from pathlib import Path
    >>> from tempfile import TemporaryDirectory
    >>> with TemporaryDirectory() as directory:
    ...     path = Path(directory) / "tide.dat"
    ...     _ = path.write_text("20200101 000000 120 100 20\\n")
    ...     prolet(path, which="ocean").item()
    -2.0
    """
    if which not in _COLUMNS:
        raise ValueError("Expected a PROLET component of 'both', 'solid' or 'ocean'")
    column, name = _COLUMNS[which]

    epochs = []
    corrections = []
    with open(fname) as stream:
        for number, line in enumerate(stream, start=1):
            fields = line.split()
            if len(fields) < 2 or len(fields[0]) != 8 or not fields[0].isdigit():
                continue

            date, clock = fields[:2]
            # PROLET also uses eight-digit control records around the table.
            if date in {"77777777", "88888888", "99999999"}:
                continue
            # Pandas can roll a leap second into the next minute. The
            # observation index cannot represent that instant.
            if not clock.isdigit() or len(clock) > 6 or int(clock[-2:]) > 59:
                raise ValueError(f"Invalid PROLET time on line {number}")

            try:
                effect = float(fields[column])
            except (IndexError, ValueError) as exc:
                raise ValueError(f"Missing PROLET {name} on line {number}") from exc
            if not isfinite(effect):
                raise ValueError(f"Nonfinite PROLET {name} on line {number}")

            epochs.append(date + clock.zfill(6))
            corrections.append(-effect / 10)

    if not epochs:
        raise ValueError("No PROLET samples found")
    index = pd.to_datetime(epochs, format="%Y%m%d%H%M%S")
    if not index.is_unique:
        raise ValueError("Repeated PROLET sample times")

    return pd.Series(corrections, index=index.rename("time"), name=name)
