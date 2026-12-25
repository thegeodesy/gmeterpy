#!/usr/bin/env python

"""Read gravity effects tabulated by PROLET."""

from hashlib import sha256
from io import BytesIO, TextIOWrapper
from math import isfinite
from pathlib import Path

import pandas as pd

_COLUMNS = {"both": (2, "body_ocean"), "solid": (3, "body"), "ocean": (4, "ocean")}
PROLET_OCEAN_MODES = ("embedded", "separate", "replay")


def _sample_digest(samples):
    """Detect edits to epochs or values that pandas preserves attrs across."""
    rows = pd.util.hash_pandas_object(samples, index=True)
    return sha256(rows.to_numpy().tobytes()).hexdigest()


def _prolet_source(samples):
    """Return file provenance only while the original samples are intact."""
    record = samples.attrs.get("prolet")
    if not isinstance(record, dict) or not {"component", "sha256"} <= record.keys():
        return None
    if record.get("samples_sha256") != _sample_digest(samples):
        return None
    return record


def read_prolet(fname, which="both", *, ocean_loading=None):
    """Read one PROLET effect as an additive gravity correction.

    Parameters
    ----------
    fname : str or path-like
        PROLET text file. Each sample begins with a calendar date
        (``YYYYMMDD``) and time (``HHMMSS``), followed by the combined,
        body and ocean effects in nm/s². Whitespace separates the fields.
    which : {'both', 'solid', 'ocean'}, optional
        Read the combined column by default. Select ``'solid'`` for BODY
        or ``'ocean'`` for Ocean. BODY may already include ocean loading
        through the constituent group factors.
    ocean_loading : {'embedded', 'separate', 'replay'} or None, optional
        Declare how GABL should use the BODY column. Only valid for
        ``which='solid'``. Use ``'embedded'`` if BODY includes loading or
        ``'separate'`` if it excludes loading and a separate correction can
        be applied. Use ``'replay'`` only to reproduce a historical reduction
        with the Ocean column of the same file, even if the terms overlap.
        The default leaves the loading content unknown. GABL refuses to
        combine an undeclared BODY with a separate ocean correction.

    Returns
    -------
    pandas.Series
        One signed correction in µGal per sample, indexed by the file's
        timestamps without any clock conversion. For GABL processing the
        file must use UTC and span every drop, including rejected drops.
        Both endpoints are valid. Add these values once to observed gravity.
        The ``prolet`` entry in ``Series.attrs`` identifies the selected
        component, any BODY declaration and the SHA-256 digest of the
        original file bytes.
        GABL checks the sample times and values before attributing the
        correction to this file. Edited series are reported as supplied.

    Raises
    ------
    ValueError
        If the component or loading declaration is invalid, there are no
        samples, an epoch is invalid or repeated, or the requested values
        are missing or nonfinite.
    OSError
        If the file cannot be opened.

    Notes
    -----
    PROLET gives the gravity effect, positive downwards. Negating the
    selected column and dividing by ten gives the correction in µGal.
    The declaration never changes the samples. Confirm the prediction
    settings with the producer. Subtracting Ocean from BODY cannot in
    general undo loading included through group factors.

    Register the series directly with `GABLProject.set_correction` as
    ``c_tide`` for BODY or the combined column and ``c_ocean`` for Ocean.
    After ``del_correction(..., drop=False)``, reactivate the unchanged
    column by name to reuse the samples and their original declaration.

    Examples
    --------
    >>> from pathlib import Path
    >>> from tempfile import TemporaryDirectory
    >>> with TemporaryDirectory() as directory:
    ...     path = Path(directory) / "tide.dat"
    ...     _ = path.write_text("20200101 000000 120 100 20\\n")
    ...     body = read_prolet(path, "solid", ocean_loading="embedded")
    ...     body.item()
    ...     read_prolet(path, which="ocean").item()
    -10.0
    -2.0
    """
    if which not in _COLUMNS:
        raise ValueError("Expected a PROLET component of 'both', 'solid' or 'ocean'")
    column, name = _COLUMNS[which]
    if ocean_loading is not None:
        if which != "solid":
            raise ValueError(
                "ocean_loading applies only to PROLET BODY (which='solid')"
            )
        if ocean_loading not in PROLET_OCEAN_MODES:
            raise ValueError(
                f"Expected ocean_loading to be one of {PROLET_OCEAN_MODES}"
            )

    epochs = []
    corrections = []
    # Decode and identify the same snapshot, including the original line endings.
    raw = Path(fname).read_bytes()
    with TextIOWrapper(BytesIO(raw)) as stream:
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

    samples = pd.Series(corrections, index=index.rename("time"), name=name)
    samples.attrs["prolet"] = {
        "component": name,
        "sha256": sha256(raw).hexdigest(),
        "samples_sha256": _sample_digest(samples),
    }
    if which == "solid":
        samples.attrs["prolet"]["ocean_loading"] = ocean_loading or "unknown"
    return samples
