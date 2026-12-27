#!/usr/bin/env python

import configparser
import re
import struct
from collections.abc import Iterator
from datetime import datetime, timedelta
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from gmeterpy.meters.freefall import FreeFallDrop
from gmeterpy.meters.gabl.identity import _fingerprint


def read_binary_drop(fname, dist_ivals=False, full=False, timezone=0):
    """Decode the clock crossings of one complete GABL binary drop.

    Parameters
    ----------
    fname : str or path-like
        Binary SingleDrop file including the instrument header.
    dist_ivals : bool, optional
        Return distances in addition to elapsed times. Defaults to False.
    full : bool, optional
        Return a diagnostic table instead of arrays. Defaults to False.
    timezone : float, optional
        Instrument clock minus UTC in hours, zero by default.

    Returns
    -------
    tuple or pandas.DataFrame
        Elapsed seconds from the first crossing, optionally the corresponding
        distances in metres, and a metadata dictionary with the UTC epoch.
        Each array has one entry per crossing. With full enabled, the table
        contains the counters and both intervals for every crossing.

    Raises
    ------
    OSError
        If the file cannot be read.
    ValueError
        If the header is incomplete or the payload does not contain exactly
        the declared positive number of four-byte samples.
    """
    with open(fname, "rb") as f:
        f.seek(4)
        header = f.read(36)
        ff = f.read()

    if len(header) != 36:
        raise ValueError(f"{fname} has an incomplete GABL header")
    opt = struct.unpack("diidfff", header)
    if opt[1] <= 0 or len(ff) != 4 * opt[1]:
        raise ValueError(
            f"{fname} declares {opt[1]} samples but contains {len(ff)} bytes "
            "of sample data (four bytes per sample)"
        )

    data = np.frombuffer(ff, dtype=np.dtype("u1"))
    data2 = np.frombuffer(ff, dtype=np.dtype("u4"))
    xtra, high, mid, low = np.asarray(data.reshape(int(len(data) / 4), 4).T, dtype=int)

    opt = {
        "time": datetime(1899, 12, 30)
        + timedelta(days=opt[0])
        - timedelta(hours=timezone),
        "npoints": opt[1],
        "divider": opt[2],
        "wavelength": opt[3] * 10**-6,
        "vac": opt[4],
        "pres": opt[5],
        "temp": opt[6],
    }

    if not 600 < opt["pres"] < 800:
        del opt["pres"]
        del opt["temp"]

    # norming
    xtra_norm = np.asarray(
        255 / (xtra.max() - xtra.min()) * (xtra - xtra.min()), dtype=int
    )

    # take into account that counter is 24 bit size
    shift_idx = np.where(np.ediff1d(low) < 0)[0] + 1
    lenlow = len(low)
    shift_idx = np.concatenate(([0], shift_idx, [lenlow]))

    shift = np.zeros(lenlow, dtype=int)
    k = 16777216  # 2**24
    shift2 = [int(hex(x * k)[2:] + "00", 16) for x in range(len(shift_idx) - 1)]
    for i in range(len(shift_idx) - 1):
        shift[shift_idx[i] : shift_idx[i + 1]] = shift2[i]

    counter_xtra = data2 - xtra + shift - xtra_norm

    # calculate time and distance intervals in sec and meters
    intervals = counter_xtra - counter_xtra[0]
    time_intervals = intervals / (384e8)  # 150MHz*256

    if dist_ivals or full:
        index = np.arange(intervals.size)
        distance_intervals = opt["divider"] * index * opt["wavelength"] / 2

    if full:
        df = pd.DataFrame(
            {
                "low": low,
                "mid": mid,
                "high": high,
                "xtra": xtra,
                "xtra_norm": xtra_norm,
                "counter_xtra": counter_xtra,
            }
        )

        df["first_diff_counter_xtra"] = df.counter_xtra.diff()
        df["second_diff_counter_xtra"] = df.first_diff_counter_xtra.diff()
        df["time_intervals"] = time_intervals
        df["distance_intervals"] = distance_intervals
        return df
    elif dist_ivals:
        return time_intervals, distance_intervals, opt
    else:
        return time_intervals, opt


def read_seanceini(root, filename="seance.ini"):
    """Read the instrument settings and defaults for a single GABL session.

    Parameters
    ----------
    root : str or path-like
        Directory containing the session header.
    filename : str, optional
        Actual spelling of the header name, normally seance.ini.

    Returns
    -------
    dict
        Session label, station and instrument metadata. Heights are in
        metres, coordinates in degrees, pole offsets in arcseconds, pressure
        in mmHg and temperature in degrees Celsius. The initial acceptance
        flag is true for each drop.

    Raises
    ------
    OSError
        If the header cannot be read.
    ValueError
        If required session fields are missing or malformed.
    """
    config = configparser.ConfigParser()
    header = Path(root) / filename
    try:
        with header.open() as stream:
            config.read_file(stream)
        params = config["SeanceParams"]
        return _session_defaults(params)
    except (configparser.Error, KeyError, ValueError) as exc:
        raise ValueError(f"Invalid session header {header} ({exc})") from exc


def _session_defaults(params):
    return {
        "seance_name": params.get("SeanceName", ""),
        "station": params["LocateName"],
        "meter_height": float(params["GravimeterHeight"]),
        "aero_coeff": float(params["CorrectK"]),
        "xp": float(params["X_Polus"]),
        "yp": float(params["Y_Polus"]),
        "lat": float(params["Latitude"]),
        "lon": float(params["Longitude"]),
        "height": float(params["Altitude"]),
        "pres": float(params["ActualPressure"]),
        "temp": float(params.get("Temperature", np.nan)),
        "baro_factor": 0.4,
        "accepted": True,
    }


def _raise_walk_error(error):
    raise error


class _SessionHeader(NamedTuple):
    """Session label and actual header path relative to the input directory."""

    seance: str
    header: Path


class _DropSource(NamedTuple):
    """Native drop identity and relative paths, independent of the UTC epoch."""

    seance: str
    series: int
    nn: int
    binary: Path
    header: Path


def load_from_path(path, add_to_meta=None, timezone=0):
    """Load each binary drop once under its nearest session header.

    Parameters
    ----------
    path : str or path-like
        Occupation or session directory. A session starts at each seance.ini.
        Its directory name with spaces replaced by underscores identifies
        the session throughout the occupation.
    add_to_meta : mapping, optional
        Overrides for session metadata, applied before decoding the azimuth.
    timezone : float, optional
        Instrument clock minus UTC in hours, zero by default.

    Returns
    -------
    list of FreeFallDrop
        Unfitted drops in UTC order. Equal epochs are allowed. A drop is
        identified by its session, series number and drop number.

    Raises
    ------
    OSError
        If a directory or observation file cannot be read.
    ValueError
        If a drop lacks a session, an identity collides, the azimuth cannot
        be determined or a binary record is incomplete.

    Notes
    -----
    Each drop retains the actual binary and session header paths relative
    to the input directory. These are kept separate from the observation
    columns. Sorting preserves discovery order for coincident UTC epochs.
    """
    directory = Path(path).resolve()
    settings = {}
    drops = []

    for source in _discover_files(directory):
        if isinstance(source, _SessionHeader):
            header = directory / source.header
            meta = read_seanceini(header.parent, header.name)
            if add_to_meta is not None:
                meta.update(add_to_meta)
            try:
                meta["azimuth"] = seance_name_handler(meta["seance_name"])
            except ValueError as exc:
                raise ValueError(f"{header} {exc}") from exc
            meta["seance"] = source.seance
            settings[source.header] = meta
            continue

        time, distance, fields = read_binary_drop(
            directory / source.binary, dist_ivals=True, timezone=timezone
        )
        drop_meta = {
            **settings[source.header],
            **fields,
            "series": source.series,
            "nn": source.nn,
        }
        drop = FreeFallDrop(time, distance, meta=drop_meta)
        # proc_drops copies the trajectory and turns every metadata key into
        # a measurement column. Keep the file association on the drop itself.
        drop._gabl_source = source
        clock = fields["time"] + timedelta(hours=timezone)
        drop._gabl_observation_id = _fingerprint(time, distance, clock)
        drops.append(drop)

    return sorted(drops, key=lambda x: x._meta["time"])


def _discover_files(directory: Path) -> Iterator[_SessionHeader | _DropSource]:
    """Yield headers and drop sources in walk order without reading file contents.

    Yield a header on entering its directory, even for an empty session.
    The loader can then validate each file before discovery advances.
    """
    # The walk is top-down. A child inherits its parent's session until
    # another header starts a new one.
    sessions = {}
    identifiers = {}
    series_paths = {}
    seen = set()

    for root, _, files in directory.walk(on_error=_raise_walk_error):
        session = sessions.get(root.parent)
        headers = [f for f in files if f.casefold() == "seance.ini"]
        if len(headers) > 1:
            raise ValueError(f"Multiple seance.ini headers in {root}")
        if headers:
            seance = root.name.replace(" ", "_")
            if seance in identifiers:
                raise ValueError(
                    f"Duplicate session {seance!r} in {identifiers[seance]} and {root}"
                )
            identifiers[seance] = root
            session = _SessionHeader(seance, (root / headers[0]).relative_to(directory))
            yield session

        if session is not None:
            sessions[root] = session

        for name in files:
            if not name.casefold().startswith("singledrop"):
                continue

            source = root / name
            if session is None:
                raise ValueError(f"{source} has no enclosing seance.ini")
            try:
                series = int(root.name.casefold().removeprefix("series"))
                number = int(name.casefold().removeprefix("singledrop"))
            except ValueError as exc:
                raise ValueError(f"Invalid series or drop number in {source}") from exc

            group = (session.seance, series)
            original = series_paths.setdefault(group, root)
            if original != root:
                raise ValueError(f"Duplicate series {series} in {original} and {root}")

            key = (*group, number)
            if key in seen:
                raise ValueError(f"Duplicate GABL drop number in {source}")
            seen.add(key)

            yield _DropSource(*key, source.relative_to(directory), session.header)


def seance_name_handler(name):
    """Identify the cardinal azimuth of a GABL session.

    Parameters
    ----------
    name : str
        SeanceName with a cardinal letter or English or Russian direction
        word. Matching ignores case and permits numbers and separators.

    Returns
    -------
    str
        One of n, s, e or w, suitable for grouping opposite azimuths.

    Raises
    ------
    ValueError
        If the label gives no direction or more than one direction.

    Examples
    --------
    >>> seance_name_handler("South_02")
    's'
    """
    aliases = {
        "n": ("n", "north", "север"),
        "s": ("s", "south", "юг"),
        "e": ("e", "east", "восток"),
        "w": ("w", "west", "запад"),
    }
    words = (
        set(re.findall(r"[^\W\d_]+", name.casefold()))
        if isinstance(name, str)
        else set()
    )
    matches = [key for key, labels in aliases.items() if words.intersection(labels)]
    if len(matches) != 1 or words.intersection({"северо", "юго"}):
        raise ValueError(f"Expected one cardinal azimuth in SeanceName={name!r}")
    return matches[0]
