#!/usr/bin/env python

import re
from typing import ClassVar

import numpy as np
import pandas as pd

from gmeterpy.survey import RelativeReadings

from .export import ScintrexExport

_CG6_HEADER = {
    "survey": "Survey Name",
    "meter_sn": "Instrument Serial Number",
    "operator": "Operator",
    "drift": "Drift Rate.*",
    "drift_start": "Drift Zero Time",
}

_CG6_LABELS = (
    (
        "Station Date Time CorrGrav Line StdDev StdErr RawGrav X Y SensorTemp "
        "TideCorr TiltCorr TempCorr DriftCorr MeasurDur InstrHeight LatUser LonUser "
        "ElevUser LatGPS LonGPS ElevGPS Corrections[drift-temp-na-tide-tilt]"
    )
    .casefold()
    .split()
)

_CG6_COLUMNS = [
    "sid",
    "date",
    "time",
    "g_result",
    "line",
    "stdev",
    "stderr",
    "g",
    "tilt_x",
    "tilt_y",
    "in_temp",
    "c_tide",
    "c_tilt",
    "c_temp",
    "c_drift",
    "dur",
    "instr_height",
    "lat_user",
    "lon_user",
    "elev_user",
    "lat_gps",
    "lon_gps",
    "elev_gps",
    "corrections",
]

_CG6_COLUMNS_DTYPE = {
    "sid": str,
    "date": str,
    "time": str,
    "g_result": float,
    "line": str,
    "stdev": float,
    "stderr": float,
    "g": float,
    "tilt_x": float,
    "tilt_y": float,
    "in_temp": float,
    "c_tide": float,
    "c_tilt": float,
    "c_temp": float,
    "c_drift": float,
    "dur": float,
    "instr_height": float,
    "lat_user": float,
    "lon_user": float,
    "elev_user": float,
    "lat_gps": float,
    "lon_gps": float,
    "elev_gps": float,
    "corrections": str,
}

_CG6_COLUMNS_EXCLUDE = ["corrections", "g_result"]

_CG5_HEADER = {
    "survey": "Survey name",
    "meter_sn": "Instrument S/N",
    "operator": "Operator",
    "drift": "Drift",
    "drift_start_time": "DriftTime Start",
    "drift_start_date": "DriftDate Start",
    "lon": "LONG",
    "lat": "LAT",
    "gmt": "GMT DIFF.",
    "longman": "Tide Correction",
    "tiltc": "Cont. Tilt",
    "seism": "Seismic Filter",
}

_CG5_COLUMNS = [
    "line",
    "sid",
    "out_temp",
    "g",
    "stdev",
    "tilt_x",
    "tilt_y",
    "in_temp",
    "c_tide",
    "dur",
    "rej",
    "time",
    "dectime",
    "terr",
    "date",
]

_CG5_COLUMNS_DTYPE = {
    "line": str,
    "sid": str,
    "out_temp": float,
    "g": float,
    "stdev": float,
    "tilt_x": float,
    "tilt_y": float,
    "in_temp": float,
    "c_tide": float,
    "dur": int,
    "rej": int,
    "time": str,
    "dectime": float,
    "terr": float,
    "date": str,
}

_CG5_COLUMNS_EXCLUDE = ["terr", "dectime"]


def _parse_header(line, header_fields):
    for key, value in header_fields.items():
        pattern = re.compile(rf"({value}):\s+(?P<{key}>.*)", re.IGNORECASE)
        match = pattern.search(line)
        if match:
            return key, match
    return None, None


class _ScintrexCGBase(RelativeReadings):
    """Base class for Scintrex CG-5 and CG-6 data file."""

    @property
    def native(self):
        """Return the original :class:`ScintrexExport` for this import.

        Use ``native.table`` for a copy of the complete file in source
        order. Its result columns describe the initial correction choices.
        Later edits, splits and exclusions act on ``data`` alone.
        """
        return self._native

    def __init__(self, filename, use_drift=True, use_tide=True, **kwargs):

        _header = {}
        data = []
        lines = []
        source_lines = []
        with open(filename, encoding=self._encoding) as f:
            for line in f:
                lines.append(line.rstrip("\n"))
                if len(lines) == 1:
                    line = line.removeprefix("\ufeff")
                line = line.strip()
                if not line or self._skip_line(line, len(lines), _header):
                    continue
                if line.startswith("/"):
                    key, match = _parse_header(line, self._header_fields)
                    self._header_parser(_header, key, match)
                else:
                    source_lines.append(len(lines))
                    line = dict(
                        zip(
                            self._data_columns,
                            line.replace("--", "nan").split(),
                            strict=False,
                        )
                    )
                    data.append({**line, **_header})

        df = pd.DataFrame(data).astype(self._data_columns_dtype)
        native = df.rename(columns=self._native_names).copy()
        native.insert(0, "source_line", source_lines)
        df = df.drop(self._exclude_columns, axis=1)

        df["datetime"] = pd.to_datetime(df["date"] + " " + df["time"])
        df = df.set_index("datetime")

        # The flags below apply only to this file, even if the caller reuses
        # a correction dictionary for another survey.
        corrections = kwargs.get("corrections", self._default_corrections).copy()
        kwargs["corrections"] = corrections

        # drift correction
        delta_t = (df.index - df.drift_start) / pd.to_timedelta(1, unit="D")
        df["c_drift"] = np.around(-delta_t.values * df.drift.values, decimals=4)
        native["header_drift"] = df["c_drift"].to_numpy(copy=True)

        if hasattr(self, "_post_processing"):
            df = self._post_processing(df)

        if use_drift:
            corrections["c_drift"] = ("c_drift", {})
        else:
            corrections.pop("c_drift", None)
            df = df.drop(["c_drift"], axis=1)

        if use_tide:
            corrections["c_tide"] = ("c_tide", {})
        else:
            corrections.pop("c_tide", None)
            df = df.drop(["c_tide"], axis=1)

        df = df.drop(["drift", "drift_start", "time", "date"], axis=1)
        df["meter_name"] = self.instrument_name

        super().__init__(df, **kwargs)

        # A clock reading may occur more than once. Attach by input row.
        native["epoch"] = self.index
        for key in ("g", "g_result"):
            native[key] = self.data[key].to_numpy(copy=True)
        self._native = ScintrexExport(
            self.instrument_name, tuple(lines), tuple(self.corrections), native
        )

    def _header_parser(self, header, key, match):
        if key in ("survey", "operator", "meter_sn"):
            header[key] = match.group(key).lower()
        elif key in ("drift", "gmt"):
            header[key] = float(match.group(key))
        elif key in ("lat", "lon"):
            value, semisph = match.group(key).strip().split()
            header[key] = float(value)
            if semisph in ("W", "S"):
                header[key] *= -1
        elif key == "drift_start_time":
            header["drift_start"] = pd.to_timedelta(match.group(key))
        elif key == "drift_start_date":
            header["drift_start"] += pd.to_datetime(match.group(key))
        elif key == "drift_start":
            header[key] = pd.to_datetime(match.group(key))
        elif key in ("longman", "tiltc", "seism"):
            header[key] = False
            if match.group(key) == "YES":
                header[key] = True


class ScintrexCG5(_ScintrexCGBase):
    """Read Scintrex CG-5 data file."""

    instrument_name = "ScintrexCG-5"

    _default_corrections: ClassVar[dict] = {"c_tide": ("c_tide", {})}

    _encoding = None

    @staticmethod
    def _skip_line(line, number, header):
        return "Line" in line

    _header_fields = _CG5_HEADER

    _data_columns = _CG5_COLUMNS

    _data_columns_dtype = _CG5_COLUMNS_DTYPE

    _exclude_columns = _CG5_COLUMNS_EXCLUDE
    _native_names: ClassVar[dict] = {"g": "g_vendor", "longman": "tide_applied"}

    def _post_processing(self, df):
        # restore drift correction
        df["g"] = df["g"] - df["c_drift"]

        # restore tide corection
        c_tide = df.c_tide.copy()
        c_tide[~df["longman"].values] = 0.0
        df["g"] = df["g"] - c_tide
        df = df.drop(["longman"], axis=1)

        # restore utc
        if "gmt" in df.columns:
            df.index = df.index + pd.to_timedelta(df["gmt"], unit="hours")
            df = df.drop(["gmt"], axis=1)

        return df


class ScintrexCG6(_ScintrexCGBase):
    """Read a 24-field Scintrex CG-6 station export.

    The raw indication is field eight and the corrected gravity is field
    four, both in mGal. A supplied station heading must match the export
    order. Files without column labels use the same fixed order.

    Raises
    ------
    ValueError
        If the station layout or required drift header is missing or
        inconsistent. The 32-field stream is unsupported.
    """

    instrument_name = "ScintrexCG-6"

    _default_corrections: ClassVar[dict] = {
        "c_tide": ("c_tide", {}),
        "c_tilt": ("c_tilt", {}),
        "c_temp": ("c_temp", {}),
    }

    _encoding = "utf-8"

    @staticmethod
    def _skip_line(line, number, header):
        """Skip a verified heading and reject incompatible rows before conversion."""
        error = f"Unsupported CG-6 layout at line {number}"
        text = line.removeprefix("/").strip().casefold()
        labels = text.split()
        if labels == _CG6_LABELS:
            return True
        if line.startswith("/"):
            if text.startswith("column headers") or (
                ":" not in text
                and (
                    len(labels) >= len(_CG6_LABELS)
                    or len(set(labels).intersection(_CG6_LABELS)) >= 2
                )
            ):
                raise ValueError(f"{error}: expected the 24-column station export")
            return False

        if len(labels) != len(_CG6_COLUMNS):
            raise ValueError(f"{error}: expected 24 fields, got {len(labels)}")
        if not re.fullmatch(
            r"\d{4}[-/]\d{1,2}[-/]\d{1,2}", labels[1]
        ) or not re.fullmatch(r"\d{1,2}:\d{2}:\d{2}(?:\.\d+)?", labels[2]):
            raise ValueError(f"{error}: expected station, date and time first")
        if not {"drift", "drift_start"} <= header.keys():
            raise ValueError(f"{error}: missing drift rate or drift zero time")
        return False

    _header_fields = _CG6_HEADER

    _data_columns = _CG6_COLUMNS

    _data_columns_dtype = _CG6_COLUMNS_DTYPE

    _exclude_columns = _CG6_COLUMNS_EXCLUDE
    _native_names: ClassVar[dict] = {
        "g": "g_raw",
        "g_result": "g_vendor",
        "c_drift": "drift_vendor",
        "corrections": "vendor_flags",
    }
