"""Original indications and the numerical choices made at import."""

from dataclasses import dataclass, field
from hashlib import sha256
from numbers import Integral

import numpy as np
import pandas as pd
from astropy import units as u

from gmeterpy.survey.relative import RelativeObservations, _label
from gmeterpy.uncertainty import Quantity

_UNITS = {
    **dict.fromkeys(
        (
            "g_vendor",
            "g_raw",
            "drift_vendor",
            "header_drift",
            "g",
            "g_result",
            "c_tide",
            "c_tilt",
            "c_temp",
            "stdev",
            "stderr",
        ),
        u.mGal,
    ),
    "dur": u.s,
    "tilt_x": u.arcsec,
    "tilt_y": u.arcsec,
    "in_temp": u.mK,
}


@dataclass(frozen=True, slots=True, eq=False)
class ScintrexExport:
    """Read-only evidence from one CG-5 or CG-6 file, in acquisition order.

    Obtain this record through the reader's ``native`` property. It covers
    the entire import even after filtering or editing the working table.
    The original text retains header changes and the printed precision.
    Line numbers start at one and count blank lines and headers.

    Attributes
    ----------
    instrument : str
        Instrument model identified by the selected reader.
    lines : tuple of str
        Original decoded lines without their line endings.
    active_corrections : tuple of str
        Names of the additive terms used for the import result, in order.
        A term printed in the file need not have been applied on import.
    """

    instrument: str
    lines: tuple[str, ...] = field(repr=False)
    active_corrections: tuple[str, ...]
    _table: pd.DataFrame = field(repr=False)

    @property
    def table(self):
        """Return a detached table of native values and the initial reduction.

        Returns
        -------
        pandas.DataFrame
            One row per observation with the original station code
            (``sid``), ``source_line``, instrument ``date`` and ``time``,
            parsed header values and reported gravity (``g_vendor``).
            CG-5 records the tide switch (``tide_applied``). CG-6 records
            ``g_raw``, ``drift_vendor`` and ``vendor_flags``. Header
            drift rate is interpreted in mGal/day by the legacy reader.

            ``epoch``, ``header_drift``, ``g`` and ``g_result`` are
            the processed timestamp, calculated drift, starting gravity
            and final gravity at import. Positive gravity is down, in mGal.
            Only CG-5 applies a supplied GMT offset. Verify clock settings
            before interpreting an epoch as UTC. The stored flags describe
            the export and do not select a processing policy.
        """
        return self._table.copy()

    def quantity(self, column):
        """Read one numerical channel in its native unit.

        Parameters
        ----------
        column : str
            Gravity, scatter or correction in mGal, duration in seconds,
            tilt in arcseconds or internal temperature deviation in mK.

        Returns
        -------
        astropy.units.Quantity
            Independent vector in file order, shape ``(n,)``. Reported
            scatter and standard error are distinct instrument statistics.

        Raises
        ------
        KeyError
            If the channel is missing or its unit is unspecified.
        """
        return u.Quantity(self._table[column].to_numpy(copy=True), _UNITS[column])

    def observations(self, *, loop, utc_offset, first=1, serial=None, uncertainty=None):
        """Start a relative survey from the full import and its initial result.

        Parameters
        ----------
        loop : str
            Physical loop label shared by all fragments of this traverse.
        utc_offset : astropy.units.Quantity
            Instrument clock minus UTC, a constant time interval. Supply
            zero explicitly for a UTC clock. Conversion starts from the
            original clock, before any legacy GMT adjustment.
        first : int, optional
            Positive acquisition number of the first row, default 1.
            For a file split after row 20, pass 21 for the second file.
        serial : str, optional
            Meter serial if missing. Must agree with any recorded serial.
        uncertainty : astropy.units.Quantity, optional
            Independent standard uncertainty of each result, scalar or
            shape (n,) in acceleration units. Defaults to unknown. Supply
            the CG-6 standard error only under an explicit noise model.

        Returns
        -------
        gmeterpy.survey.RelativeObservations
            All rows with stable IDs, signed gravity in mGal, UTC epochs
            and the original selection (all accepted).

        Raises
        ------
        ValueError
            For invalid numbering, missing or conflicting identities,
            invalid times, incompatible units or invalid uncertainties.

        Notes
        -----
        IDs use model, serial, acquisition number and the original row
        tokens. The file path, headers and subsequent edits are excluded.
        Preserve row numbers across splits. Check for duplicate evidence
        separately when exports are edited or renumbered. Independently
        imported uncertainties represent independent sources. Split a
        single collection with ``take`` to retain shared errors.
        """
        loop = _label(loop, "loop")
        if isinstance(first, bool) or not isinstance(first, Integral) or first < 1:
            raise ValueError("Expected a positive first acquisition number")
        table = self.table
        if "meter_sn" in table:
            recorded = table.meter_sn.dropna().unique()
            if len(recorded) != 1 or (table.meter_sn.isna().any() and serial is None):
                raise ValueError("Expected a single meter serial")
            if serial is not None and _label(serial, "serial").lower() != recorded[0]:
                raise ValueError("Conflicting meter serial")
            serial = recorded[0]
        serial = _label(serial, "serial").lower()

        if not isinstance(utc_offset, u.Quantity) or not utc_offset.isscalar:
            raise ValueError("Supply a scalar instrument clock offset with time units")
        seconds = utc_offset.to_value(u.s)
        if not np.isfinite(seconds):
            raise ValueError("Expected a finite clock offset")
        clock = pd.to_datetime(table.date + " " + table.time)
        if clock.isna().any() or clock.dt.tz is not None:
            raise ValueError("Expected local clock readings without time zones")
        table["utc"] = clock.dt.tz_localize("UTC") - pd.to_timedelta(seconds, unit="s")
        table["utc_offset_s"] = seconds
        table["source_first"] = int(first)

        table["number"] = range(int(first), int(first) + len(table))
        source = sha256("\n".join(self.lines).encode()).hexdigest()
        table["source"] = source
        table["id"] = [
            sha256(
                "\0".join(
                    (self.instrument, serial, str(i), *self.lines[line - 1].split())
                ).encode()
            ).hexdigest()
            for i, line in zip(table.number, table.source_line, strict=True)
        ]
        table["accepted"] = True
        table["decisions"] = [()] * len(table)

        if uncertainty is not None and not isinstance(uncertainty, u.Quantity):
            raise ValueError("Supply standard uncertainties with acceleration units")
        gravity = Quantity(
            self.quantity("g_result"), uncertainty=uncertainty, name="reading"
        )
        return RelativeObservations(
            loop,
            self.instrument,
            serial,
            self.active_corrections,
            gravity,
            table,
            {source: self},
            (int(first), table.utc.iloc[0]),
            int(first) + len(table) - 1,
        )
