"""Original indications and the numerical choices made at import."""

from dataclasses import dataclass, field

import pandas as pd
from astropy import units as u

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
