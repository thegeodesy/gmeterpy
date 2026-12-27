Scintrex relative gravity
==========================

Inspect the original export
---------------------------

An instrument result and a recalculated sum can disagree. Keep both
alongside the starting indication. Here a synthetic CG-6 export includes
temperature, tilt and tide in its total. The drift column differs from
the correction calculated from the header. Values are in mGal.

.. doctest::

    >>> from pathlib import Path
    >>> from tempfile import TemporaryDirectory
    >>> from astropy import units as u
    >>> from gmeterpy.meters.scintrex import ScintrexCG5, ScintrexCG6
    >>> def load(meter, text, **options):
    ...     with TemporaryDirectory() as directory:
    ...         path = Path(directory) / "survey.txt"
    ...         _ = path.write_text(text, encoding="ascii")
    ...         return meter(path, **options)
    >>> cg6 = load(ScintrexCG6,
    ...     "/ Drift Rate: 0.5\n/ Drift Zero Time: 2020-01-01\n"
    ...     "01 2020-01-02 00:00:00 99 1 .008 .001 90 0 0 25 "
    ...     "2 3 4 -8 60 1 45 12 100 -- -- -- 01011\n")
    >>> row = cg6.native.table.iloc[0]
    >>> row.vendor_flags
    '01011'
    >>> (float(row.g_raw), float(row.g_vendor), float(row.g_result))
    (90.0, 99.0, 98.5)
    >>> float(row.drift_vendor), float(row.header_drift)
    (-8.0, -0.5)
    >>> cg6.native.lines[row.source_line - 1].split()[0]
    '01'

The CG-5 reader reconstructs a starting gravity from the reported
value, the header drift and the tide switch. Here disabling the two
terms exposes that reconstruction. The original value remains available.

.. doctest::

    >>> cg5 = load(ScintrexCG5,
    ...     "/ Drift: 0.5\n/ DriftTime Start: 00:00:00\n"
    ...     "/ DriftDate Start: 2020-01-01\n/ Tide Correction: YES\n"
    ...     "1 01 20 100 .001 0 0 25 2 60 0 00:00:00 0 0 2020-01-02\n",
    ...     use_drift=False, use_tide=False)
    >>> cg5.native.quantity("g_vendor").to_value(u.mGal).tolist()
    [100.0]
    >>> cg5.native.table.g_result.tolist()
    [98.5]

The native record always covers the full import. It retains the original
clock labels and initial result even after working-table edits. Check
the instrument clock, calibration and enabled channels against the field
log. Exported drift, the correction calculated from a header rate and
drift fitted from repeated visits have distinct meanings. Applying
drift twice biases a loop. Neither reported scatter nor standard error
alone establishes the total measurement uncertainty.
