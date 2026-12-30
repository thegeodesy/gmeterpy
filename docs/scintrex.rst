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
    >>> from thegeodesy import u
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
    >>> cg5.native.quantity("g_vendor").m_as(u.mGal).tolist()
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

Track readings across files
---------------------------

Use the full native import to start a loop. Here the two files represent
one physical meter. The second file starts with reading 3. The clock was
two hours ahead of UTC. Assign independent errors of 1 µGal for this
example. Omitting the uncertainty leaves it unknown.

.. doctest::

    >>> from gmeterpy.survey import RelativeObservations
    >>> header = ("/ Instrument S/N: 007\n/ Drift: 0\n/ DriftTime Start: 00:00:00\n"
    ...           "/ DriftDate Start: 2020-01-01\n/ Tide Correction: NO\n")
    >>> def fragment(rows, first):
    ...     text = header + "".join(
    ...         f"1 {code} 20 {g} .002 0 0 25 0 60 0 {hour:02d}:00:00 0 0 2020-01-01\n"
    ...         for code, g, hour in rows)
    ...     meter = load(ScintrexCG5, text, use_drift=False, use_tide=False)
    ...     return meter.native.observations(
    ...         loop="west", utc_offset=2*u.h, first=first, uncertainty=1*u.uGal)
    >>> early = fragment([("1", 10, 2), ("2", 10.012, 3)], 1)
    >>> late = fragment([("2", 10.013, 4), ("1", 10.003, 5)], 3)
    >>> loop = RelativeObservations.combine([late, early])
    >>> loop.table.number.tolist()
    [1, 2, 3, 4]
    >>> loop.origin.isoformat()
    '2020-01-01T00:00:00+00:00'
    >>> first = loop.ids[0]
    >>> trial = loop.reject(first, reason="Check settling")
    >>> len(trial.accepted), len(loop.accepted)
    (3, 4)
    >>> reviewed = trial.accept(first, reason="Stable on arrival")
    >>> reviewed.table.decisions.iloc[0]
    ((False, 'Check settling'), (True, 'Stable on arrival'))
    >>> bool((reviewed.gravity - loop.gravity).uncertainty.std.magnitude.any())
    False

Use ``take(ids)`` for a reordered fragment, and ``reject`` to retain an
excluded observation in its original context. Reuse the same collection
when comparing selections. Verify numbering, clocks and corrections
across files. A re-export with different tokens or numbering can hide
duplicate evidence. The CG-6 procedure is identical. When the export
lacks a serial, pass the verified ``serial`` to ``observations``.

Review station codes and installations
--------------------------------------

A station code may be left unchanged after a move. Inspect gravity
groups without relying on codes, and time gaps without relying on
gravity. A pause can leave the installation intact. A reinstallation
can happen at the same mark.

.. doctest::

    >>> groups = loop.cluster(2)
    >>> groups.group.tolist()
    [1, 2, 2, 1]
    >>> loop.sequences(90*u.min).sequence.tolist()
    [1, 1, 1, 1]
    >>> names = {"1": "A", "2": "B"}
    >>> points = {row.id: names[row.sid] for row in loop.table.itertuples()}
    >>> confirmed = loop.assign(points, reason="Checked against the station log")
    >>> confirmed.summary().point.tolist()
    ['A', 'B', 'A']
    >>> confirmed.table["sample"].tolist()
    [1, 1, 2, 1]
    >>> reset = loop.assign(points, starts=[loop.ids[2]], reason="B reinstalled")
    >>> reset.summary().point.tolist()
    ['A', 'B', 'B', 'A']

Group labels order the centres from low to high. Use the distances
in mGal to inspect ambiguous readings. Neither a single excursion nor
a cluster label identifies a physical point. Use the field record to
confirm the mapping and any additional setup boundaries. A replacement
assignment starts from the original codes and retains earlier layouts.
Assign before extracting fragments. Exclusions preserve sample numbers.

Adjust a single loop
--------------------

Fit the individual accepted readings. The model has one continuous
meter zero and a signed rate per elapsed hour. A positive rate raises
the indication. The following loop has a constant height at each point.
The assumed standard errors are independent and the supplied variance
scale is fixed.

.. doctest::

    >>> from gmeterpy.analysis import fit_relative_loop
    >>> fit = fit_relative_loop(confirmed, drift="linear", reference="A")
    >>> fit.points
    ('A', 'B')
    >>> fit.gravity.nominal.m_as(u.uGal).round(6).tolist()
    [0.0, 11.0]
    >>> round(float(fit.drift_rate.nominal.m_as(u.uGal/u.h)), 6)
    1.0
    >>> fit.rank, fit.dof, fit.covariance().shape
    (3, 1, (3, 3))
    >>> bool(fit.table.residual_ugal.abs().max() < 1e-8)
    True

Use pre-drift readings for a linear fit. With ``drift="none"`` the fit
has point intercepts only. Intercepts include the instrument zero.
Changing the reference shifts the reported gravity datum. The rate,
residuals and intercepts stay fixed. The covariance matrix follows
point order with the optional rate last, in µGal and µGal/h.

Excluding the first reading leaves the time origin fixed. A rank error
means the requested parameters cannot be estimated separately. Inspect
the visit pattern and timing before changing the model. Examine the
observed minus fitted residuals with ``fit.residuals`` and the leverage
and weights with ``fit.table``.

If reinstallation heights differ, pass ``heights`` keyed by setup,
``height_datum``, a vertical profile per point in ``profiles`` and the
desired ``height``. Both sensor and reporting levels must fall within
each profile's range. These transfers treat heights and profiles as
fixed. The uncertainty here covers the supplied reading errors alone.

Check directed ties and measured returns
----------------------------------------

Ask for ties in the reporting direction. Shared readings give both
orientations equal standard uncertainties and opposite signed effects.

.. doctest::

    >>> both = fit.ties([("A", "B"), ("B", "A")])
    >>> both.table.delta_ugal.round(6).tolist()
    [11.0, -11.0]
    >>> both.covariance().magnitude.round(6).tolist()
    [[1.0, -1.0], [-1.0, 1.0]]
    >>> fit.closures().gravity is None
    True

A circuit made from fitted point values always sums to zero. Use the
original returns to check closure. With one return and a free linear
rate, the setup means give no additional drift-free check. The reading
residuals still carry information within setups.

Now introduce two returns with unequal elapsed intervals. The first
return spans four hours and the second spans two. Subtracting half of
the first from the second removes any common linear drift.

.. doctest::

    >>> route = fragment([("A", 10., 2), ("B", 10.019, 3), ("C", 9.981, 4),
    ...                   ("B", 10.025, 5), ("A", 10.008, 6)], 1)
    >>> route = route.assign(reason="Field book checked")
    >>> adjusted = fit_relative_loop(route, drift="linear")
    >>> checks = adjusted.closures()
    >>> checks.table.raw_ugal.round(6).tolist()
    [8.0, 6.0]
    >>> checks.table.return_ugal.round(6).tolist()
    [-0.8, 1.6]
    >>> checks.contrasts.tolist()
    [[-0.5, 1.0]]
    >>> checks.gravity.nominal.magnitude.round(6).tolist()
    [2.0]
    >>> checks.covariance().magnitude.round(6).tolist()
    [[2.5]]

The closure is +2 µGal with variance 2.5 µGal². The rate and returns
share readings. The returned quantities keep this covariance when you
subtract the fitted rate or compare against a different selection.

Compare and replay reductions
-----------------------------

Start each trial from the intended parent. Here each of three setups
has three readings. Compare the first two samples to the last two.
Always use the original sample numbers, even after an exclusion.

.. doctest::

    >>> from gmeterpy.analysis import LoopRevision
    >>> samples = [(p, 100 + (p == "B") * .010 + i * .001, i)
    ...            for i, p in enumerate("AAABBBAAA")]
    >>> observations = fragment(samples, 1)
    >>> assigned = observations.assign(reason="Matched the field book")
    >>> base = LoopRevision.start(assigned, drift="linear", reason="All observations")
    >>> early = base.window(1, 2, reason="Omit last sample")
    >>> late = base.window(2, 3, reason="Allow for settling")
    >>> change = late.compare(early)
    >>> len(change.added), len(change.removed)
    (3, 3)
    >>> bool(abs(change.table.change_ugal.iloc[0]) < 1e-8)
    True
    >>> bool(change.table.std_ugal.iloc[0] > 0)
    True
    >>> equal = late.revise(weighting="equal", reason="Compare equal weights")
    >>> equal.parent is late and late.parent is base
    True

The nominal change is zero to rounding for this linear example. The
selection changed, so its uncertainty is positive. Use
``change.covariance()`` for joint changes across ties. A rate change is
available when both fits estimate drift. The reported standard errors
are conditional on selection and weighting.

Save the decisions as JSON. Keep the original files, import options,
reading uncertainties and software version alongside them. A recipe
contains point labels, geometry and field notes. Handle it with the
same care as the original data.

.. doctest::

    >>> with TemporaryDirectory() as directory:
    ...     path = Path(directory) / "late.json"
    ...     _ = path.write_text(late.recipe(), encoding="utf-8")
    ...     saved = path.read_text(encoding="utf-8")
    >>> fresh = fragment(samples, 1)
    >>> second = LoopRevision.replay(fresh, saved)
    >>> first = LoopRevision.replay(fresh, early.recipe())
    >>> second.sample_window
    (2, 3)
    >>> second.compare(first).removed == change.removed
    True
    >>> bool((second.compare(first).covariance() == change.covariance()).all())
    True

Replay checks file contents, original row numbering, UTC epochs,
correction choices, results and reading errors. It repeats the fits.
Use one fresh input collection for both recipes so the shared errors
cancel where appropriate. Independently importing the same observations
twice would create two separate error models.

Apply the procedure to a field file
-----------------------------------

For a CG-6 export with verified clock, flags, serial and compatible
sensor heights, the following example assumes independent reported
standard errors and no previous drift removal in the starting channel.
Replace the example offset, loop name, station mapping and sample
window with choices justified by the survey.

.. code-block:: python

   from thegeodesy import u
   from gmeterpy.analysis import LoopRevision
   from gmeterpy.meters.scintrex import ScintrexCG6

   raw = ScintrexCG6("survey.dat", use_drift=False).native
   rows = raw.observations(
       loop="west", utc_offset=0*u.h, uncertainty=raw.quantity("stderr")
   )
   print(rows.sequences(5*u.min))
   print(rows.cluster(3))
   names = {"1": "A", "2": "B", "3": "C"}
   points = {row.id: names[row.sid] for row in rows.table.itertuples()}
   reviewed = rows.assign(points, reason="Confirmed against field log")
   print(reviewed.summary())
   initial = LoopRevision.start(reviewed, drift="linear", reason="All readings")
   trial = initial.window(3, 10, reason="Check settling")
   print(trial.fit.ties().table)
   print(trial.fit.closures().table)
   print(trial.compare(initial).table)

For CG-5, pass the CG-5 reader's native record and a justified
independent standard uncertainty for each reading. The reported scatter
is not a standard error. Check the exported tide switch and the
reconstructed gravity. If the standard uncertainties are unknown,
fit with ``weighting="equal"`` and keep the uncertainty incomplete.

The historical command line remains available for both models. Use
``--meter-type cg5`` for a CG-5 file. For example, from the directory
containing a compatible CG-6 export, run

.. code-block:: console

   $ scx2 --meter-type cg6 --remove-drift survey.dat
   $ loop --tb 2 --ta 1 readings.txt

These commands write converted readings, a trimmed table, a robust
fit report, ties and a plot in the working directory. Use a separate
directory for each run to avoid replacing earlier outputs. The legacy
robust model and the Python adjustment above have different weighting
and parameter conventions. Check rank warnings before interpreting
individual parameters.

The table API for the same estimator uses ``RelativeReadings`` from
``gmeterpy.survey`` and ``fit_reading_table`` from ``gmeterpy.analysis``.
For an existing converted file with station names assigned, call
``fit_reading_table(readings, drift_args={"drift_order": 1})``. A table
from ``scx2`` needs a ``name`` column before fitting. The command supplies
it from the station codes unless given an external station file.

Call ``fit.plot_processing(original)`` on the result of
``fit_reading_table`` to draw the six loop panels with the original
readings and retained intervals. Save the returned figure with
``figure.savefig("loop.png")``. For vertical ties,
``fit_floating_gravity(rows).plot("Sochi")`` returns the axes of the
profile used by the historical ``vgfit -i FILE`` command. Both
methods leave the input tables unchanged.

Import ``GravityValues`` and ``Ties`` from ``gmeterpy.survey`` for station
gravity tables and reduced differences. Use ``gmeterpy.analysis.tie_closures``
for cycles of averaged ties. Keep the original observations for a
visit-by-visit return check.

For independent station values and reduced differences, use
``gmeterpy.analysis.TableNetwork``. With both tables in mGal,
``TableNetwork().add_data(values).add_data(ties).adjust()`` estimates
station gravity in mGal. The default is unit weight per observation.
Use ``w_col`` for relative inverse variances. For independent ties with
positive standard deviations, first construct the ``Ties`` object, then
set ``ties.data["precision"] = 1 / ties.data["stdev"]**2`` and pass
``w_col="precision"`` when adding it. This fit assumes independence
and does not propagate the shared errors of ties derived from the same
readings. To combine absolute occupations, a relative survey and
vertical ties with their full covariance, use ``fit_joint_gravity``
as in `Use correlated reduced ties`_.

Assemble a survey
-----------------

Confirm that point names denote the same marks. Supply a separate
continuity label after a reset or when the connection is unknown.
Sharing a label within a meter asserts a common zero at the traverse
origins. Retain the field evidence for that decision. Times are UTC.

.. doctest::

    >>> from gmeterpy.survey import RelativeTraverse, RelativeSurvey
    >>> first = RelativeTraverse(confirmed, "morning", "unreduced", "Start of day")
    >>> other = cg6.native.observations(loop="west", serial="009", utc_offset=0*u.h)
    >>> marked = other.assign({other.ids[0]: "A"}, reason="Same mark")
    >>> second = RelativeTraverse(marked, "morning", "vendor", "Start of day")
    >>> survey = RelativeSurvey([first, second], epoch="winter")
    >>> len(survey.meters), len(survey.setups), survey.points
    (2, 4, ('A', 'B'))
    >>> first.state == second.state
    False
    >>> survey[first.key].readings.ids == confirmed.ids
    True

The example groups two different tide conventions for inventory only.
Inspect ``survey.table`` for original codes, scoped installations,
corrections, clock offsets and exclusions before reconciling conventions.

Fit a profile and transfer readings
-----------------------------------

Use end-minus-start vertical differences in µGal and upward levels
in mm. A repeated level within a run shares its error. Here two
independent runs measure the same interval. The fitted slope has
standard uncertainty 1 µGal/m. Use the same fit for all installations
at a mark so the errors remain correlated.

.. doctest::

    >>> import pandas as pd
    >>> from gmeterpy.analysis import fit_vertical_survey, transfer_traverse
    >>> from thegeodesy.metrology import Quantity
    >>> ties = pd.DataFrame(dict(runn=[1, 2], level_1=[0, 0],
    ...                          level_2=[1000, 1000], delta_g=[-301., -299.]))
    >>> def profile(p):
    ...     return fit_vertical_survey(ties, station=p, height_datum="mark", degree=1)
    >>> curves = {p: profile(p) for p in ("A", "B")}
    >>> sensor = Quantity(20*u.cm, uncertainty=1*u.mm)
    >>> at_level = transfer_traverse(first, heights={1:sensor, 2:21*u.cm, 3:20*u.cm},
    ...                              profiles=curves, height=70*u.cm, height_datum="mark")
    >>> at_level.table.transfer_ugal.round(4).tolist()
    [-150.0, -147.0, -147.0, -150.0]
    >>> round(float(at_level.correction[0].uncertainty.std.magnitude), 6)
    0.583095

The two marks have independent synthetic surveys with identical values.
The fit treats vertical survey levels as fixed. Installation and reporting
heights can carry uncertainty. Standard uncertainties are conditional on
the profile model. The transfer keeps the sensor indications intact.

Run ``vgfit -i FILE -n NAME`` in a fresh directory to reproduce the
historical floating-level fit with equal weights. It overwrites the
report and plot. A positional CSV or a review option such as ``--json``
selects the directed adjustment. Each tie needs a unique, complete ID,
including ties used only to check closure. The CSV reader uses record
numbers when the file has no ``tie_id`` column.

From the repository root, check the survey before requesting a
transfer. Both commands print results without writing files.

.. code-block:: console

   $ vgfit examples/vgfit/sochi.csv --check
   $ vgfit examples/vgfit/sochi.csv --transfer 0.80 1.20 --summary-only

Add the signed change of −131.611768 µGal to downward gravity at 0.80 m
to obtain gravity at 1.20 m. The standard uncertainty of 0.831721 µGal
assumes a quadratic profile and independent level errors of equal
variance. For independently measured differences, supply a labelled
covariance matrix in µGal² with ``--tie-covariance``. The
`Sochi and Aboa examples <https://github.com/thegeodesy/gmeterpy/blob/main/examples/vgfit/README.rst>`_
show how to check closures and repeat the fit without each run in turn.

Apply a dated scale
-------------------

Select the basis specified by the calibration. With ``corrected`` a
residual scale multiplies the pre-drift import result. With ``starting``
it multiplies the reconstructed initial indication and the additive
corrections keep their original magnitude. Both choices leave the
height transfer unscaled.

.. doctest::

    >>> from gmeterpy.meters.scintrex import ScaleCalibration, calibrate_traverse
    >>> certificate = ScaleCalibration(
    ...     meter=first.meter, configuration="field", certificate_id="demo", version="1",
    ...     reference="Synthetic line", valid_from="2020-01-01", valid_until="2020-02-01",
    ...     factor=Quantity(1.001, uncertainty=0.0001), basis="corrected")
    >>> scaled = calibrate_traverse(at_level, [certificate], configuration="field")
    >>> scaled.table.scale_ugal.round(4).tolist()
    [10.0, 10.012, 10.013, 10.003]
    >>> float(scaled.values.nominal.magnitude[0].round(3))
    9860.0

Check the recorded serial and configuration. The end of validity is
exclusive. Reuse one record across all applicable traverses. Recreating
a factor from its printed uncertainty creates an independent error.
A unity factor with unknown uncertainty keeps the budget incomplete.
Reserve exact unity for a justified assumption or an explicit sensitivity
test. Never use a manufacturer's conversion constant as a residual factor.

Estimate scales on a calibration line
-------------------------------------

Here the earlier synthetic morning traverse is a line observation with
both marks occupied at the control height. Its drift-adjusted indicated
interval is 11 µGal. This short interval illustrates the calculation.
Use a well resolved, independently established span for field calibration.

.. doctest::

    >>> from gmeterpy.analysis import LineControl, fit_calibration_line
    >>> standard = LineControl(start="A", end="B",
    ...     gravity=Quantity(11.011*u.uGal, uncertainty=.01*u.uGal),
    ...     height=20*u.cm, height_datum="mark", tide_system="unreduced",
    ...     reference="Synthetic reference")
    >>> line = RelativeSurvey([first], epoch="calibration")
    >>> result = fit_calibration_line(line, standard,
    ...     configurations={first.meter:"field"}, drift="linear")
    >>> result.factors.nominal.magnitude.round(6).tolist()
    [1.001]
    >>> result.dof
    0

Use repeated traverses with independent zeros to assess scatter. A
single traverse per meter gives no between-traverse check. The reference
is common to all estimated factors. Keep ``result.covariance()`` when
comparing them. Issue records with ``result.certificate(...)`` only after
reviewing the operating configuration and validity dates. Reserve
separate traverses for validation.

Compare independent instruments
-------------------------------

These synthetic readings illustrate a single epoch and common height.
The earlier CG-5 indication increases by 1 µGal/h. A second instrument
has a different zero and no drift. Both use the same unreduced convention.
The exact unity records here are a simulation assumption.

.. doctest::

    >>> from dataclasses import replace
    >>> from gmeterpy.analysis import compare_meters
    >>> data = "/ Drift Rate: 0\n/ Drift Zero Time: 2020-01-01\n"
    >>> for i, (point, g) in enumerate([("A",90.), ("B",90.009), ("A",90.)]):
    ...     data += (f"{point} 2020-01-01 0{i}:00:00 {g} 1 .008 .001 {g} "
    ...              "1 2 25 0 0 0 0 60 1 45 12 100 -- -- -- 01011\n")
    >>> new = load(ScintrexCG6, data, use_drift=False, use_tide=False)
    >>> rows = new.native.observations(loop="west", serial="009",
    ...     utc_offset=0*u.h, uncertainty=1*u.uGal)
    >>> second = RelativeTraverse(rows.assign(reason="Field log"), "one", "unreduced", "Log")
    >>> def prepare(t):
    ...     record = replace(certificate, meter=t.meter, factor=Quantity.exact(1))
    ...     return calibrate_traverse(t, [record], configuration="field",
    ...                               height=.2*u.m, height_datum="mark")
    >>> left, right = prepare(first), prepare(second)
    >>> comparison = compare_meters(left, right, epoch="winter", drift="linear")
    >>> comparison.table.difference_ugal.round(5).tolist()
    [2.0]
    >>> comparison.consistency().dof
    1

The discrepancy is the left instrument's B minus A less the right
instrument's B minus A. Adding the reverse tie would repeat the same
test. Check the individual ties even when the total agrees. Only
interpret the nominal tail probability under a justified covariance
model and a common gravity hypothesis.

Adjust a relative network
-------------------------

Fit the two synthetic traverses at one epoch. Each instrument has
its own zero. The linear rate refers to elapsed hours from each
original traverse origin. Fixing A to zero defines a local datum.

.. doctest::

    >>> from gmeterpy.analysis import RelativeGravityModel
    >>> model = RelativeGravityModel(reference="A", drift="linear", weighting="covariance")
    >>> design = model.bind([left, right], epoch="winter")
    >>> design.rank, design.matrix.shape
    (5, (7, 5))
    >>> solution = design.adjust()
    >>> solution.problem.points, solution.dof
    (('A', 'B'), 2)
    >>> round(float(solution.parameter("gravity", "A").nominal.magnitude), 4)
    0.0
    >>> bool(9 < solution.ties().table.delta_ugal.iloc[0] < 11)
    True
    >>> round(float(solution.table.leverage.sum()), 6)
    5.0

Inspect ``solution.table`` for individual residuals, ``solution.covariance()``
for all estimated terms and ``solution.ties().covariance()`` for joint
differences. A single reference supplies no absolute information.
The default ``reading`` weights use the independent reading errors.
``covariance`` also uses shared errors in the fit and requires positive
definite covariance. ``equal`` allows unknown input uncertainties.
Every choice propagates the signed input effects separately from weights.

If a disturbance could affect a whole installation, give its readings
one Huber weight. The dimensionless cutoff below is illustrative.
Choose it for the group size and check that errors in different groups
are independent after accounting for shared sources.

.. doctest::

    >>> from gmeterpy.analysis import Huber
    >>> robust = design.adjust(huber=Huber(groups="setup", cutoff=2))
    >>> robust.table.huber_group.nunique()
    6

Inspect ``huber_weight`` alongside the residuals. A low weight reduces
the influence of the group and keeps its readings in the fit.
For independent vertical runs, use ``groups="run"`` with an explicit
cutoff and supply level or tie covariance to ``fit_vertical_survey``.

Only share a zero across traverses when the zero at each original
time origin is known to be common. For a documented shift within a
continuous state, pass ``shifts=[InstrumentShift(meter, at)]`` with an
offset-aware timestamp. Inspect ``design.labels`` and use
``design.estimable(...)`` to diagnose missing information. For example,
if a meter observes B only after a shift and no other meter visits B,
the station effect and shift can be inseparable. A failed rank check
leaves the design available on the exception.

Use correlated reduced ties
---------------------------

Keep all differences from one reduction in a single block. The two
adjacent differences below share the middle mark. Their sum has
variance 4 µGal². An independent observation of the total interval
has the same variance.

.. doctest::

    >>> from gmeterpy.analysis import RelativeTieBlock
    >>> adjacent = RelativeTieBlock(name="adjacent", epoch="winter",
    ...     reference="Synthetic report 1", state=("CG-5", "17", "day"),
    ...     pairs=[("A", "B"), ("B", "C")],
    ...     gravity=Quantity([17, -40]*u.uGal, covariance=[[4,-2],[-2,4]]),
    ...     height=.2*u.m, height_datum="mark", tide_system="unreduced",
    ...     contributors=["report-1/1", "report-1/2"])
    >>> direct = replace(adjacent, name="direct", reference="Synthetic report 2",
    ...     state=("CG-6", "18", "day"), pairs=[("A", "C")],
    ...     gravity=Quantity([-20]*u.uGal, uncertainty=2*u.uGal),
    ...     contributors=["report-2/1"])
    >>> combined = model.adjust(ties=[adjacent, direct], epoch="winter")
    >>> combined.ties([("A", "C")]).table.delta_ugal.round(6).tolist()
    [-21.5]

The covariance axes follow the exact pair order, with sign changes on
both axes when reversing a tie. Use physical meter and continuity keys
consistent with the field records. Preserve shared sources across
blocks. Two separately supplied covariance matrices alone cannot describe
a cross-covariance. Keep both the observation IDs and original source
rows when known. Verify the provenance of external reports separately.

Pass ``ties=`` alongside disjoint traverses for a mixed fit. To derive a
block in memory, call ``RelativeTieBlock.from_loop(comparison.left,
name="west", epoch="winter")``. Do not add the source readings to the
same adjustment. A reduced block cannot restore a zero shared with
another traverse. Return to the readings to fit that connection.

To estimate absolute gravity, combine the two blocks with an absolute
occupation and a vertical tie at A. Use ``weighting="covariance"`` and
one epoch, height datum and tide convention. In this synthetic example
the occupation refers to a fixed height of 1.20 m and the relative
survey reports at 0.20 m. The upper endpoint of the vertical tie was
measured separately at 1.20 m with a standard uncertainty of 1 mm.

.. doctest::

    >>> from gmeterpy.analysis import AbsoluteOccupation, VerticalTie, fit_joint_gravity
    >>> network = model.bind(ties=[adjacent, direct], epoch="winter")
    >>> visit = AbsoluteOccupation(station="A", point="bolt", instrument="AG",
    ...     start="2020-01-01", end="2020-01-01", height=1.2*u.m,
    ...     height_datum="mark", tide_system="unreduced", correction_basis="survey",
    ...     acquisition_id="abs-1", reference="Synthetic occupation",
    ...     gravity=Quantity(979999700*u.uGal, uncertainty=2*u.uGal))
    >>> tie = VerticalTie(id="up", station="A", start="low", end="high",
    ...     epoch="winter", height_datum="mark", tide_system="unreduced",
    ...     gravity=Quantity(-300*u.uGal, uncertainty=1*u.uGal))
    >>> heights = {"low": 0.2*u.m, "high": Quantity(1.2*u.m, uncertainty=1*u.mm)}
    >>> joint = fit_joint_gravity(network, [visit], [tie], heights=heights)
    >>> round(float(joint.parameter("gravity", "C").nominal.m_as(u.uGal)), 1)
    979999978.5

Check the sign using the nominal heights in metres. The upward tie
measures :math:`g(1.20)-g(0.20)=-300` µGal. Subtract this difference
from the occupation to obtain 980000000 µGal at A. Adding the adjusted
difference :math:`g_C-g_A=-21.5` µGal gives the result above. Keep the
occupation at its original height so the fit uses the tie only once.

Revise and replay a network
---------------------------

Use the prepared traverses and the full covariance model from the
two-meter example. Compare a changed decision with the baseline and
inspect the signed effect of using reduced ties instead of readings.

.. doctest::

    >>> from gmeterpy.analysis import NetworkRevision
    >>> baseline = NetworkRevision.start([left, right], model=model, epoch="winter",
    ...                                  reason="Field selections")
    >>> trial = baseline.revise(reject=left.traverse.readings.ids[1],
    ...                         reason="Test a shorter occupation")
    >>> bool(trial.compare(baseline).table.std_ugal.iloc[0] > 0)
    True
    >>> via_ties = baseline.revise(reduced=[right.traverse.key],
    ...                            reason="Check the supplied reduction")
    >>> bool(abs(via_ties.compare(baseline).table.change_ugal.iloc[0]) < 1e-8)
    True
    >>> saved = trial.recipe()
    >>> restored = NetworkRevision.replay([right, left], saved)
    >>> restored.parent.reason, restored.reason
    ('Field selections', 'Test a shorter occupation')
    >>> bool((restored.compare(trial).covariance().magnitude == 0).all())
    True

The JSON recipe needs the original prepared inputs, including selection
history, source rows, calibration, installation geometry and signed
uncertainty sources. Keep these and the software version with the recipe.
Network recipe version 2 uses stable physical unit tokens in its input
fingerprint. Replaying a version 1 recipe checks the original unit text.
Saving that revision again writes version 2.
Replay refits each step. Supply the same freshly prepared objects when
replaying multiple recipes for comparison. Their order may differ.

Agreement between raw and reduced fits is conditional. Separate zeros,
compatible weights, fixed sensor levels per point and independent
observation blocks can make the reduced ties sufficient for the requested
gravity differences. Varying transfer errors, correlations with other
evidence or different reduction weights can change the result. Compare
both estimates and their joint covariance before adopting a reduction.

Review readings and installations
----------------------------------

Inspect the two-meter fit above. Residuals are observed minus fitted
in µGal. Use the original reading IDs to investigate unusual setups.

.. doctest::

    >>> review = solution.diagnostics()
    >>> review.meters.accepted.tolist()
    [4, 3]
    >>> review.setups.accepted.tolist()
    [1, 2, 1, 1, 1, 1]
    >>> review.repeatability.installations.tolist()
    [2, 1, 2, 1]
    >>> means = review.setup_residuals
    >>> means.covariance(means).shape
    (6, 6)

The gap columns distinguish interruptions in recording from gaps after
selection. A long pause alone cannot identify a reinstallation. Review
the log. The scatter across installations includes errors in the fitted drift
and other shared terms. It is descriptive and never updates the weights.

Compare weights per setup and per reading
-----------------------------------------

When the installations are comparable but precision is uncertain,
try an equal total per installation. This choice assumes comparable
precision across the two meters. Each accepted reading receives the
total divided by the retained count. The second setup below spans
two files. Its two readings share one total and retain both UTC epochs.

.. doctest::

    >>> by_setup = replace(model, weighting="setup")
    >>> design = by_setup.bind([left, right], epoch="winter")
    >>> design.weighting().weight.tolist()
    [1.0, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0]
    >>> key = (*left.traverse.key, 2)
    >>> custom = replace(by_setup, setup_weights=[(key, .5)])
    >>> custom.bind([left, right], epoch="winter").weighting().total.tolist()
    [1.0, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0]
    >>> trial = baseline.revise(model=by_setup, reason="Comparable installations")
    >>> trial.fit.chi_square is None
    True

Use ``weighting="equal"`` for a comparison with equal weights per reading.
A confirmed reinstallation receives its own total. Rejection redistributes
the total over the remaining readings. The working covariance in setup
mode is dimensionless. Physical uncertainty still comes from the original
sources. A provisional total supplies no missing variance or significance
test. Use full covariance for correlated ties.

Study within-run reading precision
----------------------------------

Use the bound design before adjustment. The first instrument has
one pair of consecutive readings at B. The second has only singletons.

.. doctest::

    >>> from gmeterpy.analysis import estimate_reading_noise
    >>> noise = estimate_reading_noise(design, max_gap=60*u.min)
    >>> noise.runs.dof.tolist()
    [0, 1, 0, 0, 0, 0]
    >>> noise.pairs.delta_ugal.round(5).tolist()
    [1.0]
    >>> noise.lags.two_sample_ugal.round(4).tolist()
    [0.7071]

Inspect ``noise.groups`` for pooled within-run scatter and separate
RMS values of the native indicators. CG-5 scatter and CG-6 standard
error have different meanings. Review the actual time gaps and
``noise.dates.omit_ugal`` before pooling days. Consecutive differences
share readings. The reported scatter assumes a stable level within
each run. Even a quiet run gives no information on reinstalling the meter.

Check repeat installations
--------------------------

Form differences between installations at the same point, then remove
the effects allowed by the model. Each meter in the earlier example
has one return to A. A free slope consumes that check.

.. doctest::

    >>> from gmeterpy.analysis import installation_repeatability
    >>> repeats = installation_repeatability(design)
    >>> check = repeats[first.meter, "field"]
    >>> check.returns.delta_ugal.round(5).tolist()
    [3.0]
    >>> check.closures is None
    True
    >>> constant = replace(by_setup, drift="none").bind([left, right], epoch="winter")
    >>> check = installation_repeatability(constant)[first.meter, "field"]
    >>> check.closures.nominal.magnitude.round(5).tolist()
    [3.0]
    >>> round(check.variance_ugal2, 5)
    3.5

The last result assumes a constant meter zero. The 3 µGal discrepancy
contributes 9 µGal², of which the assumed reading errors predict 2 µGal².
Two independent installation offsets would share the remaining 7 µGal².
Here the simulated drift already explains the discrepancy. Use the signed
estimate to investigate a model before attributing extra variance to
installations. Keep the full covariance of overlapping closures.

Use a dated noise record
-------------------------

In this synthetic trial retain the existing independent reading error.
Assign an additional 2 µGal setup standard deviation and a 1 µGal
serial component with one-hour decay. The two B readings share a
setup and are one hour apart.

.. doctest::

    >>> from gmeterpy.meters.scintrex import NoiseRecord, apply_noise
    >>> record = NoiseRecord(meter=left.traverse.meter, configuration="field",
    ...     reference="Synthetic trial 1", valid_from="2020-01-01",
    ...     valid_until="2020-01-02", duration=60*u.s,
    ...     installation_std=2*u.uGal, serial_std=1*u.uGal, decay=1*u.h)
    >>> prepared_left = apply_noise(left, [record])
    >>> full = model.bind([prepared_left, right], epoch="winter")
    >>> round(float(full.working_covariance()[1, 2]), 5)
    4.36788
    >>> full.weighting().noise_reference.iloc[0]
    'Synthetic trial 1'

The off-diagonal term in µGal² is 4 plus exp(−1). Correlation follows
actual UTC gaps even across exclusions. Check that the field procedure
supports the selected duration, configuration and independence between
installations. Supply ``reading_std`` to fill an entirely unknown native
reading precision. The supplied value applies after scale calibration.
Reuse the same prepared objects across revisions and retain the original
inputs and dated records for replay. No vendor indicator is adopted
automatically.

Check which variances can be separated
--------------------------------------

A fit can estimate every gravity and drift parameter yet fail to
separate reading and installation errors. Project each candidate
covariance into the space of contrasts that remove the fitted terms.

.. doctest::

    >>> from gmeterpy.analysis import scintrex_variances
    >>> study = scintrex_variances(design)
    >>> study.functional_rank, study.contrasts.shape, len(study.labels)
    (5, (2, 7), 4)
    >>> study.rank < len(study.labels)
    True
    >>> bool(study.unresolved)
    True

For the second meter each installation supplies only one observation.
An independent reading variance and an independent setup variance
therefore have exactly the same effect.

.. doctest::

    >>> reading, setup = study.labels[-2:]
    >>> study.estimable({reading: 1})
    False
    >>> study.estimable({reading: 1, setup: -1})
    False

Use ``terms=("reading_multiplier", "installation")`` to keep relative
precisions within a meter's reading covariance. A multiplier of four
doubles its standard deviations. Use ``variance_design`` for explicit
linear calibration equations or reduced means. Transform the design,
observations and both covariance axes together. Structural separation
does not guarantee a precise estimate.

Estimate variance components
----------------------------

Use a synthetic series with three independent installations at one
mark. Each installation contains two readings. Assume constant gravity
and independent Gaussian reading and installation errors.

.. doctest::

    >>> import numpy as np
    >>> from gmeterpy.analysis import variance_design, fit_reml
    >>> readings = [-1, 1, 3, 5, 7, 9]*u.uGal
    >>> components = {"reading": np.eye(6),
    ...               "installation": np.kron(np.eye(3), np.ones((2, 2)))}
    >>> study = variance_design(readings, np.ones((6, 1)), components)
    >>> result = fit_reml(study)
    >>> result.converged, result.estimates.round(5).tolist()
    (True, [2.0, 15.0])
    >>> profile = result.profile("installation", [0, 15])
    >>> bool(profile.deviance.iloc[0] > 0 and abs(profile.deviance.iloc[1]) < 1e-10)
    True

The within-installation mean square is 2 µGal². The sample variance of
the three means is 16 µGal². Independent reading noise contributes
1 µGal² to each mean, leaving 15 µGal² between installations. With only
three setups this estimate has considerable uncertainty.

Apply the same estimator to an identifiable ``scintrex_variances``
study. Inspect ``result.message``, ``result.table`` and the likelihood
profile. A point on the boundary suppresses local standard errors.
The candidate ``result.covariance()`` conditions on the fitted values.
Keep the physical fit for comparison and test the model on independent
visits before adopting a noise record.

Review influence and detectable errors
--------------------------------------

Use the original two-meter fit and inspect the B minus A difference.
Inject a common +9 µGal error in every indication at B. A fitted
station level can absorb the entire shift.

.. doctest::

    >>> from gmeterpy.analysis import network_reliability
    >>> review = network_reliability(baseline.fit, ("A", "B"), alpha=.05, power=.8)
    >>> checks = review.table
    >>> affected = checks.loc[checks.point == "B", "id"]
    >>> common = review.bias(affected, 9*u.uGal)
    >>> common.observable, round(float(common.tie_change.magnitude), 5)
    (False, 9.0)
    >>> bool(np.max(np.abs(common.residual_change.magnitude)) < 1e-10)
    True
    >>> one = review.bias(affected.iloc[0], 9*u.uGal)
    >>> one.observable, bool(np.isfinite(one.detectable.magnitude))
    (True, True)

Inspect ``influence`` for signed sensitivity, ``redundancy`` for the
fraction of squared input error visible in the working metric, and
``detectable_ugal`` for the size detectable at the requested power.
The row tests assume a known full Gaussian covariance and control the
family error across all active readings and reduced ties by Bonferroni.
A group passed to ``bias`` is a separate prespecified test. Searching
many groups needs its own multiplicity treatment. A residual test
cannot establish that gravity at the point changed.

Compare a trial with fitted weights
-----------------------------------

Estimate additional installation variances with the independent
reading errors retained. Refit after each new selection. The parent
keeps its original model, measurements and uncertainty sources.

.. doctest::

    >>> empirical = replace(model, weighting="reml", reml_terms=("installation",))
    >>> trial = baseline.revise(model=empirical, reason="Study installation effects")
    >>> trial.fit.problem.variance_fit.converged
    True
    >>> trial.fit.conditional_covariance().shape
    (5, 5)
    >>> restored = NetworkRevision.replay([right, left], trial.recipe())
    >>> bool(np.allclose(restored.compare(baseline).table.change_ugal,
    ...                  trial.compare(baseline).table.change_ugal, atol=1e-9, rtol=0))
    True

The working covariance conditions on the fitted components.
``trial.fit.covariance()`` propagates the original sources through
the new fixed weights. Paired changes use those same shared sources.
Neither calculation includes uncertainty from estimating the weights.
Inspect the profile and the effect of selection before interpreting
such a trial. The global probability and calibrated detection limits
remain unavailable for empirical weights. If a selection leaves components
confounded, convergence fails or the candidate covariance is singular,
the trial stops and the previous revision remains available.
