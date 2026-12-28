Comparing GABL reductions
=========================

How much does a revised calibration change the gravity reported for one
occupation? Use the same trajectory fits for both solutions. Reuse each
shared uncertainty source as well. The difference can be much better
determined than either gravity value alone.

A small synthetic occupation
----------------------------

This example uses four simulated drops. The elapsed times are in seconds
and distances are in metres, positive downwards. Each metadata record
supplies an observation time in UTC. For field data, start with a completed
``process_project`` reduction using the appropriate tide and loading models.

.. doctest::

    >>> from datetime import datetime
    >>> import numpy as np
    >>> from thegeodesy import u
    >>> from thegeodesy.metrology import Quantity
    >>> from gmeterpy.meters.freefall import FreeFallDrop
    >>> from gmeterpy.meters.gabl import GABLProject, UncertaintyInputs
    >>> from gmeterpy.models import VerticalGravityProfile
    >>> t = np.linspace(0, 0.2, 81)
    >>> rng = np.random.default_rng(17)
    >>> drops = []
    >>> for i in range(4):
    ...     g = 9.81 + i * 1e-7
    ...     z = 0.4*t + 0.5*g*t**2 + rng.normal(0, 1e-9, len(t))
    ...     meta = dict(
    ...         station="A", seance="morning", azimuth="n", series=1, nn=i+1,
    ...         time=datetime(2025, 1, 1, 8, i), accepted=True, meter_height=1.0,
    ...         lat=48, lon=15, height=250, xp=0., yp=0., pres=740.+i,
    ...         baro_factor=0.3, temp=20., vac=0.001, aero_coeff=5.,
    ...     )
    ...     drops.append(FreeFallDrop(t, z, meta=meta))
    >>> project = GABLProject(drops)
    >>> project.proc_drops(progress=False, light_sampling="est")
    >>> project = project.reprocess()
    >>> len(project.estimate().drop_ids)
    4

The synthetic observations are equally spaced in time (EST). Choose the
light model for the actual sampling of the instrument. Gravity is positive
downwards. The setup height and reporting height increase upwards from
the same local zero. Station elevation for normal atmospheric pressure
is a separate quantity.

Inspect a correction and its source
-----------------------------------

A predictor that records provenance returns a ``gmeterpy.models.Measurement``.
Use its ``quantity`` for calculations and ``metadata`` for the model
settings, source identifiers and input checksums. This applies to light
time, solid Earth tide, ocean loading and each modelled pole coordinate.

.. doctest::

    >>> light = project.measurement("c_dop")
    >>> light.metadata["schema"]
    'est'
    >>> bool(np.array_equal(light.quantity.m_as(u.uGal), project.data.c_dop))
    True
    >>> project.metadata("c_dop")["effect"]
    'finite_speed_of_light'

Use ``project.quantity(name)`` for the physical values alone.
When supplying a measured correction or copying one between projects,
pass the complete measurement to ``set_correction`` so the receiving
table can check its provenance. A copied measurement carries no time
grid. Check row order and drop epochs separately. For PROLET, register
the original series directly. It supplies the sample grid and identifies
any ocean loading included in the body tide. To update predictions after
a change in epochs, bind a provider to the time column.

Transfer to a local height
--------------------------

Assume an independent survey at station A gave a linear gradient of
−300 µGal/m. The coefficients are in ascending powers of metres above
the mark. For every accepted drop the transfer adds the predicted gravity
at the target minus the prediction at the effective height.

.. doctest::

    >>> profile = VerticalGravityProfile(
    ...     [0., -300.], station="A", height_datum="mark", height_range=(0., 1.4))
    >>> target = project.transfer(height=1.2*u.m, profile=profile, height_datum="mark")
    >>> bool(target.gravity < project.gravity)
    True
    >>> before = target.estimate()
    >>> "vertical profile" in before.uncertainty_budget.missing
    True

Check the station, datum and survey coverage before using a real profile.
A transfer outside the surveyed interval requires explicit permission to
extrapolate. Reprocessing screens the original corrected gravity before
applying the transfer and recomputing the weights.

Revise the barometer calibration
--------------------------------

Assume an additional common barometer offset with zero nominal value and
a standard uncertainty of 0.2 mmHg. Using ``before.pressure`` retains the
original calibration and reading errors. Match all inputs by ID, including
excluded drops. An observation time alone may correspond to several drops.

.. doctest::

    >>> offset = Quantity(0*u.mmHg, uncertainty=0.2, name="barometer offset")
    >>> revised = target.revise_pressure(
    ...     before.pressure + offset, drop_ids=before.input_ids)
    >>> after = revised.estimate()
    >>> change = after.compare(before)
    >>> float(change.gravity.nominal.m_as(u.uGal))
    0.0
    >>> round(float(change.uncertainty_budget.std.m_as(u.uGal)), 3)
    0.06

Here the selection and weights are unchanged. The shared errors cancel
and the extra source contributes 0.30 µGal/mmHg × 0.2 mmHg = 0.06 µGal.
Averaging four drops leaves that common contribution intact. A new
``Quantity`` with the same label creates an independent source. A Pint
replacement is exact. For an unassessed new reading use ``Quantity(value)``.

Supply a new signed pressure coefficient through ``baro_factor``. Its nominal
value can change screening and weights. The sum of the two effects in
``drop_changes`` recovers the difference within the rounding of the gravity
means. The table uses µGal for all three effect columns.

.. doctest::

    >>> factor = Quantity(0.4*u.uGal/u.mmHg, uncertainty=0.01, name="coefficient")
    >>> trial = revised.revise_pressure(baro_factor=factor)
    >>> difference = trial.estimate().compare(before)
    >>> rows = difference.drop_changes
    >>> np.testing.assert_allclose(
    ...     rows.change.sum(), difference.gravity.nominal.magnitude, rtol=0, atol=5e-7)

Interpret a partial budget
--------------------------

Use ``estimate(inputs)`` to supply independent calibration information without
changing any nominal observations. For example, provide an illustrative
setup height uncertainty of 1 mm and a gradient uncertainty of 2 µGal/m.
The profile error vector multiplies powers of height divided by 1 m.
Omit the constant coefficient because it cancels.

.. doctest::

    >>> inputs = UncertaintyInputs(
    ...     setup_errors=Quantity(0*u.mm, uncertainty=1, name="setup"),
    ...     profile_errors=Quantity([0]*u.uGal, uncertainty=2, name="gradient"))
    >>> baseline = target.estimate(inputs)
    >>> higher = target.transfer(height=1.3*u.m).estimate(inputs)
    >>> shift = higher.compare(baseline)
    >>> round(float(shift.gravity.nominal.magnitude), 4)
    -30.0
    >>> round(float(shift.uncertainty_budget.std.magnitude), 3)
    0.2

The same gradient error acts over the 0.1 m difference. Inspect
``baseline.uncertainty_budget.table()`` for contributions to absolute
gravity. Its ``known_std`` covers assessed sources only. The combined
``std`` is available when no unresolved source has a nonzero response.
The scatter-based ``statistical_error`` is reported separately.

The first-order calculation treats the observed selection and weights in
each solution as fixed. It assumes independent fits conditional on shared
calibrations and supports zero-gradient trajectory fits. A nominal change
of wavelength or counter frequency requires a new physical reduction.
Two independently fitted projects cannot be paired with ``compare``.

Review selected drops
---------------------

Inspect the fitted residuals before excluding a drop. The following
sensitivity test temporarily removes one observation. A manual decision
changes the selected rows after screening. It leaves the original fit and
all unrelated decisions intact.

.. doctest::

    >>> key = target.drop_review.id.iloc[0]
    >>> trial = target.revise_screening(reject=key, reason="Test first drop influence")
    >>> trial.drop_review.reason.iloc[0]
    'rejected'
    >>> bool(trial.drop_review.weight.iloc[0] == 0)
    True
    >>> restored = trial.revise_screening(reinstate=key, reason="End sensitivity test")
    >>> bool(restored.gravity == target.gravity)
    True

Use ``initial_reason`` to distinguish a prior exclusion from a nonfinite or
sigma rejection. A new pressure series may change the screening outcome.
Reprocessing stops if a recorded edit would no longer change the decision.
Review that observation again from the earlier solution.

Branch a reduction in memory
-----------------------------

A snapshot keeps an independent copy of the occupation, decisions and
uncertainty inputs. Start each trial from the intended parent. The
original reduction stays available while you work on either branch.

.. doctest::

    >>> base = target.snapshot(inputs, reason="Reviewed morning occupation")
    >>> omitted = base.revise_screening(reject=key, reason="Test first drop influence")
    >>> sibling = base.reprocess(sigma=4, reason="Compare clipping limits")
    >>> recovered = omitted.revise_screening(reinstate=key, reason="End test")
    >>> recovered.parent is omitted and sibling.parent is base
    True
    >>> [item.accepted for item in recovered.history]
    [4, 3, 4]
    >>> recovered.decision_history.reason.tolist()
    ['Test first drop influence', 'End test']
    >>> delta = recovered.estimate().compare(base.estimate())
    >>> float(delta.uncertainty_budget.std.magnitude)
    0.0

Each record gives the reason, the gravity in µGal, the parent ID and
changes in membership. Automatic changes appear in the records. The
decision history lists explicit edits, including reversals. Use
``base.project`` for a detached working copy. Changing that copy leaves
all recorded reductions intact.

For a pressure trial, start with the uncertain readings to preserve
the sensor errors. Replacing an input supersedes its earlier error.
Retargeting with the same profile retains its coefficient sources.
Reassess the coefficients for a different survey and supply any error
of a new target explicitly.

.. doctest::

    >>> check = base.revise_pressure(
    ...     base.estimate().pressure + offset, reason="Assess barometer offset")
    >>> delta = check.estimate().compare(base.estimate())
    >>> round(float(delta.uncertainty_budget.std.magnitude), 3)
    0.06

Align an external barometer
---------------------------

Supply time-tagged absolute pressures and a gap limit justified by the
sampling and weather conditions. Here a synthetic pair of observations
brackets all four drops. The same offset affects both readings.

.. doctest::

    >>> from gmeterpy.meters.gabl import PressureSeries
    >>> times = project.index[[0, -1]]
    >>> readings = Quantity([740., 743.]*u.mmHg, uncertainty=0.1, name="sensor")
    >>> barometer = PressureSeries(
    ...     times, readings + offset, sample_ids=["start", "end"], reference="station A")
    >>> external = base.revise_pressure(
    ...     barometer, max_gap=3*u.min, reason="Check an independent barometer")
    >>> trace = external.project.pressure_alignment
    >>> trace.left_id.tolist()
    ['start', 'start', 'start', 'end']
    >>> np.testing.assert_allclose(trace.right_weight, [0., 1/3, 2/3, 0.])
    >>> np.testing.assert_allclose(
    ...     external.estimate().pressure.nominal.magnitude, [740., 741., 742., 743.])

Each interpolated pressure is a weighted sum of its bracketing samples.
Two drops using a common sample share its error. The original sensor,
sample IDs and epochs are available through ``external.project.pressure_series``.
The external series replaces the native readings and their errors.

Times are aligned in elapsed TAI seconds at nanosecond resolution.
All drop epochs must be covered, even for excluded drops. A direct match
takes the observed value regardless of adjacent gaps. The example assumes
exact timestamps and linear variation between samples. Assess interpolation
and timing errors separately if they matter for the occupation.

Assign dated calibration certificates
--------------------------------------

Use the instrument log to identify the physical component and its
configuration for the occupation. Supplying the schedule declares that
deployment. The reader cannot infer it from a station name. Use one
schedule per calibrated input. A certificate covers its first UTC epoch
and excludes its end. Adjacent intervals can meet at a drop epoch.
Overlaps and uncovered drops, including exclusions, invalidate the assignment.

In this example a synthetic counter certificate gives a relative standard
uncertainty of 5 × 10⁻¹⁰. All four drops share that error. A second issue
retains the reference and adds an independent contribution of 3 × 10⁻¹⁰.

.. doctest::

    >>> from dataclasses import replace
    >>> from gmeterpy.meters.gabl import CalibrationCertificate, CalibrationSchedule
    >>> frequency = Quantity(1., uncertainty=5e-10, name="reference")
    >>> issue = CalibrationCertificate(
    ...     instrument="F12", configuration="mode A", parameter="clock_scale",
    ...     certificate_id="C24", version="1", valid_from="2025-01-01",
    ...     valid_until="2026-01-01", value=frequency)
    >>> counter = CalibrationSchedule(
    ...     instrument="F12", configuration="mode A", certificates=[issue])
    >>> first = base.assign_calibrations(counter, reason="Match counter log")
    >>> extra = Quantity(0., uncertainty=3e-10, name="repeat")
    >>> new_issue = replace(issue, version="2", value=frequency + extra)
    >>> second = first.assign_calibrations(
    ...     replace(counter, certificates=[new_issue]), replace_existing=True,
    ...     reason="Updated counter assessment")
    >>> second.calibration_assignments.version.tolist()
    ['2', '2', '2', '2']
    >>> change = second.estimate().compare(first.estimate())
    >>> float(change.gravity.nominal.m_as(u.uGal))
    0.0
    >>> round(float(change.uncertainty_budget.std.m_as(u.uGal)), 3)
    0.589

The reference cancels in this difference because both issues use the
same source. Identical document numbers or source names alone imply
no correlation. Use ``first.calibration_assignments`` for the earlier
trace and ``first.inputs.clock_scale`` for the original schedule.

An assignment assesses uncertainty around existing observations.
Changing nominal wavelength or frequency requires a new reduction.
For revised pressure or admittance, supply the errors with the revised
values. Include an external sensor's calibration in its sample quantities
before interpolating them to the drops.

Inspect a fitted occupation
----------------------------

A fitted state collects the retained crossings, regression diagnostics
and numerical reduction in a detached record. It includes excluded drops.
Find a trajectory by its original session, series and number. The UTC
observation time alone may identify several drops.

.. doctest::

    >>> state = target.fitted_state()
    >>> fit = state.fit_for(state.inventory.id.iloc[0])
    >>> fit.time.shape, fit.distance.shape, fit.residuals.shape
    ((81,), (81,), (81,))
    >>> bool(fit.params[1] * 1e8 == fit.results["g0"])
    True
    >>> state.settings["light_sampling"]
    'est'
    >>> bool(state.occupation.final.g_result.item() == target.gravity.magnitude)
    True

The fitted coefficients are velocity, acceleration and position in SI
units. The covariance follows that order. Add ``fit.time_offset`` to the
fit times to recover the retained crossings on the original elapsed
clock. Discarded crossings and native file bytes remain in the acquisition
files. The active correction definitions and evaluated columns describe
the reduction before height transfer. See ``state.contributions`` for the
signed transfer, weights and final contributions in µGal.

Preserve correlations between results
--------------------------------------

Use a quantity state when the result must retain its signed response to
each original source. The response retains the original columns even for
a subset of observations. Restore related results with one source registry
to catch inconsistent definitions as soon as they are encountered.

.. doctest::

    >>> from thegeodesy.metrology import QuantityState, SourceRegistry
    >>> baseline_state = QuantityState.capture(first.estimate().gravity)
    >>> updated_state = QuantityState.capture(second.estimate().gravity)
    >>> sources = SourceRegistry()
    >>> updated = updated_state.restore(sources)
    >>> baseline = baseline_state.restore(sources)
    >>> round(float((updated - baseline).uncertainty.std.m_as(u.uGal)), 3)
    0.589

The absolute assessments still have unresolved terms. Shared unknown
errors with identical signed responses cancel in the difference. A
matching label alone cannot establish this dependence.

Reopen the fitted observations offline
---------------------------------------

Save the fitted state for inspection in another session. The file
contains the retained samples, fit covariance, signed corrections,
source labels and occupation tables. It can be moved independently
of the native acquisition. This example uses a temporary directory.

.. doctest::

    >>> from pathlib import Path
    >>> from tempfile import TemporaryDirectory
    >>> from gmeterpy.meters.gabl import GABLFittedState
    >>> with TemporaryDirectory() as directory:
    ...     path = Path(directory) / "morning.gabl"
    ...     state.save(path)
    ...     opened = GABLFittedState.load(path)
    >>> opened.inventory.equals(state.inventory)
    True
    >>> np.testing.assert_array_equal(
    ...     opened.fit_for(fit.id).residuals, fit.residuals)
    >>> opened.occupation.final.equals(state.occupation.final)
    True

Use a new filename for each result. Set ``overwrite=True`` to replace
an existing file after a successful write. A versioned manifest and
SHA-256 checksums protect against accidental damage. Use files from
trusted sources and check permission to share their contents. Opening
a fitted state reads stored observations and results only. The state
excludes the revision history and the full uncertainty assessment.

Version 5 retains the original measurement and signed uncertainty responses
when a change of units would otherwise lose them to rounding. This allows
related estimates saved separately to cancel a shared source after loading.
As in version 4, the archive stores a named unit as a fixed token and compound units as a
scale with a list of base units and powers. For example, a pressure
coefficient uses µGal to the first power and mmHg to the power −1.
Numerical values and signed responses stay in the same units. A supplied
measurement records its provenance separately from the physical values.
Auxiliary sensor columns can include count, digital signal and pixel units.
The writer rejects custom units with no representation in the supported
physical or detector units. Readers accept versions 1–4 and use their
stored values directly. To keep a file usable with earlier software, save a
new file and retain the original.

Continue from a saved revision
------------------------------

Use ``revision.save`` when you need to continue processing. Each file
includes the selected revision and its ancestors, sharing the retained
trajectory data once. Save sibling trials separately. A common source
registry checks definitions across files, in either loading order.

.. doctest::

    >>> from gmeterpy.meters.gabl import GABLRevision
    >>> with TemporaryDirectory() as directory:
    ...     original_path = Path(directory) / "baseline.gabl"
    ...     updated_path = Path(directory) / "trial.gabl"
    ...     first.save(original_path)
    ...     second.save(updated_path)
    ...     registry = SourceRegistry()
    ...     trial = GABLRevision.load(updated_path, sources=registry)
    ...     original = GABLRevision.load(original_path, sources=registry)
    >>> trial.parent.record.id == original.record.id
    True
    >>> difference = trial.estimate().compare(original.estimate())
    >>> bool(difference.uncertainty_budget.std == change.uncertainty_budget.std)
    True
    >>> excluded = trial.revise_screening(reject=key, reason="Inspect motion")
    >>> restored = excluded.revise_screening(reinstate=key, reason="Motion ruled out")
    >>> restored.estimate().compare(trial.estimate()).uncertainty_budget.std.magnitude.item()
    0.0

Opening a revision reads the stored assessment. Review decisions, shared
calibrations, external pressure observations and profile errors remain
available. Use ``trial.project.fit_for(key)`` for residuals and fit covariance.
Saved fits retain the numerical diagnostics used by the reduction.
Solver-specific methods that require a live regression are unavailable.

The stored values of a custom correction remain inspectable. Replacing
an input that requires the custom code raises an error. Register the
original provider on a detached working copy before recomputing that
correction. Save only completed occupations with retained trajectory fits.

Check a result before continuing
---------------------------------

Suppose the two solutions will be compared at 1.3 m after the first drop
is excluded from the second solution. A change of weights can expose
unresolved errors that cancelled in the earlier difference. For this
synthetic test, supply illustrative common standard uncertainties for
the remaining terms. The pressure error is 0.2 mmHg and the coefficient
error is 0.01 µGal/mmHg. The two counter issues share their reference.

.. doctest::

    >>> settings = replace(
    ...     inputs, clock_scale=counter, laser_scale=Quantity(1., uncertainty=1e-10),
    ...     barometer=offset,
    ...     baro_factor=Quantity(0*u.uGal/u.mmHg, uncertainty=0.01),
    ...     corrections={"c_polar": Quantity(0*u.uGal, uncertainty=0.02),
    ...                  "c_vac": Quantity(0*u.uGal, uncertainty=0.01)})
    >>> level = target.transfer(height=1.3*u.m)
    >>> initial = level.snapshot(settings)
    >>> updated = initial.assign_calibrations(
    ...     replace(counter, certificates=[new_issue]), replace_existing=True,
    ...     reason="Use second issue")
    >>> reviewed = updated.revise_screening(reject=key, reason="Check first drop")
    >>> expected = reviewed.estimate().compare(initial.estimate())
    >>> with TemporaryDirectory() as directory:
    ...     path = Path(directory)
    ...     initial.save(path / "baseline.gabl")
    ...     reviewed.save(path / "reviewed.gabl")
    ...     sources = SourceRegistry()
    ...     new = GABLRevision.load(path / "reviewed.gabl", sources=sources)
    ...     old = GABLRevision.load(path / "baseline.gabl", sources=sources)

For use across sessions, save both files in a persistent directory.
In the new session import ``GABLRevision`` and ``SourceRegistry`` as above
and open the files in either order. Inspection reads the recorded result.
Calling ``replay()`` explicitly repeats the occupation calculation on a
detached copy. Check the reports before using the recalculated estimates.

.. doctest::

    >>> a, b = old.replay(), new.replay()
    >>> a.differences, b.differences
    ((), ())
    >>> b.matches and b.revision_id == new.record.id
    True
    >>> delta = b.estimate.compare(a.estimate)
    >>> bool(delta.gravity.nominal == expected.gravity.nominal)
    True
    >>> delta.uncertainty_budget.table().equals(expected.uncertainty_budget.table())
    True
    >>> cross = b.estimate.gravity.covariance(a.estimate.gravity)
    >>> bool(cross == expected.after.gravity.covariance(expected.before.gravity))
    True

Replay sums the recorded signed corrections in the original order.
Inspect ``b.retained_corrections`` for the terms held fixed. External
pressure samples, when present, are aligned again. Screening, manual
decisions, height transfer, group weights, certificate assignments and
first-order propagation are repeated. The comparison uses exact equality,
including signed responses to unresolved sources. Numerical libraries
can affect the last digits. Inspect the named tables or estimate fields
if ``differences`` is nonempty. Reproducing the result cannot validate
the original fits or the physical models behind the saved corrections.

To change the solution, create a child from the desired revision. Here
we reinstate the drop and add an independent pressure offset. The first
change recovers the result just before the exclusion. The second adds
0.06 µGal of uncertainty to the difference.

.. doctest::

    >>> back = new.revise_screening(reinstate=new.record.removed, reason="End test")
    >>> float(back.estimate().compare(new.parent.estimate()).uncertainty_budget.std.magnitude)
    0.0
    >>> extra_offset = Quantity(0*u.mmHg, uncertainty=0.2)
    >>> child = back.revise_pressure(
    ...     back.estimate().pressure + extra_offset, reason="New offset uncertainty")
    >>> change = child.estimate().compare(back.estimate())
    >>> round(float(change.uncertainty_budget.std.m_as(u.uGal)), 3)
    0.06
    >>> child.parent is back and back.parent is new
    True

Identify the original observations
----------------------------------

A second reduction of the same recordings is another way to process
one visit. Check for reused observations before interpreting two results
as separate visits. The acquisition includes every recorded drop,
including rejected drops. Match its fingerprints to the local keys in
inventory order.

.. doctest::

    >>> recording = initial.acquisition
    >>> recording.id == new.acquisition.id
    True
    >>> len(recording.overlap(new.acquisition))
    4
    >>> len(recording.duplicates)
    0
    >>> recording.drop_ids == tuple(initial.project.inventory.id)
    True

Native fingerprints use the instrument clock label and all decoded time
and distance samples before trimming. They survive changes of directory,
UTC offset, fitting window and screening. A split retains its own subset
of the original fingerprints. A different fingerprint alone cannot
establish independence. Check the field records for edited observations
or changes in decoding. Earlier version 1 archives remain readable and
replayable. Their missing acquisition identity stays unknown, including
after a new save.

Describe an absolute occupation
--------------------------------

Use the transferred revision to describe one visit to a physical mark.
Here we assume the simulated values refer to the zero-tide system and a
common set of applied corrections. Verify both declarations against the
field record. A recorded tide convention must agree with the declaration.

.. doctest::

    >>> from gmeterpy.analysis import AbsoluteOccupation
    >>> conditions = dict(point="bolt", instrument="meter 1",
    ...                   tide_system="zero-tide", correction_basis="survey A")
    >>> visit_a = AbsoluteOccupation.from_gabl(initial, **conditions)
    >>> bool(visit_a.gravity.nominal == initial.gravity)
    True
    >>> visit_a.revision.record.id == initial.record.id
    True
    >>> visit_a.start.isoformat()
    '2025-01-01T08:00:00+00:00'

An independently reduced report may contain only one gravity value.
Declare its original acquisition identifier, source, UTC observation
interval, height above the mark and gravity in physical units. This
second synthetic visit has a standard uncertainty of 2 µGal.

.. doctest::

    >>> visit_b = AbsoluteOccupation(
    ...     station="A", height=130*u.cm, height_datum="mark",
    ...     start="2025-01-02T08:00Z", end="2025-01-02T09:00Z",
    ...     gravity=Quantity(981000000*u.uGal, uncertainty=2, name="second visit"),
    ...     statistical_error=1.3*u.uGal, acquisition_id="A-day2",
    ...     reference="synthetic report B", **conditions)
    >>> float(visit_b.gravity.uncertainty.std.m_as(u.uGal))
    2.0
    >>> visit_b.revision is None
    True

A Pint gravity value alone leaves its uncertainty unknown. Supply a
gMeterPy quantity to preserve a budget or shared calibration. The reported
statistical error remains separate. A summary cannot supply missing fit
diagnostics or establish whether another report used the same raw data.

Collect separate visits
-----------------------

Assemble visits after transferring them to a common height. The mapping
order determines the order of the gravity vector. Each label identifies
one visit, even when another visit uses the same local drop numbers.

.. doctest::

    >>> from gmeterpy.analysis import Occupations
    >>> visits = Occupations({"A": visit_a, "B": visit_b})
    >>> visits.table.index.tolist()
    ['A', 'B']
    >>> visits.table.height_m.tolist()
    [1.3, 1.3]
    >>> bool(visits.gravity[0].nominal == initial.gravity)
    True
    >>> visits["A"].revision.drop_review.equals(initial.drop_review)
    True
    >>> visits.table.loc["B", "missing"]
    ()

The collection checks the station, physical mark, local height datum,
reporting height, tide convention and correction basis. It refuses a
repeated acquisition or overlap in supplied observation IDs, even for
excluded observations. Give external reports stable acquisition IDs
and include globally scoped observation IDs where available. Keep two
reductions of the same drops in the revision comparison workflow.

For incomplete visits, ``known_std_ugal`` gives the subtotal for evaluated
sources. ``std_ugal`` remains missing until all contributing sources
are assessed. Matching instrument labels alone never create covariance.

Compare gravity across visits
-----------------------------

A difference is end minus start in µGal. The joint covariance includes
shared inputs and the reuse of a visit in several differences. It can be
singular. For example, B minus A plus C minus B equals C minus A.

.. doctest::

    >>> change_ab = visits.difference("A", "B")
    >>> bool(change_ab.nominal == visit_b.gravity.nominal - visit_a.gravity.nominal)
    True
    >>> visits.covariance().units == u.uGal**2
    True
    >>> visits.correlation().shape
    (2, 2)

For an analytical check take three synthetic observations with independent
standard uncertainties of 1 µGal and a shared zero with standard uncertainty
2 µGal. Each absolute result has variance 5 µGal². Two different results
have covariance 4 µGal². The zero cancels in every difference.

.. doctest::

    >>> common_zero = Quantity(0*u.uGal, uncertainty=2, name="common zero")
    >>> g = Quantity([10, 12, 9]*u.uGal, uncertainty=1, name="noise") + common_zero
    >>> example = Occupations({
    ...     name: replace(visit_b, gravity=g[i], acquisition_id=name,
    ...                   statistical_error=None, reference="synthetic " + name)
    ...     for i, name in enumerate("ABC")})
    >>> changes = example.differences()
    >>> changes.pairs
    (('A', 'B'), ('A', 'C'), ('B', 'C'))
    >>> changes.table.delta_ugal.tolist()
    [2.0, -1.0, -3.0]
    >>> changes.covariance().magnitude.tolist()
    [[2.0, 1.0, -1.0], [1.0, 2.0, 1.0], [-1.0, 1.0, 2.0]]
    >>> sources = example.source_table("A", "B").set_index("source")
    >>> bool(sources.loc["common zero", "cancels"])
    True
    >>> example.differences([("B", "A")]).table.delta_ugal.tolist()
    [-2.0]

The negative covariance between B minus A and C minus B comes from
opposite signs on the noise at B. For a pair with unresolved errors,
inspect ``missing`` on its budget. Use ``covariance(known_only=True)``
for the evaluated subtotal. The full covariance requires complete
budgets for the requested results. A shared unresolved input can cancel
in a difference even when it remains in both absolute results.

An exactly constant response across the accepted drops passes through
a normalized occupation mean unchanged. The comparison uses this identity
to avoid rounding residuals for common errors. Varying coefficients retain
their fitted projections. The recorded revision and replay are unchanged.

Reopen three visits and review one drop
------------------------------------------

For this synthetic experiment, observe four new drops on each of three
days. Use the same mark, vertical profile, laser and barometer as above.
Each clock calibration combines the common frequency reference and a
new independent scale error. Set up the meter afresh each day. These
uncertainties illustrate the calculation and require separate evidence
for a real comparison.

.. doctest::

    >>> from datetime import timedelta
    >>> def observe(day, series_count=1, bearings="n"):
    ...     noise = np.random.default_rng(100 + day)
    ...     readings = []
    ...     for index in range(4 * series_count * len(bearings)):
    ...         session, k = divmod(index, 4 * series_count)
    ...         series, i = divmod(k, 4)
    ...         epoch = datetime(2025, 1, day, 8) + timedelta(minutes=index)
    ...         g = 9.81 + (day + i + 2*series)*1e-7
    ...         z = 0.4*t + 0.5*g*t**2 + noise.normal(0, 1e-9, len(t))
    ...         info = dict(
    ...             station="A", seance="morning" if session == 0 else f"run{session}",
    ...             azimuth=bearings[session],
    ...             series=series+1, nn=i+1, time=epoch, accepted=True, meter_height=1.,
    ...             lat=48, lon=15, height=250, xp=0., yp=0., pres=740.+i,
    ...             baro_factor=0.3, temp=20., vac=0.001, aero_coeff=5.)
    ...         readings.append(FreeFallDrop(t, z, meta=info))
    ...     meter = GABLProject(readings)
    ...     meter.proc_drops(progress=False, light_sampling="est")
    ...     reduced = meter.reprocess().transfer(
    ...         height=1.3*u.m, profile=profile, height_datum="mark")
    ...     daily = replace(settings,
    ...         clock_scale=frequency + Quantity(0., uncertainty=3e-10, name="clock repeat"),
    ...         setup_errors=Quantity(0*u.mm, uncertainty=1, name="daily setup"))
    ...     return AbsoluteOccupation.from_gabl(reduced.snapshot(daily), **conditions)
    >>> original = Occupations({name: observe(i) for i, name in enumerate("ABC", 1)})
    >>> expected = original.differences()
    >>> pairs = expected.pairs
    >>> pairs
    (('A', 'B'), ('A', 'C'), ('B', 'C'))

Save each visit to its own file. Open all three in reverse order, then
request the original directed pairs to compare the same rows. The
absolute tolerance of 10⁻¹³ µGal² below allows for roundoff when summing
the covariance contributions in a different order.

.. doctest::

    >>> with TemporaryDirectory() as directory:
    ...     files = {name: Path(directory) / name for name in original}
    ...     for name, visit in original.items():
    ...         visit.save(files[name])
    ...     opened = Occupations.from_files(dict(reversed(list(files.items()))))
    >>> list(opened)
    ['C', 'B', 'A']
    >>> offline = opened.differences(pairs)
    >>> np.testing.assert_array_equal(
    ...     offline.gravity.nominal.m_as(u.uGal), expected.gravity.nominal.m_as(u.uGal))
    >>> np.testing.assert_allclose(
    ...     offline.covariance().magnitude, expected.covariance().magnitude, rtol=0, atol=1e-13)
    >>> audit = opened.source_table("A", "B").set_index("source")
    >>> bool(audit.loc["barometer offset", "cancels"])
    True
    >>> audit.loc["clock repeat", "shared"].tolist()
    [False, False]

The shared pressure offset cancels because the coefficient is the same
on every drop. The two clock repeat errors have separate identities.
The files contain the observations, fitted results and review history.
No native directory, trajectory refit or online predictor is needed.
Use a persistent directory to continue in another session. Open trusted
files only and check permission before sharing observation data.

Temporarily exclude the first drop in B. Holding A and C fixed, the
change in B enters B minus A positively and C minus B negatively. The
difference between C and A is unaffected. Compare the revisions using
the original source identities so that unchanged errors cancel.

.. doctest::

    >>> b = opened["B"].revision
    >>> first_drop = b.estimate().drop_ids[0]
    >>> check = b.revise_screening(reject=first_drop, reason="Sensitivity test")
    >>> revised = opened.with_revision("B", check)
    >>> effects = revised.changes_from(opened, pairs)
    >>> shift_b = (revised["B"].gravity - opened["B"].gravity).nominal.magnitude
    >>> bool(shift_b != 0)
    True
    >>> np.testing.assert_array_equal(effects.nominal.magnitude, [shift_b, 0, -shift_b])
    >>> (effects.uncertainty.std.magnitude > 0).tolist()
    [True, False, True]
    >>> restored = check.revise_screening(reinstate=first_drop, reason="End test")
    >>> residual = revised.with_revision("B", restored).changes_from(opened, pairs)
    >>> residual.nominal.magnitude.tolist()
    [0.0, 0.0, 0.0]
    >>> residual.uncertainty.std.magnitude.tolist()
    [0.0, 0.0, 0.0]

Use ``revised["B"].save(path)`` to retain this trial separately and
``AbsoluteOccupation.load(path)`` to read a single visit. A supplied
report can be saved and reopened the same way. It retains only the
reported observations and sources and has no fitted history to edit.
Two revisions of B still represent one acquisition and cannot be
counted as separate visits.

Inspect the hierarchy of a visit
--------------------------------

A fitted revision retains the contribution of every drop. Inspect those
contributions by physical series, session or bearing. The gravity and
UTC epoch in each group use the recorded drop weights divided by their
sum within that group. This preserves the actual occupation shares even
if the reduction used a different grouping for screening or averaging.

.. doctest::

    >>> diagnostics = check.diagnostics()
    >>> len(diagnostics.membership), len(diagnostics.drops.table)
    (4, 3)
    >>> diagnostics.series.table.id.tolist()
    [('morning', 1)]
    >>> diagnostics.sessions.table[["recorded", "accepted"]].values.tolist()
    [[4, 3]]
    >>> diagnostics.bearings.table.id.tolist()
    ['n']
    >>> diagnostics.series.covariance().units == u.uGal**2
    True
    >>> a = diagnostics.sessions.gravity
    >>> a.covariance(diagnostics.drops.gravity).shape
    (1, 3)

The levels include groups with accepted drops. The membership table
also retains excluded observations and fully rejected groups. Repeated
timestamps are allowed. Match by drop ID. All four levels share the
original sources, so combining a mean with its own drops as independent
observations would reuse evidence. Transfer the occupation first if
the physical heights differ.

Check excess scatter among drops
--------------------------------

If the underlying gravity is constant within each series, compare the
sample variance of its accepted drops with the variance predicted by
the recorded sources. Shared offsets cancel. An unresolved source
that changes a contrast prevents a complete assessment.

.. doctest::

    >>> noise = b.diagnostics().drop_repeatability()
    >>> int(noise.pooled.dof)
    3
    >>> bool(noise.table.excess_ugal2.iloc[0] > 0)
    True
    >>> noise.occupation_variance.units == u.uGal**2
    True

The signed excess is observed minus modeled variance in µGal². Keep
negative values for diagnosis. To project a candidate independent noise
component, take the positive part for each series and sum the variances
times squared drop weights. The result is conditional on the observed
selection and weights. Trends, outliers and correlations can also
produce scatter. This calculation leaves the budget and the separately
reported statistical error unchanged.

Assess variation among series
-----------------------------

Now simulate three series per session. Estimate a common additional
series variance across comparable visits, each with a separate setup.
Subtract the predicted variance of the contrasts, including the extra
drop noise projected into each series mean. A shared session offset
cannot be identified from these contrasts.

.. doctest::

    >>> from gmeterpy.meters.gabl import series_repeatability
    >>> repeated = Occupations({name: observe(i, 3) for i, name in enumerate("ABC", 1)})
    >>> study = series_repeatability(repeated)
    >>> study.table.dof.tolist()
    [2, 2, 2]
    >>> study.variance.units == u.uGal**2
    True
    >>> study.table.omit_ugal2.notna().all().item()
    True
    >>> study.drops["A"].lags([0, 60, 120]*u.s).pairs.tolist()
    [0, 9]
    >>> study.lags([0, 6, 10]*u.min).pairs.tolist()
    [6, 3]

Inspect ``omit_ugal2`` to see how the signed pooled estimate changes
with each session left out. Pool by contrast count before taking the
positive part. The lag tables use elapsed time across exclusions and
midnight. Bins include the lower boundary. The descriptive correlations
use departures from each group mean. Short groups can induce negative
correlations and pairs share measurements. Inspect the time pattern
before relying on an independent error model.

Apply an empirical uncertainty scenario
---------------------------------------

Choose a model explicitly. A drop-only trial adds independent errors
with each series' estimated variance. The pooled trial uses the same
drop errors and adds a separate offset shared by the drops in each
series. The estimated scales are treated as fixed. Check that no
other assigned term already represents this scatter.

.. doctest::

    >>> baseline_a = repeated["A"].revision
    >>> drop_trial = baseline_a.with_repeatability(
    ...     study.drops["A"], reason="Independent excess drop noise")
    >>> full_trial = baseline_a.with_repeatability(
    ...     study, reason="Independent drop noise and series offsets")
    >>> full_trial.drop_contributions.equals(baseline_a.drop_contributions)
    True
    >>> bool(full_trial.gravity == drop_trial.gravity == baseline_a.gravity)
    True
    >>> only_series = full_trial.estimate().gravity - drop_trial.estimate().gravity
    >>> bool(only_series.uncertainty.std.magnitude > 0)
    True
    >>> augmented = repeated
    >>> for name, visit in repeated.items():
    ...     trial = visit.revision.with_repeatability(study, reason="Test both components")
    ...     augmented = augmented.with_revision(name, trial)
    >>> augmented.changes_from(repeated).nominal.magnitude.tolist()
    [0.0, 0.0, 0.0]

The propagated uncertainty changes while the original statistical
error stays separate. An exclusion on the trial keeps the assigned
variances and source identities. A series with no accepted drops when
the assessment was made has no estimated variance. For a new estimate
or to restore such a series, revise the physical parent first and
repeat the analysis. Archives written in version 3 retain the assignments.
Versions 1 and 2 remain readable with no empirical components.

Separate session time and orientation
--------------------------------------

Compare repeated sessions at a common height. One north session
followed by one south session gives a north minus south difference.
The observations alone cannot distinguish an orientation effect
from a change with time.

.. doctest::

    >>> two = observe(4, bearings="ns").revision.diagnostics().session_effects()
    >>> two.trend_status
    'no repeated bearing'
    >>> two.table[["start", "end", "disjoint"]].values.tolist()
    [['s', 'n', True]]
    >>> four = observe(4, bearings="nsns").revision.diagnostics().session_effects()
    >>> four.table.kind.tolist()
    ['repeat', 'repeat', 'opposite']
    >>> four.trend_status, four.dof
    ('estimated', 1)
    >>> four.slope.nominal.units == u.uGal/u.h
    True
    >>> four.adjusted.covariance(four.adjusted).shape
    (3, 3)

Each session offset is relative to its own weighted bearing mean.
The fit uses the first session at each bearing as the origin of its
independent contrasts. It estimates one common linear rate within this
visit. The adjusted differences retain the recorded bearing weights
and subtract that rate times the signed interval. They include the
covariance with the estimated rate. Check ``disjoint`` for extrapolation
and inspect the residuals before interpreting this conditional model.
The original gravity is unchanged.

Test a common gravity value
----------------------------

For a stable mark, are the differences consistent with zero under the
specified error model? Start with the analytical example above. The
three readings of 10, 12 and 9 µGal share a zero with standard uncertainty
2 µGal and have independent noise of 1 µGal each. A common zero cancels
from the test and remains in the estimated gravity.

.. doctest::

    >>> fit = example.consistency(reference="A")
    >>> fit.contrasts.pairs
    (('A', 'B'), ('A', 'C'))
    >>> fit.dof, round(fit.chi_square, 6)
    (2, 4.666667)
    >>> round(float(fit.gravity.nominal.magnitude), 6)
    10.333333
    >>> round(float(fit.gravity.uncertainty.std.magnitude**2), 6)
    4.333333
    >>> fit.table.residual_ugal.round(3).tolist()
    [-0.333, 1.667, -1.333]

The reference sets the origin of the contrasts and retains its
uncertainty. Two differences span the three pairwise comparisons.
They share a visit, so the test uses their full covariance. The
standardized residuals are correlated. Use ``fit.whitened`` for the
coordinates whose squared values sum to the test statistic.

Compare the three fitted visits before and after the two empirical
assessments. Reopen the saved trials in reverse order and check the
result without repeating any fits or reading native observations.

.. doctest::

    >>> drop_only = repeated
    >>> for name, visit in repeated.items():
    ...     trial = visit.revision.with_repeatability(
    ...         study.drops[name], reason="Test independent drop noise")
    ...     drop_only = drop_only.with_revision(name, trial)
    >>> costs = [group.consistency().chi_square
    ...          for group in (repeated, drop_only, augmented)]
    >>> bool(costs[0] >= costs[1] >= costs[2])
    True
    >>> with TemporaryDirectory() as directory:
    ...     paths = {name: Path(directory) / name for name in augmented}
    ...     for name, visit in augmented.items():
    ...         visit.save(paths[name])
    ...     trials = Occupations.from_files(dict(reversed(list(paths.items()))))
    >>> recovered = trials.consistency()
    >>> recovered.dof
    2
    >>> np.testing.assert_allclose(recovered.chi_square, costs[2], rtol=1e-13, atol=0)
    >>> physical = trials
    >>> for name, visit in trials.items():
    ...     physical = physical.with_revision(name, visit.revision.parent)
    >>> bool(series_repeatability(physical).variance == study.variance)
    True

The tolerance allows for floating-point summation in the reordered
covariance calculation. A smaller statistic after adding variance is
expected. It cannot validate the added noise model. The upper-tail
probability assumes Gaussian errors with specified covariance. Interpret
it as conditional when error scales or weights came from these data.
An unresolved error that affects a contrast blocks the test. Disagreement
calls for checking the mark, timestamps, calibrations and corrections
before attributing a physical change.

For a different screening decision, start from ``physical``, revise
the selected visit and repeat the assessment. A revised pooled variance
can affect the uncertainties of comparisons between two unchanged
visits, even when their gravity difference stays fixed.
