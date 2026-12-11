User guide
==========

Units (``gmeterpy.units``)
--------------------------

gMeterPy uses ``astropy.units`` for calculations with physical units. Import
``gmeterpy.units`` to use Astropy's units together with the additional units
defined by gMeterPy:

>>> import gmeterpy.units as u

Express gravitational acceleration in SI units:

>>> gravity = 9.8 * u.m / u.s**2
>>> gravity
<Quantity 9.8 m / s2>

Convert it to the CGS unit gal:

>>> gravity.to(u.Gal)
<Quantity 980. Gal>

Use ``uGal`` for microgals:

>>> gravity.to(u.uGal)
<Quantity 9.8e+08 uGal>

gMeterPy also defines the eotvos (``E``), a unit of gravity gradient:

>>> gradient = 0.3086 * u.mGal / u.m
>>> gradient.to(u.E)
<Quantity 3086. E>


Constants (``gmeterpy.constants``)
----------------------------------

gMeterPy extends ``astropy.constants`` with constants used in gravimetry.

.. list-table::
   :header-rows: 1

   * - Constant
     - Description
   * - ``omega``
     - Mean angular rotation rate of the Earth
   * - ``atm_sens``
     - Default gravity/pressure sensitivity (0.3 uGal / mbar)

International Standard Atmosphere
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The Standard Atmosphere (ISO 2533:1975) is used to calculate
the normal pressure in the atmospheric pressure correction.

.. list-table::
   :header-rows: 1

   * - Constant
     - Description
   * - ``p0``
     - Standard atmospheric pressure at sea level
   * - ``L``
     - Temperature lapse rate
   * - ``Tn``
     - Standard thermodynamic air temperature at sea level
   * - ``gn``
     - Standard acceleration of free-fall
   * - ``M``
     - Air molar mass at sea level
   * - ``R``
     - Universal gas constant


Vertical gravity fitting
------------------------

The reference method is the floating-gravity polynomial fit in Section 3,
Eq. (3-2), of Jaakko Mäkinen (2010) [Makinen2010]_, reproduced in Fig. 2a:

.. math::

   \hat g_{is} = b_s + g(h_{is}), \qquad v_{is} = \hat g_{is} - g_{is}.

Each measurement set has its own freely estimated offset ``b_s``. Polynomial
coefficients are shared across sets. OLS minimizes squared residuals of the
floating level values, not of all pairwise gravity differences. Sets containing
two or three levels enter as two or three level values, respectively; the
paper uses equal weighting without weights derived from the listed tie errors.

For degree :math:`n`, define the height-power vector
:math:`\mathbf h=(1,h,\ldots,h^n)^{\mathsf T}`. The polynomial, gravity
difference, and standard uncertainty use the following notation.

.. math::

   g(h) = \sum_{k=0}^{n} a_k h^k = \mathbf a^{\mathsf T}\mathbf h,
   \qquad a_0=0.

.. math::

   \Delta g_{ij} = g(h_j)-g(h_i) = \mathbf a^{\mathsf T}\mathbf h_{ij},
   \qquad \mathbf h_{ij}=\mathbf h_j-\mathbf h_i.

.. math::

   u(\Delta g_{ij}) = \sqrt{\mathbf h_{ij}^{\mathsf T} C_a \mathbf h_{ij}}.

Here :math:`C_a` denotes coefficient covariance. The fixed constant has zero
variance and covariance, so its row and column are zero in the model.

Within a set, ties can connect the heights in any direction. For the
incidence matrix :math:`B` (−1 at the start and +1 at the end of each tie),
equal independent level errors with variance :math:`\sigma^2` give tie
covariance :math:`\sigma^2 B B^T`. This matrix is singular for redundant
loops. Reconstructing the levels and fitting a separate offset per set
accounts for these correlations without inverting the tie covariance.

This is the polynomial-fitting step only. Pier attraction modelling and the
remove–restore procedure discussed elsewhere in the paper are not implemented.
The regression test reproduces the published quadratic coefficients and the
1.200 m to 0.050 m correction, including their one-sigma uncertainties. Correction
uncertainty uses the full coefficient covariance, including off-diagonal terms,
as required by the paper.

.. [Makinen2010] Jaakko Mäkinen (2010). *Gravity gradients above piers in
   absolute gravimetry: use remove-restore for the pier attraction*. Manuscript submitted
   to the Proceedings of the IAG Symposium on Terrestrial Gravimetry
   (TG-SMM2010), Saint Petersburg, Russia, 22–25 June 2010. Sections 3 and 5,
   Table 1, and Fig. 2a.

The ``vgfit`` command fits a polynomial to gravity differences measured at
different heights. It uses the same field names as the Python fitter.
``set_id`` identifies the measurement set, ``h1`` and ``h2`` give the
reference and target heights, and ``delta_g`` is gravity at ``h2`` minus
gravity at ``h1``. Legacy CSV headers ``runn``, ``level_1``, and ``level_2``
are accepted for fields where the Python name is absent. Use ``--columns``
to select columns by number instead.

The CLI recognizes the optional ``campaign_id`` header even with
``--columns``. Both ``fit()`` and ``leave_one_set_out()`` accept
``campaign_id`` as a keyword array. Supply one nonblank value per row
when using it.

* ``campaign_id`` identifies a survey. Each campaign can restart set
  numbering. There is no additional campaign offset.
* ``set_id`` identifies jointly adjusted levels within a campaign.
  Without campaigns, set IDs apply across the entire input. Both Python
  and the CLI use ``runn`` when ``set_id`` is absent.

The optional CSV column ``tie_id`` is metadata. Values may repeat or be
blank. The report preserves populated metadata columns in the source table.
Use ``source_row`` to match diagnostics to the original CSV rows.

For example, three independently reduced ties in one campaign can have
a nonzero loop misclosure. Here each tie gets its own offset.

.. code-block:: text

   campaign_id,set_id,tie_id,h1,h2,delta_g
   A,1,AB,49,788,-312.9
   A,2,AC,49,1311,-527.0
   A,3,BC,788,1311,-213.5

The fitted set key is ``campaign/set`` when campaigns are present.
Use this key for exclusions, plot highlights and diagnostics, for example
``--exclude-set A/2`` or ``exclude_sets=["A/2"]``. Each part is URL-escaped
so a slash inside an identifier becomes ``%2F``. The fitted observations
and held-out ties use this key in ``set_id``. Read ``results.tie_identifiers``
for the retained source row numbers, original IDs and corresponding
``set_key`` values. For campaigns, held-out ties preserve ``campaign_id`` and
the original set number in ``source_set_id``.

Choose ``set_id`` according to how the ties were reduced. Ties derived from
one set of adjusted gravity levels share an ID. For example, if levels
A, B, and C were adjusted together, give the A-to-B and A-to-C ties the
same ID and put A in ``h1`` for both. Those two ties already determine
the B-to-C difference. Give separately reduced ties different IDs, even
when they were collected during the same field visit.

The fit estimates a separate offset for each ID and assumes no correlation
between sets. Additional columns, including ``std``, are preserved for
reporting.

The CSV defaults to millimetres for both heights and microgals for gravity
differences. Set ``--height-unit`` and ``--gravity-unit`` to match the units
of your source data. The fitter converts to metres and microgals, and the
report prints the source table in its supplied units. Polynomial coefficient
n is in microgals per metre to the power n. Covariance entries use the
product of the corresponding coefficient units.

The fit uses statsmodels OLS with equal weights, following the paper.

An optional ``std`` column gives the standard uncertainty of each processed
tie's final gravity difference, in the source gravity unit. The set IDs describe which
ties share adjusted levels. Estimating a covariance matrix for the ties
would require more information about the original adjustment.

Equal weighting is the default because small differences in reported tie
uncertainties may not justify different weights, particularly across processing
methods or historical datasets. The floating formulation accounts for the
shared-level structure within each set. Additional correlations from prior
processing or systematic effects are
not modelled. Per-tie ``std`` values are retained for provenance and reporting,
but do not supply weights.

.. rubric:: Preparing the Aboa ties

The :download:`full Table 1 transcription <../examples/vgfit/makinen2010_table1.csv>`
preserves all nine rows and the original set numbers 1–5 in ``set_id``.
The added ``campaign_id`` column groups measurements by year (1994, 2000,
2004). These campaign labels are inferred from the dates. The source table gives heights in metres
above the top of the station marker and one-sigma errors from statistical
scatter.

Supply all nine differences using the published set numbers. In sets 4
and 5, the differences from 0.049 m to 0.788 m and 1.311 m imply the
0.788 m to 1.311 m differences of −214.1 and −212.5 µGal, respectively.
The fitter checks both loops and counts each of their three levels once.
The five sets give 12 level observations, five offsets and two polynomial
coefficients, leaving five residual degrees of freedom.

.. code-block:: python

   import pandas as pd

   from gmeterpy import units as u
   from gmeterpy.models.vgg.floating import FloatingGravityFit

   ties = pd.read_csv("makinen2010_table1.csv")

   h1 = ties.lower_height_m.to_numpy() * u.m
   h2 = ties.upper_height_m.to_numpy() * u.m
   delta_g = ties.gravity_difference_ugal.to_numpy() * u.uGal

   fitter = FloatingGravityFit(degree=2)
   results = fitter.fit(h1, h2, delta_g, set_id=ties.set_id, campaign_id=ties.campaign_id)
   model = results.fitted_model
   gravity_changes, gravity_uncertainty = model.gravity([0.5, 1.0] * u.m)
   difference, uncertainty = model.gravity_difference(1.200 * u.m, 0.050 * u.m)
   gradient, gradient_uncertainty = model.gradient(0.7 * u.m)

The transfer from 1.200 m to 0.050 m gives about 483.2 µGal with a standard
uncertainty of 1.8 µGal.

Model evaluation methods return a ``(value, uncertainty)`` tuple. Both
entries are quantities in the same units when coefficient covariance is
available. Models constructed without covariance return ``None`` for
uncertainty.

Arrays are paired by position. Each difference is target gravity minus
starting gravity. In each set the lowest height is
assigned zero gravity. Each height must be reachable from it and loops
must close within 1e-8 µGal. If published rounding breaks closure, supply
a connected subset without loops from the same adjustment.

Each distinct height contributes one gravity value per set. Repeated or
reversed ties check closure without increasing the weight of a level or
the residual degrees of freedom.
Use separate IDs for independently reduced ties. The polynomial and offsets
must be identifiable with residual degrees of freedom to estimate uncertainty.

The CLI reads the tie CSV and passes its heights and differences to
``FloatingGravityFit.fit()``. Reuse the fitter to apply the same degree to
several datasets.

After inspecting a fit, pass ``exclude_sets`` to refit using the same input
arrays. The fitter omits every tie in each selected set and records the IDs
in ``results.excluded_set_ids``. Pass the same IDs to
``leave_one_set_out()`` to run that diagnostic on the retained data.

.. code-block:: python

   reviewed = fitter.fit(
       h1, h2, delta_g, set_id=ties.set_id, campaign_id=ties.campaign_id,
       exclude_sets=["2004/4"],
   )

The fitted polynomial, regression diagnostics, and ``prediction_table(h1, h2)``
are available on ``PolynomialVerticalGravityFitResults``. The Mäkinen fit
returns ``FloatingGravityFitResults``, which also provides the prepared floating
observations and the ``plot()`` method.

``results.fitted_height_range`` gives the minimum and maximum heights used
in the floating gravity fit, in metres. Its ``prediction_table(h1, h2)``
flags extrapolation when either endpoint falls outside that range.

``results.observations`` contains heights in metres, gravity in microgals, set
identifiers in ``set_id``, and geodetic residuals (fitted minus observed).
``results.parameter_covariance`` contains covariance of all fitted parameters,
including offsets named ``offset[run=1]``. Each offset is the fitted intercept
for that set at height zero. The parameter table labels each offset with the
set's reference height, for example ``offset[1, 0.258 m]``.
Use ``results.reference_heights`` to read those heights in metres by set ID.
The covariance matrix uses the corresponding short label ``offset[1]``.
Polynomial parameters are labeled ``a1``, ``a2``, and so on.
``model.covariance`` returns the polynomial coefficient block as a NumPy
array in ascending power order, including the off-diagonal terms.

``gravity()``, ``gradient()``, and ``curvature()`` accept
``height_uncertainty`` for their evaluation heights. For
``gravity_difference()``, ``mean_gravity()``, ``mean_gradient()``, and
``potential_difference()``, supply one standard uncertainty for both
interval endpoints or a pair ordered as ``(h1, h2)``.

``transfer_gravity()`` uses separate ``reference_height_uncertainty`` and
``target_height_uncertainty`` keywords. ``potential_difference()`` also
accepts ``reference_height_uncertainty`` alongside a supplied reference.
Omitted uncertainties are treated as zero. Height errors are assumed
uncorrelated and independent of the fit and reference gravity.

Observations, parameters, standard errors, residuals, and covariance tables
are returned as independent copies. The fitted model is constructed once;
its public coefficients and covariance are also copies. The underlying
``results.regression`` object is shared for read-only inspection and retains
statsmodels' native observed-minus-fitted residual convention.

Diagnostics are inherited from ``gmeterpy.numerics.statistics.FitResults``:
``params``, ``sigma``, ``residuals``, ``whitened_residuals``,
``parameter_covariance``, ``number_of_observations``, ``number_of_unknowns``,
``degrees_of_freedom`` and ``s0``. Parameter counts include constants, and
residual degrees of freedom are determined by the backend model rank.

Use ``display(results.summary())`` in a notebook to see the full statsmodels
regression summary. Use ``results.parameter_summary()`` for the coefficient
table as a DataFrame, including test statistics, p-values, confidence
intervals, and a ``Unit`` column. The unit applies to the estimate,
standard error, and confidence bounds. Both methods default to 95%
intervals. Pass ``alpha=0.10`` for 90% intervals.

Use ``results.influence_table()`` to see leverage, internally studentized
residuals, and Cook's distance alongside the floating observations.
Studentized residuals retain the fitted-minus-observed sign.
The ``inspect`` column marks observations meeting the influence criteria.
The criteria use
``|studentized residual| > 2``, leverage greater than ``2p/n``, and
Cook's distance greater than ``4/n``, where ``p`` includes set offsets and
``n`` is the number of fitted observations. Unit leverage is flagged
separately because the studentized residual and Cook's distance are undefined
there. These rules identify observations for inspection.

To check transfer stability, refit after omitting each measurement set
and compare the correction at the same transfer heights.

.. code-block:: python

   transfers, held_out = fitter.leave_one_set_out(
       h1, h2, delta_g, set_id=ties.set_id, campaign_id=ties.campaign_id,
       transfer_h1=0.710 * u.m, transfer_h2=0 * u.m,
   )

``held_out`` gives predicted-minus-observed differences for ties excluded
from each refit in microgals and the fitted height range after omission.
``transfers`` gives each refit's transfer, standard uncertainty, and
signed shift from the full fit. The automatic tolerance is the full-fit
standard uncertainty for each transfer pair. ``transfer_tolerance_exceeded``
marks absolute shifts above the tolerance. It is missing if the shift or
tolerance is unavailable.
The table marks extrapolation and records fit failures in ``fit_error``.

Models can also be created directly from published coefficients:

.. code-block:: python

   from gmeterpy.models import PolynomialVerticalGravity

   model = PolynomialVerticalGravity(
       [0, -300, 12], covariance=[[0, 0, 0], [0, 4, 1], [0, 1, 9]]
   )

The default basis uses metres for height and microgals for gravity. Pass
``units=(gravity_unit, height_unit)`` when the supplied coefficients and
covariance use a different basis. The constructor converts them to metres
and microgals.

Supply coefficients in ascending order ``[a0, a1, ...]``, including the
constant, and any corresponding covariance. A fit to gravity differences
fixes the constant at zero and sets its covariance row and column to zero.
Coefficient n is in microgals per metre**n; covariance uses the same order.
Each evaluation returns a standard uncertainty when covariance is available.

``gravity(heights)`` evaluates the model in microgals. Use ``gravity_difference(h1, h2)`` for
:math:`g(h_2)-g(h_1)`. Use ``transfer_gravity()`` to carry a supplied gravity
value from a reference height to a target height, or ``mean_gravity()`` to
average the model over a height interval. ``mean_gradient()``
returns the gravity difference divided by the signed height separation.
Scalar and multidimensional array inputs are supported.
Measurement-set offsets remain in the fit
results and do not enter model evaluation.

To transfer a measured gravity value to several heights, pass the
measurement directly to ``transfer_gravity()``:

.. code-block:: python

   gravity, uncertainty = model.transfer_gravity(
       target_height=[0.71, 1.2] * u.m,
       reference_gravity=9.81 * u.m / u.s**2,
       reference_height=0.71 * u.m,
       reference_gravity_uncertainty=2 * u.uGal,
   )

``gravity()`` and ``mean_gravity(h1, h2)`` evaluate the original
polynomial. ``potential_difference()`` integrates that polynomial by
default. Supply a reference gravity and height to shift the gravity level
for that calculation:

.. code-block:: python

   delta_w, uncertainty = model.potential_difference(
       0 * u.m, 1 * u.m,
       reference_gravity=9.81 * u.m / u.s**2,
       reference_height=0.71 * u.m,
   )

A relative polynomial gives a potential difference in its relative gravity
datum. A reference on an absolute gravity datum supplies the offset needed
to integrate absolute gravity. A constant gravity shift :math:`c` changes
the potential difference by :math:`-c(h_2-h_1)`.

To evaluate gravity relative to a chosen height, use
``gravity_difference(h0, heights)``.

Run the command directly on the original transcription from the repository
root with an existing output directory.

.. code-block:: console

   vgfit examples/vgfit/makinen2010_table1.csv -n Makinen2010 -d 2 -o output \
     -c 1 4 5 6 --height-unit m --gravity-unit uGal

This writes ``output/makinen2010_table1_vgg_fit.png`` and
``output/makinen2010_table1_vgg_fit.txt``. The report preserves all nine rows.

.. rubric:: Input and output

* ``FILE`` gives the tie CSV. Use ``-`` for standard input.
* ``-n STATION`` or ``--station STATION`` labels the station in the plot and
  report. For standard input it also prefixes the output filenames.
* ``-o DIR`` or ``--output-dir DIR`` writes to an existing directory.
  Defaults to the current directory.
* ``--overwrite`` allows the command to replace existing outputs. By default,
  the command checks the requested output paths and stops if any already exist.

Output names are based on the input filename. For example,
``vgfit aboa_2004.csv -n Aboa`` writes ``aboa_2004_vgg_fit.png`` and
``aboa_2004_vgg_fit.txt``. With unnamed standard input, the filenames
are ``vgg_fit.png`` and ``vgg_fit.txt``.

The command prints the paths to the files it saves. Invalid input
values are identified by source column and data row, counting from 1
after the CSV header. Connectivity and loop closure errors identify the set.

.. rubric:: CSV format

* ``-c SET H1 H2 DG`` (or ``--columns SET H1 H2 DG``) selects four distinct
  CSV columns by number, counting from 1. For example, ``-c 1 4 5 6`` reads
  the set ID from column 1, reference and target heights from columns 4
  and 5, and gravity difference from column 6. Omit this option to detect
  standard or legacy headers automatically.
* ``--height-unit UNIT`` sets the input unit for both heights. Defaults to
  ``mm``.
* ``--gravity-unit UNIT`` sets the input unit for gravity differences.
  Defaults to ``uGal``. For example, use ``mGal`` for milligals.

.. rubric:: Fitting

* ``-d DEGREE`` or ``--degree DEGREE`` sets the polynomial degree. Defaults to 2.
* ``--exclude-set ID`` omits a set from the primary fit. Repeat for multiple sets.

.. rubric:: Diagnostics and reporting

* ``--leave-one-set-out`` checks transfer shifts to 0.000 m after omitting each
  retained set in turn. For each refit, it finds the starting height in the
  primary fit's measured range where the absolute shift divided by the primary
  transfer standard uncertainty is largest. The report flags a set when this
  ratio exceeds one. It uses the primary range for every comparison, including
  when an omission shortens that range. Omission details show the change in
  maximum transfer standard uncertainty both between heights within that
  range and for transfers from that range to 0.000 m.
* ``--no-full-fit`` omits the Full fit section, including the parameter table
  and full regression covariance matrix.

.. rubric:: Plotting

* ``--show-legend`` adds an in-plot legend matching markers to the report's set IDs.
* ``--highlight-set ID`` highlights one measurement set in the plot and mutes
  the others.
* ``--reference-height METRES`` sets the reference height for the plot's uncertainty
  band. Defaults to 0.710 m.

The CLI uses fixed axes for station comparisons. Detrended gravity spans
-10 to 10 microgals, and height spans 0 to 1.4 metres. The fitted curve and
uncertainty band are drawn over that height range.

To use a different uncertainty reference height, use ``--reference-height``.

.. code-block:: console

   vgfit examples/vgfit/makinen2010_table1.csv -n Makinen2010 -o output \
     -c 1 4 5 6 \
     --height-unit m --reference-height 0.8

After reviewing the initial report, rerun with the IDs you decide to exclude.
Use a separate output directory to keep both reports for comparison.

.. code-block:: console

   mkdir -p reviewed
   vgfit examples/vgfit/makinen2010_table1.csv -n Makinen2010 -o reviewed \
     -c 1 4 5 6 \
     --height-unit m --exclude-set 2004/4

The command leaves the input CSV intact. The new report lists the excluded
sets and retains the original input ties in its data section.
``--leave-one-set-out`` uses only the retained sets when exclusions are supplied.

Use ``vgfit -`` to read CSV from standard input. The plot subtracts the
secant gradient between the lowest observed height and 1 m.
If the lowest observation is exactly 1 m, automatic detrending uses the local
polynomial derivative there instead of a secant with coincident endpoints.

To generate individual outputs from Python, use the result's plot method
and the command's report writer.

.. code-block:: python

   from gmeterpy.cli.vgfit.report import write_report

   figure = results.plot(station="Makinen2010")
   write_report(
       results, "report.txt", station="Makinen2010", data=ties,
       columns={
           "h1": "lower_height_m", "h2": "upper_height_m",
           "delta_g": "gravity_difference_ugal",
       },
       height_unit=u.m,
   )

Callers own figures returned by ``plot``; the command closes its own figure.
Horizontal offsets from the fitted curve show the residuals of the
floating-level observations.
The fit summary includes the station, generation timestamp in UTC, and installed
gMeterPy version. It reports the retained ties and sets, and gives the residual
standard deviation with its residual degrees of freedom. It lists each excluded
set. **Leave-one-set-out test** follows when enabled. To document the reasons
for exclusions or include a review note from Python, pass ``exclusion_reasons``
or ``review_note`` to ``write_report()``.
The **Transfer model** section starts with the units and formulas for the gravity
difference and its standard uncertainty. **Model behaviour** lists the
fitted height domain, from the lowest to the highest retained observation
height. Over that interval it reports the maximum transfer standard
uncertainty (k = 1), the minimum and maximum fitted gradient, the
**Reference gradient** (the secant gradient), and the largest departure
from the secant joining the fitted height endpoints.
For the fitted gradient range and secant departure, the report checks
polynomial stationary points and the fitted endpoints.
For **Max transfer uncertainty**, the report uses SciPy's SHGO
optimizer to vary both heights continuously within the fitted range at
every polynomial degree. It reports zero if transfer
variance is identically zero, or marks the metric as unavailable if the
optimization fails or returns a lower variance than its initial probes.
**Max transfer uncertainty to 0.000 m** fixes the destination at 0 m and
checks stationary points of the transfer variance and both fitted
endpoints as source heights.
From Python, use ``PolynomialVerticalGravity.max_transfer_uncertainty()``
with a height interval and an optional ``destination``. The model also
exposes ``gradient_range()`` and ``max_secant_departure()`` for the same
interval.
Model behaviour and leave-one-set-out uncertainties treat heights as exact.
Residual standard deviation and leave-one-set-out transfer values are
displayed to 0.01 microgal. Calculated heights are displayed to 0.001 m. Other model behaviour values
use four significant digits.
The input data and transfer model coefficients and covariance retain their
precision.
The transfer model ends with the full-precision coefficient vector and
covariance matrix, with their shared coefficient order. It identifies the
fixed constant coefficient ``a0 = 0``.
The full fit displays the statsmodels estimates and standard errors to
three decimal places for the estimated polynomial coefficients and set
offsets. It lists parameter units and includes each set's reference height in
its offset label.
The full regression covariance follows the parameter table in the same
order and preserves full precision. Its entries use products of parameter
units. Use ``--no-full-fit`` to omit both tables, or pass
``include_full_fit=False`` to ``write_report()`` in Python.
The data section shows the input column mapping and units and prints the
original tie table with one-based source row numbers, including excluded
ties. Columns with no supplied values are omitted from the printout. Pass
the source table as ``data`` when writing a report from Python.

The **Leave-one-set-out test** shows the transfer pair, primary correction
and its standard uncertainty, and the transfer tolerance. The table
shows the signed shift and refitted transfer uncertainty for each omission
from the primary fit. An asterisk in **Flagged** marks a shift whose
magnitude exceeds the primary transfer's standard uncertainty. Every
omission uses the same threshold for that transfer pair. If that uncertainty
is zero or unavailable, the report still lists the available shifts. Changes
in fitted height coverage appear in the omission details for the affected set.
Use the flag to review
the transfer's dependence on the set. Exclude a set only for a documented
measurement problem. Gravity quantities are displayed to 0.01 microgal.
The report identifies unavailable shifts and marks an incomplete test.

For each flagged set, the details show changes in transfer correction,
uncertainty, and height coverage. The numeric changes use unrounded values.
The details also indicate when omitting the set makes the transfer extrapolate.
If every available shift meets the tolerance, the report shows the changes
for the largest shift.

Use
``--exclude-set ID`` to omit a set from the fitted model. Individual
floating-observation diagnostics are available through
``results.influence_table()`` in Python.
From Python, pass the second table from ``fitter.leave_one_set_out()`` as
``held_out_ties`` and the first as ``held_out_transfers`` if it contains one
transfer pair. Use ``transfer_h1`` and ``transfer_h2`` for a custom pair or
``transfer_tolerance`` for a fixed limit in microgals.

Library plots use the same detrending rule and automatic axis limits.
You can set the gradient, limits, and other presentation options by keyword.

.. code-block:: python

   figure = results.plot(
       station="Makinen2010",
       h_ref=0.710,
       subtract_gradient=-420,  # microgals per metre
       xlim=(-10, 10),         # microgals
       ylim=(0, 1.4),          # metres
       height_range=(0, 1.4),  # curve sampling range in metres
   )

``subtract_gradient`` shifts the displayed curve and observations.
``height_range`` defaults to the fitted height range and controls where
the curve is drawn independently of the axis limits. Dashed curve segments
mark extrapolation beyond the observed heights. The shaded band shows one
standard uncertainty in the gravity difference from ``h_ref`` to each
plotted height. A dotted line marks ``h_ref`` when it lies within the curve
range.

Use ``results.plot(highlight_set=1)`` to inspect set 1. The same option is
available on the command line as ``--highlight-set 1``.

The command leaves other open figures intact and closes its own figure even if
saving fails. Report formatting does not change pandas display settings.

The CLI prepares ties and saves outputs through the results methods.
The model owns fitting and scientific evaluation; results own diagnostics,
plotting and reporting.

Scientific models are provided by ``gmeterpy.models`` (formerly
``gmeterpy.corrections``). This includes vertical gravity gradients, atmospheric
pressure, polar motion and tides. Instrument-family calculations remain under
``gmeterpy.meters``, such as free-fall finite-speed-of-light corrections.
