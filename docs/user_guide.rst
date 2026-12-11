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
to select four headers by name or by position.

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

For unitless headers, the CSV defaults to millimetres for both heights and microgals for gravity
differences. Set ``--height-unit`` and ``--gravity-unit`` to match the units
of your source data. The fitter converts to metres and microgals, and the
report prints the source table in its supplied units. Polynomial coefficient
n is in microgals per metre to the power n. Covariance entries use the
product of the corresponding coefficient units.

By default the fit uses statsmodels OLS with equal weights, following the paper.

An optional ``std`` column gives the standard uncertainty of each processed
tie's final gravity difference, in the source gravity unit. The set IDs describe which
ties share adjusted levels. Estimating a covariance matrix for the ties
would require more information about the original adjustment.

Equal weighting is the default because small differences in reported tie
uncertainties may not justify different weights, particularly across processing
methods or historical datasets. The floating formulation accounts for the
shared-level structure within each set. Additional correlations from prior
processing or systematic effects are
not modelled by default. Per-tie ``std`` values are retained for provenance and reporting,
but do not supply weights.

.. rubric:: Weighting measured levels

Use ``--weights sd1 sd2`` when the two CSV columns give the standard
uncertainty of each endpoint in the input gravity unit. Values must be
positive and consistent wherever a level recurs in the same set. Each
level contributes once. This assumes independent level errors. Differences
sharing a level are therefore correlated. Do not substitute uncertainties
of gravity differences for endpoint uncertainties.

For correlated levels, use ``--level-covariance levels.json`` instead.
Supply one block per retained set, keyed by set ID. For example, a set A
with four levels could have this covariance in squared microgals.

.. code-block:: json

   {
     "A": {
       "heights_m": [0, 0.5, 1, 1.5],
       "covariance_ugal2": [[4, 1, 0, 0], [1, 4, 0, 0], [0, 0, 9, 1], [0, 0, 1, 9]]
     }
   }

Rows and columns follow the listed heights in metres. Blocks must be
symmetric and positive definite. Sets are independent. Both weighting
modes treat covariance as known and do not rescale parameter uncertainties
by reduced chi-square. Residual standard deviation describes scatter in
microgals. Use ``--unweighted`` to override configured endpoint columns.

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
root. The command creates the output directory if needed.

.. code-block:: console

   vgfit examples/vgfit/makinen2010_table1.csv -n Makinen2010 -o output

This writes ``output/makinen2010_table1_vgg_fit.png`` and
``output/makinen2010_table1_vgg_fit.txt``. The report preserves all nine rows.

.. rubric:: Help and effective settings

``vgfit --help`` lists the most common options and examples.
``vgfit --help-all`` includes advanced options, aliases and overrides.

.. code-block:: console

   vgfit ties.csv --show-config
   vgfit ties.csv --config vgfit.toml --ref 0.8 --show-config --json

``--show-config`` resolves columns and units from the CSV header and prints
each setting with its source. A command-line value takes precedence even
when it equals the built-in default. Other sources are the named TOML file,
CSV header and built-in defaults. Use ``--json`` to get a mapping of setting
names to ``value`` and ``source``. This mode skips fitting, row validation and
file creation. Use ``--check`` separately to inspect the measurements.

.. rubric:: Short options and configuration

.. code-block:: console

   vgfit ties.csv --compare --loso -s
   vgfit ties.csv --hu mm --gu uGal --ref 0.8 --auto
   vgfit examples/vgfit/makinen2010_table1.csv --config examples/vgfit/vgfit.toml -o results

Use ``-s`` for ``--summary-only``, ``--loso`` for ``--leave-one-set-out``,
``--hu`` and ``--gu`` for ``--height-unit`` and ``--gravity-unit``,
``--ref`` for ``--reference-height`` and ``--auto`` for ``--auto-limits``.
After the filename, ``--compare`` alone compares degrees 1, 2 and 3.
Supply a list such as ``--compare 1 2`` to choose the candidates.

Only ``--config FILE`` loads TOML defaults. Explicit command-line values
take precedence regardless of argument order. Without a setting in either
place, the built-in defaults and CSV header detection apply. For example,
the bundled configuration uses metres and produces a PDF plot.

.. literalinclude:: ../examples/vgfit/vgfit.toml
   :language: toml

Use top-level keys as shown. Other supported keys are ``station``,
``columns`` (four distinct header names or 1-based integers), ``compare`` (a list of positive
degrees), ``xlim`` and ``ylim`` (increasing pairs), and the booleans
``auto_limits``, ``leave_one_set_out`` and ``sets``. Unknown keys and invalid
types produce an error. Use ``--no-legend``, ``--fixed-limits``, ``--no-loso``,
``--no-sets`` and ``--no-compare`` to turn off configured options.
Overwriting files always requires ``--overwrite`` on the command line.
The replay command records the effective settings and works without the
TOML file.

.. rubric:: Export reusable settings

.. code-block:: console

   vgfit ties.csv --style publication --format pdf --quality --save-config station.toml
   vgfit next.csv --config station.toml --ref 0.8 --show-config
   vgfit next.csv --config station.toml --ref 0.8

``--save-config FILE`` reads the header and exports TOML without fitting or
writing a plot or report. It records resolved units, column names, CSV
settings and reusable model, plotting and reporting options. If the next
file uses different units, override the exported units explicitly. Named
mappings tolerate reordered columns. Numeric-only headers may require
position-based mappings.

Local paths, output names, overwrite permission, excluded and highlighted
sets, and individual gradient and transfer requests are omitted. An explicit
station label is retained. Existing destinations require ``--overwrite``.
The input CSV and the configuration being read are protected.

.. rubric:: Validate and preview a fit

.. code-block:: console

   vgfit ties.csv --check
   vgfit ties.csv --summary-only --transfer 0.710 0 --transfer 0.2 0.8
   vgfit ties.csv --name reviewed -o results -x 2004/4

``--check`` runs the fit in memory to validate the selected columns, units,
retained sets, connectivity, loop closure and model estimability. Use
``--check -q`` to check the exit status silently. Errors still go to standard
error. Use ``--summary-only`` for predictions or leave-one-set-out analysis.
Neither mode creates a directory or checks for existing output files.

Inspection counts input and retained rows, distinct retained heights,
independent differences and redundant ties. Within each retained measurement
set, a connected group of N levels contributes N minus one independent
differences. Additional ties are redundant. The command lists repeated
and reversed height pairs by data row, counting from 1 after the header.
It keeps consistent redundant ties and reports closure or connectivity
errors by set. Invalid cells are reported together before checking the sets.
``--check --json`` includes these counts and row lists under ``inspection``.

Repeat ``--transfer FROM TO`` to display signed gravity differences
``g(TO) - g(FROM)`` with their standard uncertainties in microgals.
Enter distinct heights in metres regardless of CSV units. Heights are treated
as exact. A warning marks each transfer with an endpoint outside the fitted
height range. Requested transfers and model comparisons appear in the
terminal, text report and JSON when those outputs are selected. Without
``--summary-only`` the usual plot and report are also written.

.. rubric:: Input and output

* ``FILE`` gives the tie CSV. Use ``-`` for standard input.
* ``-n STATION`` or ``--station STATION`` labels the station in the plot and
  report. For standard input it also prefixes the output filenames.
* ``-o DIR`` or ``--output-dir DIR`` creates the directory if needed.
  The default is the current directory.
* ``-q`` or ``--quiet`` suppresses the summary and file paths.
* ``-v`` or ``--verbose`` also shows the selected columns and input units.
* ``--overwrite`` allows the command to replace existing outputs. By default,
  the command checks the requested output paths and stops if any already exist.

Select individual outputs with ``--output``. The default selection is
``plot,report,terminal``. Use ``--output terminal`` for a file-free
summary. ``--output json`` writes a JSON file with the same basename as
the report. The existing ``--json`` mode writes JSON to standard output.

.. code-block:: console

   $ vgfit ties.csv --output report,json
   $ vgfit ties.csv --output plot,residuals --format pdf

Add ``--residuals`` to a normal fit to include a second figure with the
suffix ``_residuals``. It shows fitted minus observed gravity by height
and by set, standardized residuals and a normal Q–Q plot. These are
reconstructed levels, not individual CSV ties. Residuals can be correlated,
so use the Q–Q plot as a visual check. Undefined scores are omitted.

Use ``--name reviewed`` to write ``reviewed.png`` and ``reviewed.txt``.
Supply a basename and use ``-o`` for the directory. This leaves the station
label unchanged.

By default, output names are based on the input filename. For example,
``vgfit aboa_2004.csv -n Aboa`` writes ``aboa_2004_vgg_fit.png`` and
``aboa_2004_vgg_fit.txt``. With unnamed standard input, the filenames
are ``vgg_fit.png`` and ``vgg_fit.txt``.

The command prints the two file paths to standard output and a fit summary
to standard error. Invalid input
values are identified by source column and data row, counting from 1
after the CSV header. Connectivity and loop closure errors identify the set.

.. rubric:: CSV format

.. code-block:: console

   vgfit ties.csv --columns set lower upper dg --hu m
   vgfit survey.csv --delimiter ";" --decimal "," --encoding cp1251 --comment "#"
   vgfit survey.tsv --delimiter tab --check

The defaults are UTF-8, comma-separated fields, a decimal point and no
comment marker. UTF-8 byte order marks and whitespace around headers are
handled automatically. Header names must be unique after trimming. Use
``--delimiter tab`` for tab-separated input. The decimal and field
separators must differ. ``--comment`` skips records starting with the
specified character after optional whitespace. Embedded markers, including
those in quoted multiline fields, are preserved. The same options are
available as ``delimiter``, ``decimal``, ``encoding`` and ``comment`` in TOML.

Recognized aliases include ``set`` and ``run_id`` for the set ID,
``lower_height``, ``reference_height`` and ``from_height`` for the first
height, ``upper_height``, ``target_height`` and ``to_height`` for the second,
and ``gravity_difference`` and ``dg`` for gravity change. Unit suffixes
such as ``h1_m``, ``h2_m`` and ``dg_mgal`` are recognized. Use explicit
names if multiple descriptive headers could represent the same field.

* ``-c SET H1 H2 DG`` (or ``--columns SET H1 H2 DG``) selects four distinct
  CSV columns by name or by number, counting from 1. For example, ``-c 1 4 5 6`` reads
  the set ID from column 1, reference and target heights from columns 4
  and 5, and gravity difference from column 6. Omit this option to detect
  standard or legacy headers automatically. These take precedence over
  descriptive headers such as ``lower_height_m``, ``upper_height_m`` and
  ``gravity_difference_ugal``. Supported height suffixes are ``mm``, ``cm``
  and ``m``. Gravity suffixes are ``ugal`` and ``mgal``. Both heights must
  use the same unit. Explicit units override header detection, including
  when selecting columns by number.
* ``--height-unit UNIT`` sets the input unit for both heights. Defaults to
  ``mm``.
* ``--gravity-unit UNIT`` sets the input unit for gravity differences.
  Defaults to ``uGal``. For example, use ``mGal`` for milligals.

.. rubric:: Fitting

* ``-d DEGREE`` or ``--degree DEGREE`` sets the polynomial degree. Defaults to 2.
* ``-x ID``, ``--exclude ID`` or ``--exclude-set ID`` omits a set from the primary fit. Repeat for multiple sets.

.. rubric:: Gradients and measurement sets

.. code-block:: console

   vgfit ties.csv --gradient 0 0.710 1 --mean-gradient 0.2 1.2
   vgfit ties.csv --sets --leave-one-set-out --summary-only

The terminal summary includes the fitted coefficients and their standard
uncertainties. It also shows the local gradient at the plot reference height
(default 0.710 m). Use ``--verbose`` for the independent difference count,
CSV mapping and units.

``--gradient`` accepts one or more heights in metres. ``--mean-gradient``
takes two distinct heights in metres and can be repeated. The local gradient
is the derivative at a point. The mean gradient is the gravity change divided
by the signed height difference. Values and standard uncertainties are in
microgals per metre, treating the supplied heights as exact. The command
flags extrapolation when a height lies outside the retained range.

``--sets`` lists the retained measurement sets, including campaign prefixes
when present. Ties count input differences. Levels count reconstructed
heights within a set. RMS is the square root of the mean squared level
residual in microgals. With ``--leave-one-set-out`` the table includes the
maximum absolute transfer shift divided by its primary standard uncertainty.
When both options are selected, the terminal combines set statistics
and signed shifts in one table ranked by decreasing transfer ratio. Narrow
terminals show the measurements on multiple lines per set. The reference
gradient appears once when it is also requested explicitly. Redirected
summaries use plain text. Set ``NO_COLOR`` to disable terminal colour.

The requested tables appear in the terminal and text report. JSON exposes
``reference_gradient``, ``gradients``, ``mean_gradients`` and ``set_summary``.

.. rubric:: Reproducing a fit

The report and JSON ``provenance`` record the input filename and SHA-256
digest, software version, column mapping, units, degree, excluded sets,
reference height and a shell-quoted command. Run that command from a
directory containing a copy of the original CSV. For standard input, pipe
the same bytes to the command again. The digest includes line endings.
The replay command omits local input and output directories, overwrite
permission and verbosity flags. The existing JSON ``source`` field retains
the supplied input path.

.. rubric:: Compare polynomial degrees

.. code-block:: console

   vgfit ties.csv --compare 1 2 3 --summary-only

Each candidate uses the same retained sets. The command reports residual
standard deviation, residual degrees of freedom and corrected Akaike
information criterion (AICc). Lower AICc indicates a better balance of fit
and model complexity for these data. The primary degree (``-d``, default 2)
still determines predictions, diagnostics, plot and report. It must be
estimable even when it is absent from the comparison list.

With known level covariance, the comparison uses AIC on within-set
contrasts with the supplied covariance. Only the polynomial coefficients
count towards the penalty. JSON reports ``aic`` and ``delta_aic``.
The following AICc calculation applies to the default unweighted fit.

The Gaussian likelihood uses independent, orthonormal within-set contrasts
to remove the floating offsets. The sample size n is the number of retained
levels summed over sets minus the number of sets. The parameter count k is
the degree plus one for the variance. AICc adds ``2k(k+1)/(n-k-1)`` to AIC.
The score is unavailable when n is at most k + 1 or the residual sum of
squares is zero. A failed candidate does not suppress other rows.

The comparison marks the lowest available AICc. The difference from that
minimum is shown as dAICc. Akaike weights are proportional to
``exp(-dAICc / 2)``, normalized over unique, scored candidates only.
Unavailable scores and weights are shown as ``--`` in text and ``null``
in JSON. They do not trigger a change of degree.

The solver centers heights at the midpoint of their range and divides
by the half-range. It transforms coefficients, offsets and their full
covariance back to the metre basis. Compare ``scaled_condition_number``
with ``condition_number`` to see how scaling affects conditioning.

The second table reports the rank and condition number of the full
design matrix, including the set offsets and powers of height in metres.
The condition number depends on the basis and scaling. Maximum transfer
standard uncertainty is in microgals for pairs of heights within the
fitted interval. These values appear in JSON as ``rank``, ``condition_number``
and ``max_transfer_uncertainty_ugal`` alongside ``delta_aicc`` and
``akaike_weight``.

To reuse the same validated levels in Python, call
``FloatingGravityFit.prepare_ties(h1, h2, delta_g, set_id=sets)`` once.
Pass the returned ``PreparedTies`` to ``fit_prepared`` on each candidate
fitter. ``fit_with_omissions`` returns the primary fit, the domain transfer
checks and the held-out tie predictions. Treat the prepared tables as
read-only. Omitting a whole set preserves the levels of the other sets.

.. rubric:: Machine-readable output

.. code-block:: console

   vgfit ties.csv --json --summary-only --compare 1 2 3 --transfer 0.710 0 > fit.json

``--json`` replaces the terminal summary and file-path messages with one
JSON object on standard output. Add ``--summary-only`` to skip file creation.
The ``outputs`` array lists the plot and report when written. Warnings and
errors use standard error. ``--quiet`` and ``--json`` are mutually exclusive.

Coefficients start at the fixed zero intercept and follow increasing powers
of height in metres, with gravity in microgals. The covariance matrix and
coefficient standard uncertainties follow the same order. The result includes
the fitted range, residual statistics, exclusions, and requested transfers,
leave-one-set-out diagnostics and comparisons. Missing values use ``null``.

.. rubric:: Quality assessment

.. code-block:: console

   vgfit ties.csv -s --quality --loso --transfer 0.710 0
   vgfit ties.csv --quality --report-layout readable --report standard

``--quality`` adds a concise assessment to the terminal, text report and
JSON ``quality`` array. Each entry identifies the check, status and reason.
The fitter already requires an identifiable model with positive residual
degrees of freedom. The assessment calls attention to a single residual
degree of freedom, the minimum possible for estimating variance. It also
checks the reference height and any requested predictions against the
retained height interval.

Use ``--loso`` to include set influence. Ratios above one use the same
criterion as the detailed leave-one-set-out test. The status is ``not_run``
when this analysis was not requested. Missing ratios are marked ``incomplete``
and the affected sets are listed. A ``review`` status is advisory. The
assessment does not exclude observations, change the degree, or certify
that the fit meets a particular survey accuracy requirement.

.. rubric:: Diagnostics and reporting

* ``--leave-one-set-out`` checks transfer shifts to 0.000 m after omitting each
  retained set in turn. For each refit, it finds the starting height in the
  primary fit's measured range where the absolute shift divided by the primary
  transfer standard uncertainty is largest. The report flags a set when this
  ratio exceeds one. The terminal lists sets by decreasing ratio and shows
  the signed shift at the selected height. Missing values appear as ``--``. It uses the primary range for every comparison, including
  when an omission shortens that range. Omission details show the change in
  maximum transfer standard uncertainty both between heights within that
  range and for transfers from that range to 0.000 m.
* ``--report full`` is the default. It includes the full regression parameter
  and covariance tables, the transfer model and the original observations.
* ``--report standard`` retains the transfer model, its covariance and
  original observations, omitting the two full regression tables.
  ``--no-full-fit`` remains an alias for this level.
* ``--report brief`` retains the fit summary, reproducibility details,
  coefficient estimates and standard uncertainties, reference gradient
  and requested set, gradient and leave-one-set-out diagnostics. It omits
  the input table and covariance matrices.

Report detail affects the text file only. Terminal output, JSON and plot
settings are independent.

``--report-layout classic`` keeps the original text layout. Choose
``--report-layout readable`` for numbered sections, the fitted equation,
an aligned coefficient table with units and standard uncertainties, and
requested results near the start of the report. This option works with
all three detail levels. The standard and full reports keep the original
full-precision model coefficients and covariance in the transfer section.

.. rubric:: Plotting

* ``--legend`` or ``--show-legend`` adds an in-plot legend matching markers to the report's set IDs.
* ``--highlight ID`` or ``--highlight-set ID`` highlights one measurement set in the plot and mutes
  the others.
* ``-r METRES`` or ``--reference-height METRES`` sets the reference height for the plot's uncertainty
  band. Defaults to 0.710 m.

.. code-block:: console

   vgfit ties.csv --style publication --format pdf --legend --symmetric-x
   vgfit ties.csv --style monochrome --format svg --name print

``--style standard`` keeps the original appearance. ``publication`` uses
a colourblind-friendly palette and distinct markers. ``monochrome`` uses
grey tones and marker shapes. Both print styles place the optional set
legend outside the axes, label the reference height when visible, and
identify the band as one standard uncertainty on either side of the fit.
Grey background regions and dashed fit segments mark extrapolation. For
these styles PNG output uses 300 dpi. PDF and SVG retain vector graphics.

``--symmetric-x`` scales the gravity axis to the same extent on either
side of zero. An explicit ``--xlim`` takes precedence. Use ``--auto-limits``
as well to scale the height axis to the measured range.

The corresponding TOML keys are ``style``, ``report_layout``, ``quality``
and ``symmetric_x``. Use ``--no-quality`` and ``--no-symmetric-x`` to disable
those booleans for a single run.

By default, detrended gravity spans -10 to 10 microgals and height spans
0 to 1.4 metres. The command warns when plotted observations fall outside
the axes. ``--auto-limits`` scales the axes to the data and fitted curve.
``--xlim MIN MAX`` (microgals) and ``--ylim MIN MAX`` (metres) override
individual axes, including in automatic mode. The height limits also set
the range of the curve and uncertainty band. Repeat ``--highlight`` to
emphasize several sets. Use ``--format pdf`` or ``--format svg`` for
vector output. The default is PNG.

.. code-block:: console

   vgfit ties.csv --format pdf --auto-limits --highlight 1 --highlight 2
   vgfit ties.csv --format svg --xlim -15 15 --ylim 0 2 --name wider

To use a different uncertainty reference height, use ``--reference-height``.

.. code-block:: console

   vgfit examples/vgfit/makinen2010_table1.csv -n Makinen2010 -o output \
     -r 0.8

After reviewing the initial report, rerun with the IDs you decide to exclude.
Use a separate output directory to keep both reports for comparison.

.. code-block:: console

   vgfit examples/vgfit/makinen2010_table1.csv -n Makinen2010 -o reviewed \
     -x 2004/4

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
