Vertical gravity surveys
========================

Run these commands from the repository root after installing gMeterPy.
Use a fresh output directory for each run. The positional command writes
a text report and a PNG. Add ``--json`` for the input hash, individual ties,
closure checks, fitted coefficients, covariance and review tables.
The profile plot aligns each group of connected levels to the curve by
removing its mean discrepancy. The points have no absolute gravity datum.
The second panel shows residuals for the ties used in the adjustment.

For the historical floating-level fit with equal weights use
``vgfit -i examples/vgfit/sochi.csv -n Sochi`` or pipe the CSV into
``vgfit -i - -n Sochi``. Both write ``Sochi_all.png`` and
``vg_Sochi_fit_all.txt`` in the working directory, replacing existing
files. Adding review options such as ``--compare`` or ``--json`` switches
to the directed adjustment used by the positional commands below.

Sochi
-----

``sochi.csv`` is the historical gMeterPy field example. Three CG-5 meters
contributed nine differences in eight runs in 2014 and 2015. The file
records the date (month/day/year), station, observer, gravimeter and run
(``runn``). Heights ``level_1`` and ``level_2`` increase upwards in mm.
``delta_g`` is downward gravity at the second level minus that at the
first in µGal. The empty ``std`` and ``source`` fields supply no uncertainty
or further provenance. Here ``mark`` labels the assumed common height origin.

.. code-block:: console

   $ vgfit examples/vgfit/sochi.csv --datum mark --transfer 0.80 1.20 --loso --compare --residuals --highlight 5 --json -o sochi-review

The quadratic fit gives a change of −131.611768 µGal with standard
uncertainty 0.831721 µGal. Add the signed change to gravity at 0.80 m.
Omitting run 5 increases the change by 0.693 µGal. Inspect this influence
before deciding whether any observation warrants exclusion. The highest
level is 1.293 m. A target of 1.30 m requires ``--allow-extrapolation``
and the reported uncertainty omits any additional extrapolation error.

Aboa
----

``makinen2010_table1.csv`` contains the measurements from Table 1 of
J. Mäkinen (2010), *Gravity gradients above piers in absolute gravimetry:
use remove-restore for the pier attraction*, TG-SMM2010 conference
manuscript, St Petersburg, 22–25 June. The proceedings appeared in 2012,
pp. 90–97 (see the `National Land Survey of Finland bibliography
<https://www.maanmittauslaitos.fi/en/research/publications/geodesy-and-geodynamics/geodesy-and-geodynamics-publications-until-2021>`_).
The CSV adds ``campaign_id`` from the year of the survey. The manuscript
does not specify separate redistribution terms for the measurements.

.. code-block:: console

   $ vgfit examples/vgfit/makinen2010_table1.csv -n Aboa --datum marker --transfer 0.80 1.20 --loso --compare --json -o aboa-review

The instrument and method, date and set number identify each sequence.
``lower_height_m`` and ``upper_height_m`` are sensor heights in metres above
the top of the marker. ``gravity_difference_ugal`` uses the same sign as
Sochi. The table also gives height differences in metres, mean gradients
in µGal/m and one-sigma statistical errors for differences and gradients.
Those errors alone do not specify the covariance of the shared levels.

Sets 4 and 5 each include all three pairwise differences. Records 6 and 9
close their respective triangles. Seven independent contrasts remain,
giving five residual degrees of freedom. The quadratic change is
−163.053050 µGal with standard uncertainty 1.726434 µGal. This example
fits a polynomial directly and applies no pier attraction correction.

Reproduce both fits in Python
------------------------------

Both commands assume fixed heights and independent level errors of equal
unknown variance. Following the floating offsets in Mäkinen §3, equation
(3-2), differencing within each set eliminates the offset. For height
h in metres use p(h) = a₁ h + a₂ h² in µGal. Each row predicts
p(h₂) − p(h₁). The covariance of the differences is σ² D Dᵀ, where D
has −1 at the source level and +1 at the target. Estimate σ² from the
weighted residual sum of squares divided by the residual degrees of
freedom. The reported standard uncertainties are conditional on this model.

.. code-block:: python

   from gmeterpy.analysis import review_vertical_survey, vertical_closures
   from gmeterpy.io import read_vertical_ties

   for filename, station, datum in [
       ("sochi.csv", "Sochi", "mark"),
       ("makinen2010_table1.csv", "Aboa", "marker"),
   ]:
       rows = read_vertical_ties("examples/vgfit/" + filename)
       graph = vertical_closures(rows)
       # These two surveys close to floating-point roundoff in µGal.
       assert graph.closure_ugal.dropna().abs().le(1e-10).all()
       review = review_vertical_survey(
           rows, station=station, height_datum=datum,
           transfers=[(0.80, 1.20)], compare=True,
       )
       print(review.transfers, review.omissions, review.comparison)

Use this level model only for consistent differences derived from common
levels. For independently measured ties retain all rows and supply their
covariance in µGal² to ``fit_vertical_survey``. The review predicts all original
ties after withholding each set. For derived differences, the comparison
uses the floating offsets of equation (3-2). Within each connected group
of n levels, subtract the mean prediction error and sum the squared
centred errors. Divide the pooled sum by the total number of independent
contrasts (n − 1 per group) and take the square root. This validation
score is a diagnostic defined here. It is unchanged by choosing another
spanning tree. For Aboa the linear and quadratic scores are 4.688860
and 2.784356 µGal respectively.

The in-range score repeats the calculation using only levels covered by
each refit, estimating the offset again. In Sochi two held-out ties
require extrapolation, but their two upper levels still supply one
in-range contrast. For supplied tie covariance, the score is the ordinary
RMS of the individual tie errors. Neither score uses uncertainty weights
after fitting. An unsuccessful refit leaves both scores undefined.
