Ocean tide loading in a GABL occupation
=======================================

How much does ocean loading change the final gravity when individual
drops receive corrections of opposite signs? This example processes the
same 80 synthetic drops twice. Both reductions use PyGTide for the solid
Earth tide, IERS polar motion and final IERS B data. Only one applies
ocean tide loading.

Run offline
-----------

From the repository root, install the checkout in a Python 3.12 or newer
environment. After installation the example runs offline with the supplied
``DEMO.blq`` gravity harmonics.

.. code-block:: sh

   python -m pip install -e .
   python examples/gabl/ocean_loading.py --output gabl-demo

Choose a new output directory. Omit ``--output`` to create a fresh temporary
directory and print its path. The script writes two sessions of binary
drops, copies them before processing and checks the SHA-256 digests of
the BLQ input and output tables. The message about omitted loading is
expected in the control run.

The example produces the following summary, with gravity rounded to
0.01 µGal. The last digits can vary with the installed data and software.

.. code-block:: text

   DEMO | EOT20 v1.0.0 | full admittance (342 lines)
   Ocean correction from -1.04 to +1.00 µGal
   With loading     980999908.46 µGal  (79 accepted, 1 rejected)
   Without loading  980999908.50 µGal  (79 accepted, 1 rejected)
   Change in reported gravity -0.04 µGal

Process the drops in Python
---------------------------

After running the example, use the same inputs to inspect the unrounded
results. From the repository root, run the following Python code.

.. code-block:: python

   from gmeterpy.meters.gabl import process_project

   project = process_project(
       "gabl-demo/with_loading",
       tide_model="pygtide",
       polar_model="iers",
       ellipsoidal_height=295,
       ocean_blq="gabl-demo/DEMO.blq",
       ocean_recorded_elevation=250,
   )
   final = project.occupation.final.iloc[0]
   print(f"{final.g_result:.2f} µGal, standard error {final.err:.2f} µGal")
   print(project.group_means[["g_result", "accepted", "rejected"]])

The procedure leaves the existing reports untouched. Inspect
``project.data`` for the UTC drop table, including rejected drops. Pass
``notify=print`` for correction and direction messages. The lower-level
``process_occupation`` function accepts previously computed group means.

Reproduce earlier light-time corrections
----------------------------------------

GABL records elapsed times at fixed distance increments. Ordinary
least-squares fits now use the equal-distance (ESD) approximation for
``c_dop``, the signed correction for the finite speed of light. It assumes
a beam splitter below the falling reflector. The correction uses the
velocity and duration of the retained part of each trajectory.

For the earlier equal-time (EST) approximation, pass
``light_sampling="est"`` to ``process_project`` or ``project.proc_drops``,
use ``--light-sampling est`` with ``gabl``, or set ``light_sampling = est``
under ``[ProjectParams]``. This restores the example's previous result of
980999909.30 µGal with loading. Check the selected method with
``project.quantity("c_dop").info.meta["schema"]``.

Both formulas assume equally weighted observations. Robust fits retain
EST by default. The ESD formula approximates a dense set of crossings
and can lose accuracy when very few remain after trimming.

Robust drop fits
----------------

With ``drop_model="RLM"``, each fit now checks how far the next reweighted
trajectory would move at the observed crossings. Earlier fits could stop
while gravity was still changing. Reprocessing can change both robust
gravity estimates and which drops pass screening. Selecting EST controls
only the light-time correction. To reproduce an older robust reduction,
use the original software version.

Inspect ``fit.stats_results.fit_history`` for a drop from
``project.get_drops(accepted=False)``. The final ``relative_step`` must
be at most 1e-8 residual scales. If a fit reaches 500 iterations without
converging, processing stops and identifies the drop.

Read the results
----------------

Compare ``with_loading/`` and ``without_loading/`` under ``gabl-demo/``.

* In ``drops.txt``, ``c_ocean`` is the signed correction in µGal added to
  downward-positive gravity before screening. The first drop at 12:00 UTC
  receives +1.00 µGal. The last at 16:13:10 UTC receives −1.04 µGal.
  Both runs reject the same deliberately disturbed drop.
* In ``set.txt``, the two north series have positive loading corrections
  and the two south series have negative ones. The change of sign follows
  the observation times. GABL weights the series within each azimuth
  and gives the opposing azimuths equal weight. The corrections largely
  cancel in ``final.txt``. The script subtracts the two rounded final values.
* In ``ocean_loading.json``, the loaded run records ``source = blq`` and
  ``requested_admittance = auto``. The eight principal waves plus Mm and Mf
  select ``full`` interpolation with 342 lines, including an inferred Ssa.
  The control records ``source = omitted``. Selecting
  ``--ocean-admittance off`` would still apply the ten supplied waves.

The station and trajectories are illustrative. The difference above
measures the effect of this processing choice on these drops. It gives
no estimate of the ocean model's accuracy.

Rebuild the station file from EOT20
-----------------------------------

This optional run starts with the original 2.33 GB EOT20 archive. With
an existing download, pass its path directly to ``--eot20``. Otherwise,
use the following commands in a POSIX shell.

.. code-block:: sh

   gmeterpy-data fetch eot20
   python examples/gabl/ocean_loading.py --output gabl-atlas \
       --eot20 "$(gmeterpy-data check eot20)"

The script verifies the archive, runs ``otl`` and uses the new BLQ for
the same two reductions. Inspect ``integration.csv`` for each wave's
attraction, deformation and sensor-height contribution. The calculator
uses spatial convolution with Wang PREM and the native water mass policy.
The BLQ stores upward gravity amplitudes in nm/s² and Greenwich phase
lags in degrees. GABL handles the sign and unit conversion.

Use the workflow with field data
--------------------------------

These are the corresponding commands for the example geometry. For
another station, substitute its coordinates and heights, choose a new
BLQ filename and point ``gabl`` at a working copy of the observation
directory. GABL replaces previous reports there.

.. code-block:: sh

   otl --model eot20 EOT20.zip station.blq --station DEMO \
       --lat 48 --lon 15 --height 249.7
   gabl DATA --tide-model pygtide --polar-model iers \
       --ellipsoidal-height 295 --ocean-blq station.blq \
       --ocean-recorded-elevation 250

* ``249.7`` m is the sensor height above the water reference for loading.
* ``295`` m is the WGS84 ellipsoidal height for PyGTide and polar motion.
* ``250`` m is the rounded elevation in ``seance.ini``. GABL checks it
  against ``--ocean-recorded-elevation`` and keeps it for pressure correction.
  Omit this option if the recorded elevation equals the BLQ height.

The demonstration uses UTC clocks. For a different clock, pass
``--timezone`` as instrument time minus UTC in hours. Prepare a new BLQ
if the station geometry changes. Coastal stations may need shoreline
data. If using PROLET BODY instead of PyGTide, confirm that it excludes
loading before combining it with BLQ using ``--prolet-ocean separate``.

Data credit
-----------

The station file contains ten gravity harmonics calculated by gMeterPy
from the `EOT20 v1.0.0 ocean heights <https://doi.org/10.17882/79489>`_
by M. Hart-Davis, G. Piccioni, D. Dettmering, C. Schwatke, M. Passaro
and F. Seitz (2021), SEANOE, `CC BY 4.0
<https://creativecommons.org/licenses/by/4.0/>`_. The
`model description <https://doi.org/10.5194/essd-13-3869-2021>`_
explains the underlying altimetry. All GABL observations are synthetic.
