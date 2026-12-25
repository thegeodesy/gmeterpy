gMeterPy
========

gMeterPy is an open-source Python library for processing raw gravimeter
measurements from gravity surveys in geodesy and geophysics.

.. note::

   gMeterPy is in active development. Before version 1.0, the Python API
   and command-line tools may change between releases. We plan to publish
   the full user guide and API reference with the first stable release.

Installation
------------

Install the latest compatible release from PyPI::

   python -m pip install gmeterpy

To try the development version, use Python 3.12 or newer and Git::

   python -m pip install -U "git+https://github.com/thegeodesy/gmeterpy@main"

The development version requires `PyGTide 0.9.7
<https://pypi.org/project/pygtide/0.9.7/#files>`_. On CPython 3.15 and
other configurations without a matching wheel, install C and Fortran
compilers before running pip. On Ubuntu the packages are
``build-essential`` and ``gfortran``.

Python imports
--------------

Use ``gmeterpy.meters`` for instrument readers and processing,
``gmeterpy.core`` for observations and networks, and ``gmeterpy.io`` for
shared file formats. Physical models live in ``gmeterpy.models`` and
fitting, adjustment and statistics in ``gmeterpy.analysis``.

For example, fit a gravity profile to heights in metres and relative
gravity in µGal, then predict the change from 0.5 m to 1 m.

.. doctest::

   >>> import gmeterpy as gm
   >>> import numpy as np
   >>> import pandas as pd
   >>> data = pd.DataFrame({"level": [0.0, 0.5, 1.0], "g": [0.0, -150.0, -300.0]})
   >>> fit = gm.analysis.fit_gravity(data, deg=1)
   >>> profile = np.poly1d([fit.params["a"], 0.0])
   >>> change = gm.models.polynomial_vgg_correction(0.5, 1.0, profile)
   >>> round(float(change), 2)
   -150.0

Updating existing scripts
~~~~~~~~~~~~~~~~~~~~~~~~~

The development version removes ``gmeterpy.corrections`` and
``gmeterpy.stats``. Update imports using the table below. Both columns
omit the ``gmeterpy.`` prefix. Command names and options are unchanged.

.. list-table::
   :header-rows: 1

   * - Previous import
     - Current import
   * - ``stats.rms``, ``stats.interpolate`` and ``stats.tau_outlier_test``
     - ``analysis`` (same names)
   * - ``core.adjustment`` and ``core.dmatrices``
     - ``analysis.adjustment`` and ``analysis.dmatrices``
   * - ``core.gvalues.GravityValues``
     - ``core.GravityValues``
   * - ``corrections.atmosphere``
     - ``models.atmosphere``
   * - ``corrections.get_polar_motion``
     - ``models.get_polar_motion_auto``
   * - ``corrections.polar_motion_correction``
     - ``models.polar_motion_correction``
   * - ``corrections.tides.tamura``
     - ``models.tides.tamura``
   * - ``corrections.tides.prolet.prolet``
     - ``io.read_prolet``
   * - ``meters.tsoft.read_tsf``
     - ``io.read_tsf``
   * - ``corrections.fit_gravity`` and ``corrections.fit_floating_gravity``
     - ``analysis`` (same names)
   * - ``corrections.vgrad`` polynomial corrections
     - ``models.vgrad``
   * - ``corrections.generate_report``
     - ``cli.vgfit.generate_report``

The functions ``grubbs_outlier_test``, ``lstsqadj``, ``lstsqadj_free_datum``
and ``fit_gravity_differences`` have been removed without replacement.

Use ``gm.models.get_polar_motion_auto`` to retain Astropy's automatic
table selection. The separate ``gm.models.get_polar_motion`` lookup uses
final IERS B coordinates by default. GABL still accepts signed corrections
through ``GABLProject.set_correction``.

Model data
----------

The development version includes ``gmeterpy-data``. Run
``gmeterpy-data list`` to see the supported releases, download sizes and
credits. Only ``fetch`` connects to the providers. For example, download
the EOT20 atlas and the GSHHG shoreline before going into the field.

.. code-block:: console

   $ gmeterpy-data fetch eot20 gshhg

Pooch checks each original archive against its registered SHA-256. Set
``GMETERPY_DATA`` to choose a shared cache or use ``--cache-dir DIR`` for
one command. A mismatched file stays in place. Move it aside before
fetching a fresh copy.

Use ``check`` offline to print the verified paths. In a POSIX shell,
pass them directly to ``otl``.

.. code-block:: sh

   atlas=$(gmeterpy-data check eot20) &&
   coast=$(gmeterpy-data check gshhg) &&
   otl --model eot20 "$atlas" NY.blq --station NY \
       --lat 78.929567 --lon 11.865360 --height 43.791 --coastline "$coast"

For Antarctica, fetch ``scar-7.12`` or ``scar-7.13`` as the shoreline.
To verify an existing provider archive without copying it into the cache,
run ``gmeterpy-data check eot20 --file EOT20.zip``. The equivalent Python
functions are ``gmeterpy.data.fetch`` and ``gmeterpy.data.check``.

For all eleven standard BLQ constituents, combine the eight principal
waves from `NASA GOT5.5 <https://earth.gsfc.nasa.gov/geo/data/ocean-tide-models>`_
with Mm, Mf and Ssa from the separate RE14 archive.

.. code-block:: sh

   gmeterpy-data fetch got5.5 re14 &&
   atlas=$(gmeterpy-data check got5.5) &&
   long_period=$(gmeterpy-data check re14) &&
   otl --model got5.5 "$atlas" 110A.blq --long-period "$long_period" \
       --station 110A --lat 55.855 --lon 37.516 --height 153

The `DTU23 atlas <https://doi.org/10.11583/DTU.23828874.v1>`_ is available
under `CC BY-NC 4.0 <https://creativecommons.org/licenses/by-nc/4.0/>`_.
Even at inland stations, DTU23 can have water nodes within 85 km.
Use the regional coastline at 110A to resolve the nearby land mask.

.. code-block:: sh

   gmeterpy-data fetch dtu23 gshhg &&
   atlas=$(gmeterpy-data check dtu23) &&
   coast=$(gmeterpy-data check gshhg) &&
   otl --model dtu23 "$atlas" 110A-dtu23.blq --station 110A \
       --lat 55.855 --lon 37.516 --height 153 --coastline "$coast"

For all eleven constituents from one atlas, download the non-extrapolated
`FES2022b ocean heights <https://tds-odatis.aviso.altimetry.fr/thredds/catalog/dataset-auxiliary-fes-tide-model/fes2022b/ocean_tide_20241025/catalog.html>`_
with your AVISO account. Keep one file per wave in the same directory.
The required file names start with ``q1``, ``o1``, ``p1``, ``k1``, ``n2``,
``m2``, ``s2``, ``k2``, ``mm``, ``mf`` and ``ssa`` and end in ``_fes2022.nc.xz``
or ``_fes2022.nc``. The reader verifies the unpacked NetCDF files against
the 25 October 2024 release. Extrapolated heights and load tide grids
are incompatible. The calculation runs offline. For repeated station
calculations, unpack the files once and keep the XZ copies elsewhere.

.. code-block:: sh

   otl --model fes2022b ocean_tide_20241025 110A-fes.blq --station 110A \
       --lat 55.855 --lon 37.516 --height 153

Keep the `FES2022 dataset credit <https://doi.org/10.24400/527896/A01-2024.004>`_
and `AVISO licence <https://www.aviso.altimetry.fr/fileadmin/documents/data/License_Aviso.pdf>`_
in the BLQ file when sharing results. The file contains station gravity
harmonics calculated by gMeterPy from CNES ocean elevations.

The ``--long-period`` option adds RE14 to either GOT5.5 or DTU23.
EOT20 supplies its own Mm and Mf and leaves Ssa absent.
All models support the same regional and local shoreline options.
The BLQ file records the model and can be used offline with
``gabl --ocean-blq``.

Detailed local shorelines
~~~~~~~~~~~~~~~~~~~~~~~~~

If the regional map misses a harbour wall or a nearby island, use
``--local-integration full`` to recompute the attraction at sea level,
elastic loading and sensor-height increment inside a surveyed disk.
The following example uses EOT20 heights for every wave.

.. code-block:: sh

   otl --model eot20 EOT20.zip island.blq --station AWI \
       --lat 54.17790 --lon 7.89176 --height 2.31 --coastline gshhg.zip \
       --local-integration full --local-shoreline land.geojson \
       --local-radius 2224 --diagnostics island.csv

Supply WGS84 GeoJSON **land** polygons in longitude, latitude order.
Include all land, isolated lakes and other areas without ocean tides.
The station must lie inside land on both maps. Omitted areas and holes
count as water. Choose a positive radius in metres, at most 40,000,
within the survey coverage. The regional mesh continues outside the disk.

If a gauge represents the whole disk, add ``--tide-gauge hourly.csv``.
Use the header ``time_utc,water_level_m`` with at least a year of screened
UTC levels, or ``constituent,amplitude_m,greenwich_lag_deg`` with harmonic
constants. In full mode each supplied Q1, O1, P1, K1, N2, M2, S2 or K2
height is uniform over the local water. The remaining waves, including
any Mm, Mf and Ssa, use the nearest supported heights on their own grids.
The ``eot20_harmonics`` docstring describes the gauge fit, phase convention
and limits of the fixed shoreline assumption.

In Python, set ``local_integration="full"`` and pass ``coastline``,
``local_shoreline`` and ``local_radius_m``. The ``tide_gauge`` argument is
optional in this mode. The default ``height`` mode keeps the existing
calculation. With local inputs it requires a gauge and replaces only
the height increment of the supplied waves. Without local inputs the
inland or regional calculation is unchanged.

Compare the complex harmonics with a regional run before adopting the
local solution. The detailed map changes which areas carry water. Atlas
heights can still come from distant nodes or across a land barrier,
particularly for long-period tides. Narrow channels may fall between
samples. A finer shoreline alone does not ensure a more accurate result.

Ocean mass conservation
~~~~~~~~~~~~~~~~~~~~~~~

By default, ``otl`` uses the published ocean heights (``--mass-policy native``).
To assume a closed ocean of constant density, select ``wet`` when preparing
the station coefficients.

.. code-block:: sh

   otl --model eot20 EOT20.zip 110A-wet.blq --station 110A \
       --lat 55.855 --lon 37.516 --height 153 --mass-policy wet

In Python, pass ``mass_policy="wet"`` to any of the four atlas functions.
For each constituent, gMeterPy subtracts the area-weighted mean of the
complex heights from every wet cell. The real and imaginary parts of
the adjusted heights each integrate to zero over that wave's original
ocean mask. Each RE14 wave uses its own grid. This assumption can remove
a real mass signal if water enters or leaves the ocean.

Both spatial convolution and spherical harmonic integration use the
adjusted heights. The same mean is removed from regional and local atlas samples.
Local gauge heights are preserved. Changing the coastline or replacing
loads with gauge data can change the integrated mass after this step.

The ``Water mass policy:`` comment in a gravity BLQ file records the
choice. GABL reports it and uses the supplied coefficients directly.
Files without this comment have policy ``unspecified``. To change the
policy, recalculate the station coefficients from the atlas.

Inspecting the integration
~~~~~~~~~~~~~~~~~~~~~~~~~~

To see how each wave contributes to gravity, add ``--diagnostics`` when
preparing the station. Choose new paths for both files. The optional
CSV keeps the integration details separate from the standard BLQ file.

.. code-block:: sh

   otl --model eot20 EOT20.zip 110A-diagnostics.blq --station 110A \
       --lat 55.855 --lon 37.516 --height 153 --mass-policy wet \
       --diagnostics 110A-diagnostics.csv

In Python, pass ``diagnostics=True`` to any atlas function. The records
follow the station's constituent order. For example, check how closely
the separate terms reconstruct the M2 coefficient.

.. code-block:: python

   from gmeterpy.models.ocean_loading import eot20_harmonics

   site = eot20_harmonics(
       "EOT20.zip", point="110A", latitude_deg=55.855, longitude_deg=37.516,
       height_above_sea_m=153, mass_policy="wet", diagnostics=True,
   )
   i = site.constituents.index("M2")
   m2 = site.diagnostics[i]
   print(m2.mass_residual_cm, m2.max_extrapolation_km)
   print(abs(m2.gravity_uGal - site.coefficients_uGal[i]))

The CSV splits complex values into ``_real`` and ``_imag`` columns.
The convention is amplitude times exp(−i g), with Greenwich lag g.
For each part, add ``surface_attraction_uGal``, ``elastic_uGal`` and
``height_increment_uGal``. Then subtract ``removed_inner_height_uGal``
and add ``local_attraction_uGal``. The result should agree with the
CSV's ``gravity_uGal`` to roundoff. This is the downward gravity
effect in µGal. BLQ stores upward gravity in nm/s².

In full mode the first three terms already include the surveyed disk.
The two height-only substitution terms are zero. The CSV also gives
``local_source`` (``atlas`` or ``gauge``) and the three contributions
``local_surface_attraction_uGal``, ``local_elastic_uGal`` and
``local_height_increment_uGal`` for the disk alone. Adding these again
would double count the local water. ``max_local_extrapolation_km`` is the
largest sample-to-atlas distance inside the disk. It is blank for gauge
waves.

``wet_fraction`` is the fraction of the sphere covered by the wave's
source ocean. Multiply it by the difference between ``wet_mean_cm`` and
``applied_mean_cm`` to check ``mass_residual_cm``, the remaining volume
per unit area of the whole sphere. The residual is evaluated from
latitude sums before shoreline or gauge changes. With native heights it
can be nonzero. The maximum sampling distance covers both regional and
local atlas samples. It is blank without a regional mesh and zero when
neither mesh needs atlas heights.

Diagnostics require extra work during preparation. GABL needs only
the BLQ file. Reading it back cannot recover the separate contributions.

Spherical harmonic loading
~~~~~~~~~~~~~~~~~~~~~~~~~~

By default, ``otl`` integrates ocean heights by spatial convolution.
To calculate the global sea-level response as a finite spherical
harmonic sum, specify the maximum degree and order. For example, use
the same EOT20 archive and station geometry for both calculations.

.. code-block:: sh

   otl --model eot20 EOT20.zip 110A-spatial.blq --station 110A \
       --lat 55.855 --lon 37.516 --height 153
   otl --model eot20 EOT20.zip 110A-sh.blq --station 110A \
       --lat 55.855 --lon 37.516 --height 153 --spherical-harmonics 1120

In Python, pass ``spherical_harmonic_degree=1120`` to the atlas function.
The BLQ header records the method and degree. The same option works
with all four atlases. The upper limit is 1,439 for EOT20 and GOT5.5,
2,879 for DTU23 and 5,399 for FES2022b. Adding RE14 limits the entire
calculation to degree 1,079.

The sum retains degree zero and degree one and stops at the specified
degree without tapering. The `sea-level response <https://doi.org/10.1007/s00190-022-01609-w>`_
uses the same Wang PREM load Love numbers as the default calculation.
The sensor-height adjustment and the regional and local integrations
stay in physical space.

The grid limits describe sampling. A sharp cutoff can produce ringing
near coastlines. Compare the complex station coefficients at several
degrees and check them against spatial convolution before selecting a
cutoff for a survey.

Using PROLET tide files in GABL
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Existing projects using PROLET BODY need a loading declaration.**
The BODY column can include ocean loading through the tidal group
factors. A separate Ocean column may describe the same loading with
different constituents. Check how the prediction was made. Subtracting
Ocean from BODY cannot reliably recover a solid Earth tide.

Choose ``--prolet-ocean`` on the command line or ``prolet_ocean`` in
``[ProjectParams]``. GABL stops before fitting drops if the choice
is missing or conflicts with a BLQ file.

.. list-table::
   :header-rows: 1

   * - Setting
     - When to use it
     - Corrections applied
   * - ``embedded``
     - BODY includes loading
     - BODY alone
   * - ``separate``
     - BODY excludes loading
     - BODY plus Ocean, or BODY plus BLQ if specified
   * - ``replay``
     - Reproduce the previous GABL calculation
     - BODY plus Ocean from the same file, even if they overlap

For example, when the producer confirms that BODY excludes loading,
replace the tabulated Ocean column with a station prediction.

.. code-block:: sh

   gabl DATA --tide tide.dat --prolet-ocean separate --ocean-blq site.blq

For a historical replay of ``gabl DATA --tide tide.dat``, append
``--prolet-ocean replay``. This reads the two individual columns,
ignores the combined column and warns that loading may be counted twice.
If the contents of BODY are uncertain, use an independent solid Earth
prediction for a new reduction. With ``--tide-model pygtide``, omit
``--prolet-ocean`` and choose either ``--tide`` for the Ocean column
or ``--ocean-blq`` for a station prediction.

In Python, declare the loading content when reading BODY and register
the original series with ``set_correction``. This example assumes the
producer confirms that BODY includes loading.

.. code-block:: python

   from gmeterpy.io import read_prolet
   from gmeterpy.meters.gabl import GABLProject

   project = GABLProject.load("DATA")
   project.proc_drops()
   body = read_prolet("tide.dat", which="solid", ocean_loading="embedded")
   project.set_correction("c_tide", body)

GABL rejects a separate ``c_ocean`` with embedded or undeclared BODY
and with the combined ``read_prolet("tide.dat")`` series. For replay, register
``read_prolet("tide.dat", "solid", ocean_loading="replay")`` as ``c_tide`` and
``read_prolet("tide.dat", "ocean")`` as ``c_ocean``. Both series must come from
the same file and remain unedited. The PROLET samples must cover every
UTC drop time, including rejected drops. A drop can fall exactly on the
first or last sample. GABL checks coverage again on refresh.

To compare reductions with and without a term, keep its column and
reactivate it by name. GABL retains the original samples and BODY
declaration in memory and checks that the column still matches them.

.. code-block:: python

   project.del_correction("c_tide", drop=False)
   project.set_correction("c_tide", "c_tide")

If the column has changed, register the original series again. Passing
the interpolated quantity back to ``set_correction`` cannot recover the
sample grid. Repeat screening and calculate new means after changing
the corrections.

Register a precomputed ocean loading quantity only as ``c_ocean``.
GABL reports it as ``supplied`` because it cannot verify the prediction
epochs. Register ``gmeterpy.meters.gabl.corrections.ocean_loading``
directly for automatic station checks, prediction at the current drop
times and full model provenance. For plain numbers or arrays stripped
of metadata, the caller must identify which effects are already included.

Each occupation must refer to one station. GABL checks the station
name, identifier, latitude, longitude and recorded elevation across
sessions before fitting any drops. Explicit station overrides apply
before this check. The BLQ station label can differ from the session
label. GABL checks the BLQ coordinates and elevation separately.

Tidal admittance prediction
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use the same station BLQ file to compare predictions at the UTC drop
times. The degree chosen in ``otl`` controls spatial integration.
The ``gabl`` option ``--ocean-admittance`` controls which frequencies
contribute to the time series.

.. code-block:: sh

   gabl DATA --tide-model pygtide --polar-model iers --ellipsoidal-height 280 \
       --ocean-blq site.blq

Choose the WGS84 ellipsoidal height of the actual observation point.
Keep the sensor height above the water reference in the BLQ file.

**GABL now defaults to automatic interpolation.** The command above
and the GABL Python correction use the waves present at the selected
station. The eight principal waves are Q1, O1, P1, K1, N2, M2, S2 and K2.

.. list-table::
   :header-rows: 1

   * - Supplied waves
     - Mode selected by ``auto``
     - Lines predicted
   * - All eight plus at least one of Mm, Mf or Ssa
     - ``full``
     - 342
   * - All eight without long periods
     - ``short``
     - 263
   * - Any principal wave missing
     - ``off``
     - Supplied waves only

This can change drop rejection and final gravity. To reproduce an earlier
GABL calculation with supplied waves only, use ``--ocean-admittance off``
or ``ocean_admittance = off`` in ``[ProjectParams]``. Explicit requests for
interpolation fail if the required waves are absent. PROLET Ocean values
are already tabulated and do not use this selection.

* ``off`` uses the supplied constituents with FES nodal modulation.
* ``short`` uses Q1, O1, P1, K1, N2, M2, S2 and K2 to predict 263 lines.
  Supplied Mm, Mf and Ssa retain their FES modulation.
* ``full`` also expands the long periods to 79 lines, for 342 in total.
  Supply at least one of Mm, Mf or Ssa. With only the eight principal
  waves, use ``short``.

The standalone Python predictor keeps its supplied-wave default.
Pass ``admittance="auto"`` to apply the GABL convention.

.. code-block:: python

   from astropy.time import Time
   from gmeterpy.io import read_blq
   from gmeterpy.models.ocean_loading import ocean_loading

   station = read_blq("site.blq").gravity_harmonics()
   times = Time(["2020-06-01T12:00:00", "2020-06-02T00:00:00"], scale="utc")
   supplied = ocean_loading(times, station)
   automatic = ocean_loading(times, station, admittance="auto")
   print(automatic.info.meta["admittance"])
   print(automatic - supplied)  # Change in the additive correction in µGal

The calculation interpolates complex gravity admittance separately
in each band (see `Wziontek et al., §3.3 <https://doi.org/10.1007/s00190-020-01438-9>`_).
It uses the degree-two `HW95 potential <https://doi.org/10.1029/95GL03324>`_
from `pyTMD <https://pypi.org/project/pyTMD/3.1.0/>`_ (T. C. Sutterley
and contributors, `CC BY 4.0 <https://creativecommons.org/licenses/by/4.0/>`_).
The expanded bands include nodal satellites and receive no further nodal
modulation. Each supplied constituent enters the prediction once.

Outside the supplied frequency range the nearest admittance is held
constant. With Mm and Mf alone, the semiannual, annual and 18.6-year
lines all inherit the Mm admittance. The two predictions above show
the sensitivity to that assumption. A BLQ phase of 720° marks an absent
wave. Only ``full`` mode can infer missing long periods. Both expansion
modes require all eight principal waves. A zero amplitude with a valid
phase fixes the response at zero.

Ocean loading in GABL reports
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Keep ``ocean_loading.json`` with the text tables from each occupation.
Both ``gabl`` and ``GABLProject.report()`` write it automatically. A new
run replaces the report even when no ocean correction is applied.
The ``reports_sha256`` digests identify the exact tables from that run.
For example, check that the final gravity belongs to the same occupation.

.. code-block:: python

   import json
   from hashlib import sha256
   from pathlib import Path

   data = Path("DATA")
   report = json.loads((data / "ocean_loading.json").read_text(encoding="utf-8"))
   digest = sha256((data / "final.txt").read_bytes()).hexdigest()
   assert digest == report["reports_sha256"]["final.txt"]
   print(report["source"], report["first_drop_utc"], report["last_drop_utc"])

For ``blq`` and in-memory ``harmonics``, the report includes station
coordinates, heights, atlas, integration method, mass policy, supplied
waves, line count and whether Ssa was inferred. ``requested_admittance``
records the setting, including ``auto``. The ``admittance`` field records
the mode actually used (``off``, ``short`` or ``full``). Each entry
of ``coefficients_uGal`` gives the real and imaginary parts of the
downward gravity effect in ``constituents`` order. The signed correction
in ``drops.txt`` is added once before rejection.

The BLQ digest in ``source_sha256`` covers the file as read.
``declared_sha256`` lists any preparation hashes reported by the BLQ
producer. GABL does not reopen those inputs. ``inputs_sha256`` identifies
the tables used for prediction. Compare ``earth_orientation_policy``
with ``earth_orientation.status`` to see whether a run allowing rapid
data used final values throughout.

A ``prolet`` source identifies the file digest and component. For BODY,
``body_tide.ocean_loading`` records the declaration or ``unknown`` for an
undeclared Python series. An ``omitted`` source means that no separate
``c_ocean`` term entered the reduction. Loading may still be embedded in
BODY. GABL labels edited PROLET samples and other manually supplied
values as ``supplied``.

GABL drop screening and averaging
----------------------------------

Each session directory needs a unique name after spaces are replaced
by underscores. In ``seance.ini``, use one cardinal direction for
``SeanceName``. For example, ``S``, ``South`` and ``Юг`` all mean south.
Numbered labels such as ``North_2`` are valid. A nested session owns
the files below its own header. Series numbers may restart in another
session and drop numbers may restart in another series. Two drops may
share a UTC epoch.

The default ``--reject-by series --sigma 3`` screens corrected gravity
within each series. GABL rejects nonfinite values before computing the
clipping limits. Manually excluded finite values still affect those
limits and stay excluded. In Python, set ``accepted=False`` on excluded
rows to keep them in the report.

By default, ``--mean-by series`` gives each contributing series an
inverse-variance weight within its azimuth. A single accepted drop
cannot provide a sample standard error. Review the exclusions before
choosing to pool the drops with ``--mean-by seance`` or ``--mean-by azimuth``.
Pooling changes the weights and can change final gravity. The screening
groups stay the same unless you also change ``--reject-by``.

Compare the counts in ``final.txt`` with ``drops.txt``. A fully rejected
series contributes only to the rejection count. The ``set`` column counts
groups that contributed to gravity. Opposite azimuths receive equal
weight, then the available directions receive equal weight. With only
one side of a pair, that azimuth represents the direction. The CLI and
``azimuths.txt`` identify incomplete pairs. Welch's test compares the two
directions only when both contribute.

Examples and support
--------------------

Run the `GABL ocean loading example
<https://github.com/thegeodesy/gmeterpy/tree/main/examples/gabl>`_
from the repository root after installing the checkout.

.. code-block:: sh

   python examples/gabl/ocean_loading.py --output gabl-demo

The example processes 80 synthetic drops with and without ocean loading
and compares the two final gravity reports. It uses the supplied EOT20
station file offline. Pass ``--eot20 EOT20.zip`` to calculate the station
harmonics from the original archive and save the integration diagnostics.
Use a new output directory for each run.

The `examples <https://github.com/thegeodesy/gmeterpy/tree/main/examples>`_
follow the development version and may differ from the PyPI release.

Browse the `source code <https://github.com/thegeodesy/gmeterpy>`_ or
`report an issue <https://github.com/thegeodesy/gmeterpy/issues>`_.
When reporting a problem, include your gMeterPy version and a small example
that reproduces it.
