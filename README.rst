========
gMeterPy
========

.. image:: https://img.shields.io/pypi/v/gmeterpy
   :target: https://pypi.org/project/gmeterpy/
   :alt: PyPI version

.. image:: https://img.shields.io/pypi/pyversions/gmeterpy
   :target: https://pypi.org/project/gmeterpy/
   :alt: Python versions

.. image:: https://img.shields.io/github/actions/workflow/status/thegeodesy/gmeterpy/ci.yml?branch=main
   :target: https://github.com/thegeodesy/gmeterpy/actions
   :alt: CI

.. image:: https://codecov.io/gh/thegeodesy/gmeterpy/branch/main/graph/badge.svg
   :target: https://app.codecov.io/gh/thegeodesy/gmeterpy/tree/main
   :alt: Test coverage

.. image:: https://app.readthedocs.org/projects/gmeterpy/badge/?version=latest
   :target: https://gmeterpy.thegeodesy.com
   :alt: Documentation status

.. image:: https://img.shields.io/github/license/thegeodesy/gmeterpy
   :target: https://github.com/thegeodesy/gmeterpy/blob/main/LICENSE.txt
   :alt: License

.. image:: https://zenodo.org/badge/DOI/10.5281/zenodo.24301038.svg
   :target: https://doi.org/10.5281/zenodo.24301038
   :alt: DOI

Overview
--------

*gMeterPy* is a free and open-source Python library for processing measurement
data from gravimeters used in gravity field surveys across geodesy, geophysics
and other Earth and planetary sciences.

Its goal is to process **raw** measurements from the ground up, with as much
detail as possible, and to support all types of gravimeters,
corrections, common file formats and processing procedures.

The project is under **active development**.
APIs may change between minor versions.

Installation
------------

Install from PyPI:

.. code:: bash

   python -m pip install gmeterpy

Install the development version (Python 3.12 or newer):

.. code:: bash

   python -m pip install -U "git+https://github.com/thegeodesy/gmeterpy@main"

The development version requires `PyGTide 0.9.7
<https://pypi.org/project/pygtide/0.9.7/#files>`_. If there is no wheel for
your platform and Python version, including CPython 3.15, install C and
Fortran compilers before running pip. On Ubuntu, install the
``build-essential`` and ``gfortran`` packages.

Solid Earth tides
-----------------

Calculate the correction at UTC observation times using WGS84 geodetic
latitude, east longitude and ellipsoidal height.

.. code:: python

   from astropy import units as u
   from astropy.time import Time
   from gmeterpy.models.tides import solid_earth_tide

   epochs = Time(["2020-06-01T00:00:00", "2020-06-01T06:00:00"], scale="utc")
   correction = solid_earth_tide(
       time=epochs, latitude=45 * u.deg, longitude=12 * u.deg, height=100 * u.m
   )
   print(correction.round(3))  # [-76.647  11.821] uGal

Add the returned values to observations that have no solid Earth tide
correction yet. The zero-tide result retains permanent deformation and
excludes ocean loading, pole tide and length-of-day effects. Calling the
function leaves existing reductions unchanged.

Predictions use the KSM03 catalogue with a grouped DDW99 response. The
calculation reads final UT1 values offline from Astropy's installed IERS B
series. Use UTC dates from 1 January 1972 through the day before the last
midnight in that series. PyGTide cannot represent a leap-second instant.

Inspect ``correction.info.meta["earth_orientation"]`` for the release and
coverage. The metadata also record input checksums and wave groups. To get
newer final data, update ``astropy-iers-data``. The first calculation starts
a reusable worker and creates temporary files without changing the installed
PyGTide package.

Polar motion
------------

Use the same final IERS B series to obtain pole coordinates. Apply the
polar motion correction separately if the observations still contain it.
The latitude in this formula is **geocentric**. For the station above,
45° geodetic latitude at 100 m corresponds to about 44.80758° geocentric.

.. code:: python

   from gmeterpy.models.polar_motion import get_polar_motion, polar_motion_correction

   xp, yp = get_polar_motion(epochs)
   pole = polar_motion_correction(xp, yp, lat=44.80758 * u.deg, lon=12 * u.deg)
   print(pole.round(3))  # [-0.38  -0.386] uGal

The model reads final coordinates offline. The existing
``gmeterpy.corrections.get_polar_motion`` entry point used by the GABL
command retains Astropy's automatic lookup and warns about non-final data.

Documentation
-------------

https://gmeterpy.thegeodesy.com

Citation
--------

If you use gMeterPy in academic work, please cite it.

Citation metadata is available in ``CITATION.cff``.

The `concept DOI <https://doi.org/10.5281/zenodo.24301038>`_ represents all
releases. To cite the exact software used in your work, use the version-specific
DOI from the corresponding Zenodo record.

License
-------

MIT License.
