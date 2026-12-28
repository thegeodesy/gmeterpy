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

.. code:: bash

   python -m pip install gmeterpy

For new model downloads with ``gmeterpy-data fetch``, install
``"gmeterpy[fetch]"``. Listing, checking and reusing existing archives
work offline with the base installation.

Units and uncertainty
---------------------

gMeterPy uses the Pint registry shared with thegeodesy. Use a physical
quantity for a value with units. For a measurement with uncertainty,
keep the same source when reusing it across observations.

>>> from gmeterpy import u
>>> from thegeodesy.metrology import Quantity
>>> offset = Quantity(2 * u.uGal, uncertainty=0.1, name="meter zero")
>>> round(float(offset.nominal.m_as(u.nm / u.s**2)), 6)
20.0
>>> float((offset - offset).uncertainty.std.m_as(u.uGal))
0.0

When migrating a script, replace the old units import with
``from gmeterpy import u``. Import measurements and source registries from
``thegeodesy.metrology`` and scientific constants from
``thegeodesy.conventions.constants``. The former gMeterPy modules and the
top-level ``Quantity`` name have been removed. Use ``q.units`` and
``q.magnitude`` on a physical quantity, or ``q.m_as(unit)`` to convert before
reading a numerical value. Use ``u.mmHg`` for millimetres of mercury.
Use ``thegeodesy.referencing.Epoch`` for model times. For example,
``Epoch.from_iso(["2025-01-01T00:00:00"], scale="utc")`` gives a UTC vector.
``Readings.time`` returns epochs in observation order.

Citation
--------

See ``CITATION.cff`` or cite the version you used on
`Zenodo <https://doi.org/10.5281/zenodo.24301038>`_.

License
-------

MIT License.
