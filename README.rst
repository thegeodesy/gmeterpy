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
