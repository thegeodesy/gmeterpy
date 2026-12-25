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

Examples and support
--------------------

The `examples <https://github.com/thegeodesy/gmeterpy/tree/main/examples>`_
follow the development version and may differ from the PyPI release.

Browse the `source code <https://github.com/thegeodesy/gmeterpy>`_ or
`report an issue <https://github.com/thegeodesy/gmeterpy/issues>`_.
When reporting a problem, include your gMeterPy version and a small example
that reproduces it.
