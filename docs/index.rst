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

Model data
----------

The development version includes ``gmeterpy-data``. Run
``gmeterpy-data list`` to see the supported releases, download sizes and
credits. Only ``fetch`` connects to the providers. For example, download
the EOT20 atlas and the GSHHG shoreline before going into the field.

.. code-block:: console

   $ gmeterpy-data fetch eot20 gshhg

Pooch checks each original ZIP against its registered SHA-256. Set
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
To verify an existing provider ZIP without copying it into the cache,
run ``gmeterpy-data check eot20 --file EOT20.zip``. The equivalent Python
functions are ``gmeterpy.data.fetch`` and ``gmeterpy.data.check``.

Examples and support
--------------------

The `examples <https://github.com/thegeodesy/gmeterpy/tree/main/examples>`_
follow the development version and may differ from the PyPI release.

Browse the `source code <https://github.com/thegeodesy/gmeterpy>`_ or
`report an issue <https://github.com/thegeodesy/gmeterpy/issues>`_.
When reporting a problem, include your gMeterPy version and a small example
that reproduces it.
