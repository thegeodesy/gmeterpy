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
All models support the same regional coastlines and local gauge options.
The BLQ file records the model and can be used offline with
``gabl --ocean-blq``.

Examples and support
--------------------

The `examples <https://github.com/thegeodesy/gmeterpy/tree/main/examples>`_
follow the development version and may differ from the PyPI release.

Browse the `source code <https://github.com/thegeodesy/gmeterpy>`_ or
`report an issue <https://github.com/thegeodesy/gmeterpy/issues>`_.
When reporting a problem, include your gMeterPy version and a small example
that reproduces it.
