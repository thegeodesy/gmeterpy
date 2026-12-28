"""Download and verify the original model archives used by gMeterPy."""

import os
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import platformdirs
from thegeodesy.data import DatasetFile, TransferError


@dataclass(frozen=True, kw_only=True)
class Dataset:
    """One release of a public dataset distributed by its provider.

    Attributes
    ----------
    title : str
        Product, edition and contents of the archive.
    file : thegeodesy.data.DatasetFile
        Versioned filename, provider edition and URL, byte count and
        SHA-256 digest of the unmodified archive.
    citation : str
        Source credit, licence and link to the provider or dataset record.
    """

    title: str
    file: DatasetFile
    citation: str


# Keep releases separate in the cache even when the software version changes.
# EOT20 file 85762 is the corrected release in the SEANOE catalogue.
DATASETS = MappingProxyType(
    {
        "eot20": Dataset(
            title="EOT20 v1.0.0 ocean and load tides",
            file=DatasetFile(
                id="eot20",
                edition="1.0.0",
                filename="EOT20-1.0.0.zip",
                url="https://www.seanoe.org/data/00683/79489/data/85762.zip",
                size=2_330_678_793,
                sha256="bced7af7eb7c34896d4fd04680a751cc9f5a4c7a3c03852997d9263d61e07018",
            ),
            citation="Hart-Davis et al. (2021), CC BY 4.0, https://doi.org/10.17882/79489",
        ),
        "dtu23": Dataset(
            title="DTU23 v1 global ocean tide model",
            file=DatasetFile(
                id="dtu23",
                edition="1",
                filename="DTU23_OceanTide.zip",
                url="https://ndownloader.figshare.com/files/41815905",
                size=454_665_008,
                sha256="d41e3febe175e297a775cc5e2eed9d1bdb28d9a9d12a1294cf4e3fcbaf220b06",
            ),
            citation="Andersen (2023), CC BY-NC 4.0, https://doi.org/10.11583/DTU.23828874.v1",
        ),
        "got5.5": Dataset(
            title="GOT5.5 ocean and load tides",
            file=DatasetFile(
                id="got5.5",
                edition="5.5",
                filename="GOT5.5.tar.gz",
                url="https://earth.gsfc.nasa.gov/sites/default/files/2024-07/GOT5.5.tar.gz",
                size=875_310_842,
                sha256="4377544bcf0a8a56d93bc44f06ed71767012b29ef0ff96c5dc1cab373f2cc64a",
            ),
            citation="R. D. Ray, NASA GSFC, https://earth.gsfc.nasa.gov/geo/data/ocean-tide-models",
        ),
        "re14": Dataset(
            title="RE14 long-period ocean and load tides",
            file=DatasetFile(
                id="re14",
                edition="RE14",
                filename="re14_longperiodtides.tar",
                url="https://earth.gsfc.nasa.gov/sites/default/files/2025-06/re14_longperiodtides.tar",
                size=65_069_568,
                sha256="1c2b9cb3a321d4074ad8dc6350f76865ebc1db8f86e86c183e17c415f0984227",
            ),
            citation="Ray and Erofeeva (2014), NASA GSFC, https://doi.org/10.1002/2013JB010830",
        ),
        "gshhg": Dataset(
            title="GSHHG 2.3.7 shoreline shapefiles",
            file=DatasetFile(
                id="gshhg",
                edition="2.3.7",
                filename="gshhg-shp-2.3.7.zip",
                url=(
                    "https://github.com/GenericMappingTools/gshhg-gmt/releases/download/"
                    "2.3.7/gshhg-shp-2.3.7.zip"
                ),
                size=149_157_845,
                sha256="8dbbe7e071e77e9e75f2d639239099ebca8d5c16d6a07df8169729d49f15cf41",
            ),
            citation="Wessel and Smith, LGPL-3.0-or-later, https://www.soest.hawaii.edu/pwessel/gshhg/",
        ),
        "scar-7.12": Dataset(
            title="SCAR ADD v7.12 high-resolution Antarctic coastline polygons",
            file=DatasetFile(
                id="scar-7.12",
                edition="7.12",
                filename="add_coastline_high_res_polygon_v7_12.shp.zip",
                url=(
                    "https://ramadda.data.bas.ac.uk/repository/entry/get/"
                    "add_coastline_high_res_polygon_v7_12.shp.zip?"
                    "entryid=synth%3A13c4d2f1-8903-4d7f-8977-592121975554%3A"
                    "L2FkZF9jb2FzdGxpbmVfaGlnaF9yZXNfcG9seWdvbl92N18xMi5zaHAuemlw"
                ),
                size=72_864_027,
                sha256="66d82fa69f86eb8dbe8b04f01505cb2129feafec608455459ee4ed19d1dc38d4",
            ),
            citation=(
                "Gerrish et al. (2026), CC BY 4.0, "
                "https://doi.org/10.5285/13c4d2f1-8903-4d7f-8977-592121975554"
            ),
        ),
        "scar-7.13": Dataset(
            title="SCAR ADD v7.13 high-resolution Antarctic coastline polygons",
            file=DatasetFile(
                id="scar-7.13",
                edition="7.13",
                filename="add_coastline_high_res_polygon_v7_13.shp.zip",
                url=(
                    "https://ramadda.data.bas.ac.uk/repository/entry/get/"
                    "add_coastline_high_res_polygon_v7_13.shp.zip?"
                    "entryid=synth%3A1c81cf24-576f-43df-be72-a5c7dbb51ffb%3A"
                    "L2FkZF9jb2FzdGxpbmVfaGlnaF9yZXNfcG9seWdvbl92N18xMy5zaHAuemlw"
                ),
                size=72_957_803,
                sha256="1e9103e9afaa012b0746eec487c0a473c70834bfc85220f89082e747658aaa66",
            ),
            citation=(
                "Gerrish et al. (2026), CC BY 4.0, "
                "https://doi.org/10.5285/1c81cf24-576f-43df-be72-a5c7dbb51ffb"
            ),
        ),
    }
)


def _dataset(name):
    if not isinstance(name, str) or name.lower() not in DATASETS:
        raise ValueError(f"Unknown dataset {name!r}. Choose from {', '.join(DATASETS)}")
    return DATASETS[name.lower()]


def _absolute(path):
    """Reject unresolved home directories before a download can start."""
    try:
        return Path(path).expanduser().absolute()
    except RuntimeError as exc:
        raise ValueError(f"Cannot expand the home directory in {path}") from exc


def _cache(cache_dir):
    if cache_dir is None:
        cache_dir = os.environ.get("GMETERPY_DATA") or platformdirs.user_cache_dir(
            "gmeterpy"
        )
    root = _absolute(cache_dir)
    for directory in (root, *root.parents):
        if directory.is_symlink() or directory.is_junction():
            directory.resolve(strict=True)
    return root


def _local(archive, path):
    # Field archives may live on a removable drive. Only read existing
    # link targets. A dangling link must never become a download location.
    archive.verify_path(path)
    return path


def check(name, path=None, *, cache_dir=None):
    """Verify a local provider archive and return its absolute path offline.

    Use this to check a previously downloaded archive before taking it
    into the field. No directory is created and no file is downloaded,
    moved or modified. The archive can have any local name.

    Parameters
    ----------
    name : str
        Case-insensitive key from `DATASETS`, such as ``"eot20"``.
    path : str or path-like, optional
        Existing archive to check in place. By default, use the registered
        filename in the cache. Supply either `path` or `cache_dir`.
    cache_dir : str or path-like, optional
        Cache directory. Defaults to the nonempty ``GMETERPY_DATA``
        environment variable or the platform cache for gMeterPy.

    Returns
    -------
    pathlib.Path
        Absolute path to the verified archive, ready for the model reader.

    Raises
    ------
    ValueError
        If the name is unknown, both locations are supplied, the path
        is invalid or the size or SHA-256 differs from the registered release.
    OSError
        If the file is missing or cannot be read.

    Notes
    -----
    The hash covers the complete original archive, including its metadata.
    A repacked archive, an extracted grid or an individual shapefile
    cannot be verified against this hash. The model readers can still
    accept their supported extracted inputs directly.

    Examples
    --------
    Check an existing copy of the SEANOE archive without copying it.

    >>> from gmeterpy.io.resources import check
    >>> archive = check("eot20", "85762.zip")  # doctest: +SKIP
    """
    dataset = _dataset(name)
    if path is not None and cache_dir is not None:
        raise ValueError("Supply either an archive path or a cache directory")

    archive = dataset.file
    if path is not None:
        return _local(archive, _absolute(path))

    root = _cache(cache_dir)
    cached = root / archive.filename
    if cached.is_symlink():
        return _local(archive, cached)
    return archive.verify(root)


def fetch(name, *, cache_dir=None, progress=False):
    """Download a registered model archive or reuse a verified cached copy.

    This is an explicit network operation on a cache miss. Pass the
    returned path to a model reader. Calculating harmonics and processing
    gravity observations never call this function.

    Parameters
    ----------
    name : str
        Case-insensitive key from `DATASETS`. Use ``"eot20"``, ``"got5.5"`` or
        ``"dtu23"`` for ocean heights, ``"re14"`` for long-period tides,
        ``"gshhg"`` for regional shorelines from 60° S northward,
        or ``"scar-7.12"`` or ``"scar-7.13"`` for Antarctic polygons.
    cache_dir : str or path-like, optional
        Directory for the original archive. Defaults to ``GMETERPY_DATA`` if
        set and nonempty, then to the platform cache for gMeterPy.
    progress : bool, optional
        Show download progress on standard error. Default is False.

    Returns
    -------
    pathlib.Path
        Absolute path to the original archive. No files are extracted.

    Raises
    ------
    ValueError
        If the name is unknown, the path is invalid, or cached bytes or
        the downloaded size differ. Existing files are left untouched.
    OSError
        If transfer or download verification fails, or the cache cannot
        publish the verified file using a hard link.
    ImportError
        If a download is needed and the gmeterpy[fetch] extra is absent.

    Notes
    -----
    The shared cache checks the byte count and SHA-256 of the archive on
    every call. On a miss it creates the cache directory as needed and
    verifies the temporary download before linking it into place. Use
    `check` to require a local file without attempting a download.

    Examples
    --------
    Inspect the size in bytes offline, then explicitly fetch a shoreline.

    >>> from gmeterpy.io.resources import DATASETS, fetch
    >>> DATASETS["gshhg"].file.size
    149157845
    >>> coast = fetch("gshhg")  # doctest: +SKIP
    """
    archive = _dataset(name).file
    root = _cache(cache_dir)
    cached = root / archive.filename
    if cached.is_symlink():
        return _local(archive, cached)

    if cached.exists():
        return archive.verify(root)
    try:
        return archive.fetch(root, progress=progress)
    except ImportError as exc:
        raise ImportError(
            "Install gmeterpy[fetch] to download missing archives"
        ) from exc
    except TransferError as exc:
        # Preserve the original transfer and integrity errors for CLI callers.
        if isinstance(exc.__cause__, (ValueError, OSError)):
            raise exc.__cause__ from None
        raise
