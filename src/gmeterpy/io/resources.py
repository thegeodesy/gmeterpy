"""Download and verify the original model archives used by gMeterPy."""

import os
import stat
from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MappingProxyType

import platformdirs
from thegeodesy.data import DatasetFile


@dataclass(frozen=True, kw_only=True)
class Dataset:
    """One release of a public dataset distributed by its provider.

    Attributes
    ----------
    title : str
        Product, edition and contents of the archive.
    filename : str
        Versioned name used in the local cache.
    url : str
        HTTPS download URL for this release.
    size_bytes : int
        Size of the unmodified archive in bytes, for planning disk usage.
    sha256 : str
        Lowercase hexadecimal SHA-256 of the entire archive. The model also
        checks its individual inputs when calculating station harmonics.
    citation : str
        Source credit, licence and link to the provider or dataset record.
    """

    title: str
    filename: str
    url: str
    size_bytes: int
    sha256: str
    citation: str


# Keep releases separate in the cache even when the software version changes.
# EOT20 file 85762 is the corrected release in the SEANOE catalogue.
DATASETS = MappingProxyType(
    {
        "eot20": Dataset(
            title="EOT20 v1.0.0 ocean and load tides",
            filename="EOT20-1.0.0.zip",
            url="https://www.seanoe.org/data/00683/79489/data/85762.zip",
            size_bytes=2_330_678_793,
            sha256="bced7af7eb7c34896d4fd04680a751cc9f5a4c7a3c03852997d9263d61e07018",
            citation="Hart-Davis et al. (2021), CC BY 4.0, https://doi.org/10.17882/79489",
        ),
        "dtu23": Dataset(
            title="DTU23 v1 global ocean tide model",
            filename="DTU23_OceanTide.zip",
            url="https://ndownloader.figshare.com/files/41815905",
            size_bytes=454_665_008,
            sha256="d41e3febe175e297a775cc5e2eed9d1bdb28d9a9d12a1294cf4e3fcbaf220b06",
            citation="Andersen (2023), CC BY-NC 4.0, https://doi.org/10.11583/DTU.23828874.v1",
        ),
        "got5.5": Dataset(
            title="GOT5.5 ocean and load tides",
            filename="GOT5.5.tar.gz",
            url="https://earth.gsfc.nasa.gov/sites/default/files/2024-07/GOT5.5.tar.gz",
            size_bytes=875_310_842,
            sha256="4377544bcf0a8a56d93bc44f06ed71767012b29ef0ff96c5dc1cab373f2cc64a",
            citation="R. D. Ray, NASA GSFC, https://earth.gsfc.nasa.gov/geo/data/ocean-tide-models",
        ),
        "re14": Dataset(
            title="RE14 long-period ocean and load tides",
            filename="re14_longperiodtides.tar",
            url="https://earth.gsfc.nasa.gov/sites/default/files/2025-06/re14_longperiodtides.tar",
            size_bytes=65_069_568,
            sha256="1c2b9cb3a321d4074ad8dc6350f76865ebc1db8f86e86c183e17c415f0984227",
            citation="Ray and Erofeeva (2014), NASA GSFC, https://doi.org/10.1002/2013JB010830",
        ),
        "gshhg": Dataset(
            title="GSHHG 2.3.7 shoreline shapefiles",
            filename="gshhg-shp-2.3.7.zip",
            url=(
                "https://github.com/GenericMappingTools/gshhg-gmt/releases/download/"
                "2.3.7/gshhg-shp-2.3.7.zip"
            ),
            size_bytes=149_157_845,
            sha256="8dbbe7e071e77e9e75f2d639239099ebca8d5c16d6a07df8169729d49f15cf41",
            citation="Wessel and Smith, LGPL-3.0-or-later, https://www.soest.hawaii.edu/pwessel/gshhg/",
        ),
        "scar-7.12": Dataset(
            title="SCAR ADD v7.12 high-resolution Antarctic coastline polygons",
            filename="add_coastline_high_res_polygon_v7_12.shp.zip",
            url=(
                "https://ramadda.data.bas.ac.uk/repository/entry/get/"
                "add_coastline_high_res_polygon_v7_12.shp.zip?"
                "entryid=synth%3A13c4d2f1-8903-4d7f-8977-592121975554%3A"
                "L2FkZF9jb2FzdGxpbmVfaGlnaF9yZXNfcG9seWdvbl92N18xMi5zaHAuemlw"
            ),
            size_bytes=72_864_027,
            sha256="66d82fa69f86eb8dbe8b04f01505cb2129feafec608455459ee4ed19d1dc38d4",
            citation=(
                "Gerrish et al. (2026), CC BY 4.0, "
                "https://doi.org/10.5285/13c4d2f1-8903-4d7f-8977-592121975554"
            ),
        ),
        "scar-7.13": Dataset(
            title="SCAR ADD v7.13 high-resolution Antarctic coastline polygons",
            filename="add_coastline_high_res_polygon_v7_13.shp.zip",
            url=(
                "https://ramadda.data.bas.ac.uk/repository/entry/get/"
                "add_coastline_high_res_polygon_v7_13.shp.zip?"
                "entryid=synth%3A1c81cf24-576f-43df-be72-a5c7dbb51ffb%3A"
                "L2FkZF9jb2FzdGxpbmVfaGlnaF9yZXNfcG9seWdvbl92N18xMy5zaHAuemlw"
            ),
            size_bytes=72_957_803,
            sha256="1e9103e9afaa012b0746eec487c0a473c70834bfc85220f89082e747658aaa66",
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
    """Resolve the same platform location as Pooch without importing it."""
    if cache_dir is None:
        cache_dir = os.environ.get("GMETERPY_DATA") or platformdirs.user_cache_dir(
            "gmeterpy"
        )
    return _absolute(cache_dir)


def _entry(name, dataset, filename):
    return DatasetFile(
        name.lower(),
        dataset.filename,
        filename,
        dataset.size_bytes,
        dataset.sha256,
        dataset.url,
    )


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
        is invalid or the SHA-256 differs from the registered release.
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

    if path is None:
        path = _cache(cache_dir) / dataset.filename
    else:
        path = _absolute(path)

    if not stat.S_ISREG(path.stat().st_mode):
        raise ValueError(f"Expected a regular archive file at {path}")
    # gMeterPy accepts existing links to archives on removable drives.
    # Validate their targets and return the original caller-visible path.
    target = path.resolve(strict=True)
    if target.name == dataset.filename:
        try:
            _entry(name, dataset, dataset.filename).verify(target.parent)
        except ValueError as exc:
            raise ValueError(
                f"Size or SHA-256 mismatch for {dataset.title} at {path}"
            ) from exc
    else:
        # External files may have local names forbidden in portable manifests.
        with target.open("rb") as stream:
            if (
                target.stat().st_size != dataset.size_bytes
                or file_digest(stream, "sha256").hexdigest() != dataset.sha256
            ):
                raise ValueError(
                    f"Size or SHA-256 mismatch for {dataset.title} at {path}"
                )
    return path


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
        New downloads require a filesystem supporting hard links.
    progress : bool, optional
        Show download progress on standard error. Default is False.

    Returns
    -------
    pathlib.Path
        Absolute path to the original archive. No files are extracted.

    Raises
    ------
    ValueError
        If the name is unknown, the path is invalid or an archive fails
        integrity checks. An existing mismatched file is left untouched.
    OSError
        If the provider cannot be reached or the cache cannot be used.
    ImportError
        If a download is needed and the gmeterpy[fetch] extra is absent.

    Notes
    -----
    The shared verifier checks archive size and SHA-256 on every cache hit.
    On a miss Pooch checks the download against the registered SHA-256
    before the shared verifier publishes the original bytes. Use
    `check` to require a local file without attempting a download.

    Examples
    --------
    Inspect the size in bytes offline, then explicitly fetch a shoreline.

    >>> from gmeterpy.io.resources import DATASETS, fetch
    >>> DATASETS["gshhg"].size_bytes
    149157845
    >>> coast = fetch("gshhg")  # doctest: +SKIP
    """
    dataset = _dataset(name)
    root = _cache(cache_dir)

    # Preserve broken links to temporarily unavailable field drives.
    cached = root / dataset.filename
    if cached.exists() or cached.is_symlink():
        return check(name, cached)

    try:
        import pooch
    except ImportError as exc:
        raise ImportError(
            "Install gmeterpy[fetch] to download missing archives"
        ) from exc
    # Check atomic publication support before requesting a large archive.
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as folder:
        probe = Path(folder) / "probe"
        probe.touch()
        try:
            os.link(probe, Path(folder) / "link")
        except OSError as exc:
            raise OSError(
                "Select a writable cache supporting hard links with --cache-dir"
            ) from exc

    downloader = pooch.HTTPDownloader(
        progressbar=progress, chunk_size=1024 * 1024, timeout=60
    )
    try:
        return _entry(name, dataset, dataset.filename).fetch(
            root, downloader=downloader
        )
    except OSError as exc:
        # Preserve the original transfer and integrity errors for CLI callers.
        if isinstance(exc.__cause__, (ValueError, OSError)):
            raise exc.__cause__ from None
        raise
