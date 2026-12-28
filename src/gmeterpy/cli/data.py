"""Manage the model archives used by gMeterPy."""

import argparse
import sys
from pathlib import Path

from gmeterpy.io import resources


def main(argv=None):
    """List, download or verify model archives for offline use.

    Parameters
    ----------
    argv : sequence of str, optional
        Arguments after ``gmeterpy-data``. By default, read the process
        command line. Use ``list`` for releases, download sizes and credits.
        Install ``gmeterpy[fetch]`` for downloads. Use ``fetch NAME ...`` to download missing archives and ``check NAME ...``
        for offline verification. Both accept ``--cache-dir DIR``, overriding
        ``GMETERPY_DATA`` and the platform cache. To verify one archive in place,
        use ``check NAME --file PATH`` instead of selecting a cache.

    Returns
    -------
    None
        Print the catalogue or one absolute path per verified archive to
        standard output, in argument order. Only ``fetch`` can access the
        network. It stores the original archive and reports progress on an
        interactive standard error stream. A failure stops the batch and
        leaves any previously verified files in place.

    Raises
    ------
    SystemExit
        With code 0 for help or 2 for an invalid argument, a missing
        archive, a failed download or an integrity error.

    Examples
    --------
    Fetch the model and shoreline in advance, then check them offline
    and pass their paths to ``otl`` in a POSIX shell::

        gmeterpy-data fetch eot20 gshhg &&
        atlas=$(gmeterpy-data check eot20) &&
        coast=$(gmeterpy-data check gshhg) &&
        otl --model eot20 "$atlas" NY.blq --station NY --lat 78.929567 --lon 11.865360 --height 43.791 --coastline "$coast"
    """
    parser = argparse.ArgumentParser(
        description="Manage verified model archives for offline gravity processing.",
        allow_abbrev=False,
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="list releases, sizes and credits offline")
    for command, help_text in (
        ("fetch", "download missing archives and print verified paths"),
        ("check", "verify existing archives offline and print their paths"),
    ):
        action = commands.add_parser(
            command, help=help_text, description=help_text, allow_abbrev=False
        )
        action.add_argument(
            "names", nargs="+", type=str.lower, choices=tuple(resources.DATASETS)
        )
        location = action.add_mutually_exclusive_group()
        location.add_argument(
            "--cache-dir",
            type=Path,
            metavar="DIR",
            help="override GMETERPY_DATA and the platform cache",
        )
        if command == "check":
            location.add_argument(
                "--file", type=Path, help="check one original provider archive in place"
            )

    args = parser.parse_args(argv)
    if args.command == "list":
        for name, item in resources.DATASETS.items():
            print(f"{name:<12} {item.file.size / 1e6:>7.1f} MB  {item.title}")
            print(f"  {item.citation}")
        return

    if args.command == "check" and args.file is not None and len(args.names) != 1:
        parser.error("--file requires exactly one dataset")

    for name in args.names:
        try:
            if args.command == "fetch":
                path = resources.fetch(
                    name, cache_dir=args.cache_dir, progress=sys.stderr.isatty()
                )
            else:
                path = resources.check(name, args.file, cache_dir=args.cache_dir)
        except (ImportError, OSError, ValueError) as exc:
            detail = (
                f"{exc}: {exc.__cause__}"
                if isinstance(exc, OSError) and exc.__cause__
                else str(exc)
            )
            parser.error(f"{name}: {detail}")
        print(path)
