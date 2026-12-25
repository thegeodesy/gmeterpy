"""Prepare a gravity BLQ file from local EOT20 ocean heights."""

import argparse
from dataclasses import replace
from pathlib import Path

from gmeterpy.io import BLQTable, write_blq
from gmeterpy.models.ocean_loading import eot20_harmonics


def main(argv=None):
    """Write one inland station's EOT20 gravity harmonics as BLQ.

    Parameters
    ----------
    argv : sequence of str, optional
        Arguments after the command name. By default, parse the process
        command line. Supply a local atlas, a new output path, the station
        name, WGS84 coordinates in degrees and sensor height in metres
        above the water reference.

    Returns
    -------
    None
        The new gravity BLQ file contains upward effects in nm/s² and
        Greenwich lags in degrees. Ssa is marked unavailable. Header
        comments identify the method and source digests.

    Raises
    ------
    SystemExit
        With status 2 for invalid input, unsupported stations or file
        errors, or status 0 when displaying help.

    Examples
    --------
    For an inland station with a sensor 250 m above the sea and a WGS84
    ellipsoidal height of 295 m, run these commands in the shell::

        eot20-blq EOT20.zip A.blq --station A --lat 48 --lon 15 --height 250
        gabl DATA --tide-model pygtide --ellipsoidal-height 295 --ocean-blq A.blq
    """
    parser = argparse.ArgumentParser(
        description="Calculate ten EOT20 gravity harmonics for an inland station.",
        epilog=(
            "Use only at known inland sites within ±66° latitude. A nonzero "
            "ocean grid node within 90 km requires coastal refinement. "
            "Pass the resulting file to gabl --ocean-blq."
        ),
        allow_abbrev=False,
    )
    parser.add_argument(
        "source",
        type=Path,
        help="EOT20.zip, ocean_tides.zip or the ocean_tides directory",
    )
    parser.add_argument("output", type=Path, help="new gravity BLQ file")
    parser.add_argument("--station", required=True, help="station name")
    parser.add_argument(
        "--lat", required=True, type=float, help="latitude in degrees north"
    )
    parser.add_argument(
        "--lon", required=True, type=float, help="longitude in degrees east"
    )
    parser.add_argument(
        "--height",
        required=True,
        type=float,
        metavar="M",
        help="sensor height above the water surface in metres",
    )
    args = parser.parse_args(argv)

    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    if not args.output.parent.is_dir():
        parser.error(f"Missing output directory: {args.output.parent}")

    try:
        site = eot20_harmonics(
            args.source,
            point=args.station,
            latitude_deg=args.lat,
            longitude_deg=args.lon,
            height_above_sea_m=args.height,
        )

        comments = (
            "Ocean heights from https://doi.org/10.17882/79489",
            site.method,
            "Native water mass, density 1027 kg/m^3, sensor height above sea in m",
            *(f"SHA256 {name} {digest}" for name, digest in site.source_sha256),
        )
        write_blq(args.output, replace(BLQTable.from_gravity(site), comments=comments))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
