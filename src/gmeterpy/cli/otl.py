"""Calculate ocean tide loading harmonics for a gravity station."""

import argparse
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

from gmeterpy.io import BLQTable, write_blq
from gmeterpy.models.ocean_loading import OceanLoadingHarmonics, eot20_harmonics


@dataclass(frozen=True)
class _Model:
    harmonics: Callable[..., OceanLoadingHarmonics]
    description: str
    comments: tuple[str, ...] = ()


_MODELS = {
    "eot20": _Model(
        harmonics=eot20_harmonics,
        description=(
            "Supply EOT20.zip, ocean_tides.zip or the ocean_tides directory. "
            "Use only at known inland sites within ±66° latitude. A nonzero "
            "ocean grid node within 90 km requires coastal refinement."
        ),
        comments=(
            "Ocean heights from https://doi.org/10.17882/79489",
            "Water density 1027 kg/m^3",
        ),
    ),
}


def main(argv=None):
    """Calculate ocean tide loading for one station and write gravity BLQ.

    Select the ocean tide model explicitly. Each model interprets its own
    local files and determines which constituents and sites it supports.
    The resulting file can be reused with ``gabl --ocean-blq``.

    Parameters
    ----------
    argv : sequence of str, optional
        Arguments after the command name. By default, parse the process
        command line. Specify ``--model`` (currently ``eot20``), a local atlas
        path, a new output path, the station name, WGS84 coordinates in
        degrees and sensor height in metres above the water reference.

    Returns
    -------
    None
        The new gravity BLQ file contains upward effects in nm/s² and
        Greenwich lags in degrees. Missing constituents have a phase
        marker of 720°. Header comments identify the integration method,
        water mass policy and source digests.

    Raises
    ------
    SystemExit
        With status 2 for invalid input, unsupported stations or file
        errors, or status 0 when displaying help.

    Examples
    --------
    For an inland station with a sensor 250 m above the sea and a WGS84
    ellipsoidal height of 295 m, run these commands in the shell::

        otl --model eot20 EOT20.zip A.blq --station A --lat 48 --lon 15 --height 250
        gabl DATA --tide-model pygtide --ellipsoidal-height 295 --ocean-blq A.blq
    """
    parser = argparse.ArgumentParser(
        description="Calculate ocean tide loading and write gravity BLQ for gabl --ocean-blq.",
        epilog=" ".join(
            f"{name.upper()} — {model.description}" for name, model in _MODELS.items()
        ),
        allow_abbrev=False,
    )
    parser.add_argument(
        "--model",
        required=True,
        type=str.lower,
        choices=_MODELS,
        help="ocean tide model",
    )
    parser.add_argument("source", type=Path, help="local model archive or directory")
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
    model = _MODELS[args.model]

    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    if not args.output.parent.is_dir():
        parser.error(f"Missing output directory: {args.output.parent}")

    try:
        site = model.harmonics(
            args.source,
            point=args.station,
            latitude_deg=args.lat,
            longitude_deg=args.lon,
            height_above_sea_m=args.height,
        )

        comments = (
            *model.comments,
            site.method,
            f"Water mass policy: {site.mass_policy}",
            "Sensor height above sea in m",
            *(f"SHA256 {name} {digest}" for name, digest in site.source_sha256),
        )
        write_blq(args.output, replace(BLQTable.from_gravity(site), comments=comments))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
