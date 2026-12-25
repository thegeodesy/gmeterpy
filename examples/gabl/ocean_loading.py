"""Compare GABL reductions of the same synthetic drops with and without loading."""

import argparse
import json
import shutil
import sys
from hashlib import sha256
from pathlib import Path
from tempfile import mkdtemp

import pandas as pd
from synthetic_drops import write_occupation

from gmeterpy.cli import gabl, otl
from gmeterpy.data import check


def _prepare_station(output, archive):
    """Reuse the supplied gravity BLQ or calculate it once from EOT20."""
    blq = output / "DEMO.blq"
    if archive is None:
        shutil.copyfile(Path(__file__).with_name("DEMO.blq"), blq)
    else:
        # Height here is the sensor height above the water reference.
        otl.main(
            [
                "--model",
                "eot20",
                str(archive),
                str(blq),
                "--station",
                "DEMO",
                "--lat",
                "48",
                "--lon",
                "15",
                "--height",
                "249.7",
                "--diagnostics",
                str(output / "integration.csv"),
            ]
        )
    return blq


def _reduce(data, blq=None):
    """Process one copy of the drops and check that the reports belong together."""
    # PyGTide and polar motion use the WGS84 ellipsoidal height.
    args = [
        str(data),
        "--tide-model",
        "pygtide",
        "--polar-model",
        "iers",
        "--ellipsoidal-height",
        "295",
    ]
    if blq is not None:
        # The elevation in seance.ini is rounded to 250 m. Keep that value
        # for the pressure correction and use 249.7 m for loading.
        args += ["--ocean-blq", str(blq), "--ocean-recorded-elevation", "250"]

    gabl.main(args)

    report = json.loads((data / "ocean_loading.json").read_text(encoding="utf-8"))
    for name, digest in report["reports_sha256"].items():
        if sha256((data / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Report checksum mismatch for {name}")
    if (
        blq is not None
        and sha256(blq.read_bytes()).hexdigest() != report["source_sha256"]["blq"]
    ):
        raise ValueError("The station file differs from the one used by GABL")

    result = pd.read_csv(data / "final.txt", sep=r"\s+", index_col=0).iloc[0]
    return result, report


def _main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, help="new directory for inputs and reports"
    )
    parser.add_argument(
        "--eot20",
        type=Path,
        metavar="ZIP",
        help="rebuild DEMO.blq from the original EOT20 archive instead of using the example file",
    )
    args = parser.parse_args()

    try:
        archive = check("eot20", args.eot20) if args.eot20 else None
        if args.output is None:
            output = Path(mkdtemp(prefix="gabl-"))
        else:
            output = args.output.absolute()
            output.mkdir(parents=True)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    print(f"Inputs and reports in {output}", flush=True)
    blq = _prepare_station(output, archive)
    loaded = output / "with_loading"
    control = output / "without_loading"
    write_occupation(loaded)
    shutil.copytree(loaded, control)

    print("Processing with ocean loading", file=sys.stderr)
    result, report = _reduce(loaded, blq)
    print("Processing the control without ocean loading", file=sys.stderr)
    baseline, _ = _reduce(control)

    drops = pd.read_fwf(loaded / "drops.txt", skiprows=[1])
    print(
        f"{report['point']} | {report['model']} | {report['admittance']} admittance "
        f"({report['line_count']} lines)"
    )
    print(
        f"Ocean correction from {drops.c_ocean.min():+.2f} to {drops.c_ocean.max():+.2f} µGal"
    )
    for label, row in (("With loading", result), ("Without loading", baseline)):
        print(
            f"{label:<16} {row.g_result:.2f} µGal  "
            f"({row.accepted} accepted, {row.rejected} rejected)"
        )
    print(f"Change in reported gravity {result.g_result - baseline.g_result:+.2f} µGal")


if __name__ == "__main__":
    _main()
