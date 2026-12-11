#!/usr/bin/env python

import argparse
import sys
from contextlib import nullcontext
from functools import partial
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

import gmeterpy.units as u
from gmeterpy.models.vgg.floating import FloatingGravityFit

from .input import LEGACY_COLUMNS, numeric_column, resolve_columns
from .report import write_report


def main(argv=None):
    """Fit vertical gravity ties and write the station outputs."""
    parser = argparse.ArgumentParser(
        description="Polynomial fit of the vertical gravity gradients data",
        formatter_class=partial(argparse.HelpFormatter, max_help_position=31),
    )
    files = parser.add_argument_group("Input and output")
    files.add_argument(
        "file",
        help=(
            "Tie CSV with set_id (shared adjusted levels), h1, h2, and delta_g. "
            "Optional campaign_id scopes sets. Legacy runn aliases set_id. Use '-' for stdin."
        ),
        metavar="FILE",
    )
    files.add_argument(
        "-n",
        "--station",
        help="Station label for the plot and report. Also prefixes filenames for stdin.",
        metavar="STATION",
    )
    files.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=Path("."),
        help="Existing output directory (default: current directory)",
    )
    files.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing output files",
    )

    csv_format = parser.add_argument_group("CSV format")
    csv_format.add_argument(
        "-c",
        "--columns",
        type=int,
        nargs=4,
        metavar=("SET", "H1", "H2", "DG"),
        help=(
            "1-based column numbers for set ID, reference height, target height "
            "and gravity difference (e.g. -c 1 4 5 6). Omit to detect headers."
        ),
    )
    csv_format.add_argument(
        "--height-unit",
        default="mm",
        metavar="UNIT",
        help="Input unit for both heights (default: mm)",
    )
    csv_format.add_argument(
        "--gravity-unit",
        default="uGal",
        metavar="UNIT",
        help="Input unit for gravity differences (default: uGal)",
    )

    fitting = parser.add_argument_group("Fitting")
    fitting.add_argument(
        "-d",
        "--degree",
        type=int,
        default=2,
        help="Degree of the polynomial model (default: 2).",
        metavar="DEGREE",
    )
    fitting.add_argument(
        "--exclude-set",
        action="append",
        default=[],
        metavar="ID",
        help="Exclude a set by ID or campaign/set. Repeat for multiple sets",
    )

    reporting = parser.add_argument_group("Diagnostics and reporting")
    reporting.add_argument(
        "--leave-one-set-out",
        action="store_true",
        help="Check transfer shifts to 0.000 m across the fitted height range after omitting each set",
    )
    reporting.add_argument(
        "--no-full-fit",
        action="store_true",
        help="Omit the Full fit section, including the parameter table and covariance matrix",
    )

    plotting = parser.add_argument_group("Plotting")
    plotting.add_argument(
        "--show-legend",
        action="store_true",
        help="Show a legend matching measurement set IDs to their plot markers",
    )
    plotting.add_argument(
        "--highlight-set",
        metavar="ID",
        help="Highlight one measurement set in the plot and mute the others",
    )
    plotting.add_argument(
        "--reference-height",
        type=float,
        default=0.710,
        metavar="METRES",
        help="Reference height for the plot's uncertainty band (default: 0.710 m)",
    )

    args = parser.parse_args(argv)
    if not isfinite(args.reference_height):
        parser.error("--reference-height must be finite")
    input_file = args.file
    station = args.station or ""
    input_path = None if input_file == "-" else Path(input_file)
    source_stem = station if input_path is None else input_path.stem
    output_stem = f"{source_stem}_vgg_fit" if source_stem else "vgg_fit"
    report_path = args.output_dir / f"{output_stem}.txt"
    plot_path = args.output_dir / f"{output_stem}.png"
    output_paths = [plot_path, report_path]
    if input_path is not None:
        source_path = input_path.resolve()
        if any(path.resolve() == source_path for path in output_paths):
            parser.error(f"An output path points to the input file {input_file}")
    existing = [path for path in output_paths if path.exists() or path.is_symlink()]
    if existing and not args.overwrite:
        parser.error(
            "Output already exists. Use --overwrite or a different output directory. "
            + ", ".join(map(str, existing))
        )
    for path in existing:
        if path.is_dir():
            parser.error(f"Output path is a directory: {path}")
    try:
        source = nullcontext(sys.stdin) if input_path is None else input_path.open()
        with source as stream:
            data = pd.read_csv(stream, dtype={"campaign_id": str, "tie_id": str})
    except (OSError, ValueError) as error:
        parser.error(str(error))

    held_out_ties = held_out_transfers = None
    try:
        fitter = FloatingGravityFit(degree=args.degree)
        if data.empty:
            raise ValueError("Input CSV contains no ties")
        if args.columns is None:
            columns = resolve_columns(data)
        else:
            count = len(data.columns)
            if any(i < 1 or i > count for i in args.columns):
                raise ValueError(f"Column numbers must be between 1 and {count}")
            columns = {
                field: data.columns[i - 1]
                for field, i in zip(LEGACY_COLUMNS, args.columns, strict=True)
            }
        for field, column in columns.items():
            if column not in data.columns:
                raise ValueError(f"Missing CSV column {column!r} for {field}")
        if len(set(columns.values())) != len(columns):
            raise ValueError("Each fit field must map to a different CSV column")

        height_unit = u.Unit(args.height_unit)
        gravity_unit = u.Unit(args.gravity_unit)
        if not height_unit.is_equivalent(u.m):
            raise ValueError("--height-unit must be a length unit")
        if not gravity_unit.is_equivalent(u.uGal):
            raise ValueError("--gravity-unit must be an acceleration unit")
        h1 = numeric_column(data, columns["h1"]) * height_unit
        h2 = numeric_column(data, columns["h2"]) * height_unit
        delta_g = numeric_column(data, columns["delta_g"]) * gravity_unit
        set_id = data[columns["set_id"]]
        missing = set_id.isna().to_numpy().nonzero()[0]
        if missing.size:
            raise ValueError(
                f"Column {columns['set_id']!r} is missing a set ID in data row {missing[0] + 1}."
            )
        campaign_id = data.get("campaign_id")
        ids_by_label = {str(identifier): identifier for identifier in set_id.unique()}
        exclusions = [ids_by_label.get(label, label) for label in args.exclude_set]
        result = fitter.fit(
            h1,
            h2,
            delta_g,
            set_id=set_id,
            campaign_id=campaign_id,
            exclude_sets=exclusions,
        )
        if args.leave_one_set_out:
            held_out_transfers, held_out_ties = fitter.leave_one_set_out(
                h1,
                h2,
                delta_g,
                set_id=set_id,
                campaign_id=campaign_id,
                exclude_sets=result.excluded_set_ids,
                transfer_over_domain=True,
            )
    except ValueError as error:
        parser.error(str(error))
    with TemporaryDirectory(dir=args.output_dir, prefix=".vgfit-") as directory:
        import matplotlib.pyplot as plt

        staged_report = Path(directory) / "report.txt"
        staged_plot = Path(directory) / "plot.png"
        height_limits = (0, 1.4)
        try:
            figure = result.plot(
                station,
                h_ref=args.reference_height,
                xlim=(-10, 10),
                ylim=height_limits,
                height_range=height_limits,
                highlight_set=args.highlight_set,
                label_sets=args.show_legend,
            )
        except ValueError as error:
            parser.error(str(error))
        try:
            figure.savefig(staged_plot)
        finally:
            plt.close(figure)

        write_report(
            result,
            staged_report,
            station,
            data=data,
            columns=columns,
            height_unit=height_unit,
            gravity_unit=gravity_unit,
            held_out_ties=held_out_ties,
            held_out_transfers=held_out_transfers,
            include_full_fit=not args.no_full_fit,
        )
        try:
            _publish_outputs(
                [(staged_plot, plot_path), (staged_report, report_path)],
                overwrite=args.overwrite,
            )
        except FileExistsError as error:
            parser.error(f"Output already exists: {error.filename}. Use --overwrite.")
    print(f"Wrote plot to {plot_path}")
    print(f"Wrote report to {report_path}")


def _publish_outputs(outputs: list[tuple[Path, Path]], *, overwrite: bool) -> None:
    """Move completed files into place, reserving destinations when needed."""
    reserved = []
    try:
        if not overwrite:
            for _, path in outputs:
                path.touch(exist_ok=False)
                reserved.append(path)
        for staged, path in outputs:
            staged.replace(path)
    except OSError:
        for path in reserved:
            path.unlink(missing_ok=True)
        raise
