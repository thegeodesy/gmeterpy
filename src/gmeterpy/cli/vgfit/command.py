#!/usr/bin/env python

import csv
import sys
from functools import partial
from math import isfinite
from pathlib import Path
from typing import Never

import gmeterpy.units as u
from gmeterpy import __version__
from gmeterpy.models.vgg.floating import FloatingGravityFit

from .analysis import build_review, compare_degrees
from .arguments import build_parser, parse_options, replay_command
from .console import print_summary
from .input import (
    apply_weights,
    column_mapping,
    inspect_ties,
    read_input,
    source_units,
    validate_cells,
)
from .output import render_json, write_outputs
from .report import write_report


def main(argv=None):
    """Fit vertical gravity ties and write the station outputs."""
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser(extended="--help-all" in argv)
    args = parse_options(parser, argv)

    def fail(message: str) -> Never:
        parser.exit(2, f"{parser.prog}: error: {message}\n")

    if not all(map(isfinite, args.gradient)):
        fail("--gradient requires finite heights in metres")
    if any(not (isfinite(a) and isfinite(b)) or a == b for a, b in args.mean_gradient):
        fail("--mean-gradient requires two distinct finite heights in metres")
    if args.check and (args.gradient or args.mean_gradient):
        parser.error("--check cannot be combined with gradient predictions")
    if args.json and args.quiet:
        parser.error("--json and --quiet cannot be combined")
    if args.compare and (args.check or min(args.compare) < 1):
        parser.error(
            "--compare requires positive degrees and cannot be used with --check"
        )
    for axis in ("xlim", "ylim"):
        limits = getattr(args, axis)
        if limits and (not all(map(isfinite, limits)) or limits[0] >= limits[1]):
            fail(f"--{axis} requires two increasing finite limits")
    if not isfinite(args.reference_height):
        fail("--reference-height must be finite")
    if args.check and (args.transfer or args.leave_one_set_out):
        parser.error(
            "--check cannot be combined with --transfer or --leave-one-set-out"
        )
    if args.transfer and any(
        not (isfinite(a) and isfinite(b)) or a == b for a, b in args.transfer
    ):
        fail("--transfer requires two distinct finite heights in metres")
    input_file = args.file
    station = args.station or ""
    input_path = None if input_file == "-" else Path(input_file)
    if (args.input is not None or input_path is None) and (
        "/" in station or "\\" in station
    ):
        fail("Station names used in filenames cannot contain path separators")
    stem = station if input_path is None else input_path.stem
    stem = f"{stem}_vgg_fit" if stem else "vgg_fit"
    paths = {}
    if not (args.check or args.summary_only):
        if args.input is not None:
            # v0.0.3 replaces the two station files on repeat runs.
            paths["plot"] = args.output_dir / f"{station}_all.{args.format}"
            paths["report"] = args.output_dir / f"vg_{station}_fit_all.txt"
            if not args.residuals and args.format == "png":
                args.overwrite = True
        else:
            paths["plot"] = args.output_dir / f"{stem}.{args.format}"
            paths["report"] = args.output_dir / f"{stem}.txt"
        if args.residuals:
            paths["residuals"] = args.output_dir / f"{stem}_residuals.{args.format}"
    output_paths = list(paths.values())
    if args.level_covariance and any(
        path.resolve() == args.level_covariance.resolve() for path in output_paths
    ):
        fail("An output path points to the covariance file")
    if input_path is not None:
        source_path = input_path.resolve()
        if any(path.resolve() == source_path for path in output_paths):
            fail(f"An output path points to the input file {input_file}")
    existing = [path for path in output_paths if path.exists() or path.is_symlink()]
    if existing and not args.overwrite:
        fail(
            "Output already exists. Use --overwrite or a different output directory. "
            + ", ".join(map(str, existing))
        )
    for path in existing:
        if path.is_dir():
            fail(f"Output path is a directory: {path}")
    held_out_transfers = None
    try:
        data, digest = read_input(input_path, args)
        fitter = FloatingGravityFit(degree=args.degree)
        if data.empty:
            raise ValueError("Input CSV contains no ties")
        columns = column_mapping(data, args.columns)
        height, gravity = source_units(columns, args.height_unit, args.gravity_unit)
        height_unit = u.Unit(height)
        gravity_unit = u.Unit(gravity)
        if not height_unit.is_equivalent(u.m):
            raise ValueError("--height-unit must be a length unit")
        if not gravity_unit.is_equivalent(u.uGal):
            raise ValueError("--gravity-unit must be an acceleration unit")
        values = validate_cells(data, columns, collect_errors=args.check)
        h1 = values["h1"] * height_unit
        h2 = values["h2"] * height_unit
        delta_g = values["delta_g"] * gravity_unit
        set_id = data[columns["set_id"]]
        campaign_id = data.get("campaign_id")
        ids_by_label = {str(identifier): identifier for identifier in set_id.unique()}
        exclusions = [ids_by_label.get(label, label) for label in args.exclude]

        prepared = fitter.prepare_ties(
            h1,
            h2,
            delta_g,
            set_id=set_id,
            campaign_id=campaign_id,
            exclude_sets=exclusions,
            collect_errors=args.check,
        )
        prepared, weighting = apply_weights(prepared, args, data, gravity_unit)
        inspection = inspect_ties(prepared, args.degree) if args.check else None

        def fit_degree(degree):
            return FloatingGravityFit(degree=degree).fit_prepared(prepared)

        if args.leave_one_set_out:
            result, held_out_transfers, _ = fitter.fit_with_omissions(prepared)
        else:
            result = fitter.fit_prepared(prepared)
        comparison = (
            compare_degrees(result, args.compare, fit_degree) if args.compare else []
        )
        predictions = None
        if args.transfer:
            starts, ends = zip(*args.transfer, strict=True)
            predictions = result.prediction_table(
                u.Quantity(starts, u.m), u.Quantity(ends, u.m)
            )
        provenance = {
            "input": input_path.name if input_path else "-",
            "sha256": digest,
            "gmeterpy_version": __version__,
            "columns": columns,
            "height_unit": str(height_unit),
            "gravity_unit": str(gravity_unit),
            "degree": args.degree,
            "excluded_sets": list(result.excluded_set_ids),
            "reference_height_m": args.reference_height,
            "command": replay_command(args),
        }
        if weighting:
            provenance["weighting"] = weighting
        review = build_review(
            result,
            args,
            provenance,
            omissions=held_out_transfers,
            predictions=predictions,
            comparison=comparison,
            inspection=inspection,
        )
    except (ValueError, OSError, LookupError, csv.Error) as error:
        fail(str(error))
    if paths:
        report = partial(
            write_report,
            result,
            station=station,
            data=data,
            columns=columns,
            height_unit=height_unit,
            gravity_unit=gravity_unit,
            include_full_fit=args.report == "full",
            review=review,
        )
        write_outputs(args, result, paths, report, fail)
    if args.quiet:
        return
    if args.verbose or args.check:
        print(
            f"Design rank: {result.regression.model.rank}, condition number: {result.regression.condition_number:.5g} (scaled: {result.scaled_condition:.5g})",
            file=sys.stderr,
        )
        print(
            "Columns: " + ", ".join(f"{key}={name}" for key, name in columns.items()),
            file=sys.stderr,
        )
        print(
            f"Input units: heights={height_unit}, gravity={gravity_unit}",
            file=sys.stderr,
        )
    if args.json:
        print(render_json(review, input_file, station, output_paths))
        return
    print_summary(
        review,
        station or (input_path.name if input_path else "stdin"),
        verbose=args.verbose,
        check=args.check,
    )
    for kind, path in paths.items():
        print(f"Wrote {kind} to {path}")
