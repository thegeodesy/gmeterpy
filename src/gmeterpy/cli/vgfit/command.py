#!/usr/bin/env python

import csv
import sys
from functools import partial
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
from .output import render_json, resolve_output_paths, write_outputs
from .report import write_report


def main(argv=None):
    """Fit vertical gravity ties and write the station outputs."""
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser(extended="--help-all" in argv)
    args = parse_options(parser, argv)

    def fail(message: str) -> Never:
        parser.exit(2, f"{parser.prog}: error: {message}\n")

    input_file = args.file
    station = args.station or ""
    input_path = None if input_file == "-" else Path(input_file)
    try:
        paths, overwrite = resolve_output_paths(args, input_path, station)
    except (OSError, ValueError) as error:
        fail(str(error))
    output_paths = list(paths.values())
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
        write_outputs(args, result, paths, report, fail, overwrite=overwrite)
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
