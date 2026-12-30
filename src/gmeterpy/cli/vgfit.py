#!/usr/bin/env python

import argparse
import hashlib
import json
import sys
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

from gmeterpy.analysis import (
    fit_floating_gravity,
    review_vertical_survey,
    validate_vertical_survey,
)
from gmeterpy.io import read_vertical_covariance, read_vertical_ties
from gmeterpy.models.vgrad import (
    polynomial_vgg_correction,
    polynomial_vgg_correction_uncertainty,
)


def main():
    """Run the historical report or inspect a directed vertical survey."""
    parser = argparse.ArgumentParser(
        description="Fit downward gravity differences at upward heights"
    )
    parser.add_argument(
        "survey", nargs="?", type=Path, help="CSV survey for directed adjustment"
    )
    parser.add_argument(
        "-i",
        "--input",
        type=Path,
        help="Use - for stdin. Historical floating fit unless review options are supplied",
    )
    parser.add_argument("-n", "--name", help="Station name")
    parser.add_argument("-d", "--degree", type=int, default=2)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate survey geometry and weights without fitting or writing files",
    )
    parser.add_argument("--datum", help="Common height origin (default mark)")
    parser.add_argument(
        "--column",
        action="append",
        metavar="FIELD=HEADER",
        help="Map runn, level_1, level_2, delta_g, campaign_id, station or tie_id",
    )
    parser.add_argument(
        "-x",
        "--exclude",
        action="append",
        metavar="SET",
        help="Exclude one complete set or campaign/set (repeatable)",
    )
    parser.add_argument(
        "--reason", help="Record a reason for the requested set exclusions"
    )
    weighting = parser.add_mutually_exclusive_group()
    weighting.add_argument(
        "--level-covariance",
        type=Path,
        metavar="JSON",
        help="Shared levels, keys [run, height_mm] and covariance_ugal2",
    )
    weighting.add_argument(
        "--tie-covariance",
        type=Path,
        metavar="JSON",
        help="Measured differences, keys in tie ID order and covariance_ugal2",
    )
    parser.add_argument("--delimiter", help="Field separator (default comma), or tab")
    parser.add_argument(
        "--decimal", choices=[".", ","], help="Decimal mark for numeric fields"
    )
    parser.add_argument("--encoding", help="Survey encoding (default UTF-8)")
    parser.add_argument(
        "--comment", help="Skip whole lines beginning with this character"
    )
    parser.add_argument("--height-unit", choices=["mm", "cm", "m"])
    parser.add_argument("--gravity-unit", choices=["uGal", "mGal"])
    parser.add_argument(
        "--transfer", action="append", type=float, nargs=2, metavar=("FROM_M", "TO_M")
    )
    parser.add_argument(
        "--interval",
        type=float,
        nargs=2,
        metavar=("LOW_M", "HIGH_M"),
        help="Height limits for profile and omission diagnostics (default measured range)",
    )
    parser.add_argument(
        "--gradient",
        type=float,
        action="append",
        metavar="HEIGHT_M",
        help="Local vertical gradient in µGal/m",
    )
    parser.add_argument(
        "--mean-gradient",
        type=float,
        action="append",
        nargs=2,
        metavar=("FROM_M", "TO_M"),
        help="Mean gradient over a height interval",
    )
    parser.add_argument(
        "--destination",
        type=float,
        metavar="HEIGHT_M",
        help="Also maximise transfer uncertainty to this fixed height",
    )
    parser.add_argument("--allow-extrapolation", action="store_true")
    parser.add_argument(
        "--loso",
        "--leave-one-set-out",
        action="store_true",
        help="Omit each run in turn",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Compare linear and quadratic held-out errors",
    )
    parser.add_argument("--residuals", action="store_true")
    parser.add_argument(
        "--highlight", help="Set or campaign/set to highlight in both panels"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--json", action="store_true", help="Also write a JSON report")
    mode.add_argument(
        "-s",
        "--summary-only",
        action="store_true",
        help="Print a concise fit summary without files",
    )
    mode.add_argument(
        "--json-stdout",
        action="store_true",
        help="Print one JSON object without files (also with --check)",
    )
    parser.add_argument(
        "-o", "--output", type=Path, help="Output directory for directed adjustment"
    )
    args = parser.parse_args()
    if (args.input is None) == (args.survey is None):
        parser.error("Supply one positional CSV or -i FILE")
    if (args.summary_only or args.json_stdout) and (args.output or args.highlight):
        parser.error(
            "Terminal-only output cannot be combined with --output or --highlight"
        )
    if args.summary_only and (args.check or args.residuals or args.loso):
        parser.error("Use --json-stdout for validation, residuals or omission tables")
    try:
        if args.input and not any(
            v for k, v in vars(args).items() if k not in {"input", "degree", "name"}
        ):
            data = pd.read_csv(sys.stdin if args.input == Path("-") else args.input)
            fit = fit_floating_gravity(data, deg=args.degree)
            print(
                "Historical floating-level least squares with equal level weights",
                file=sys.stderr,
            )
            station = args.name or ""
            fit.plot(station).figure.savefig(station + "_all.png")
            generate_report(
                "vg_" + station + "_fit_all.txt",
                data,
                fit.results,
                fit.polynomial,
                station,
            )
        else:
            _review(args)
    except (ValueError, OSError, KeyError, OverflowError, np.linalg.LinAlgError) as exc:
        parser.error(str(exc))


def _set_key(rows, label):
    matches = [
        r
        for r in rows.runn.unique()
        if ("/".join(r) if isinstance(r, tuple) else r) == label
    ]
    if len(matches) != 1:
        raise ValueError(f"Unknown or ambiguous measurement set {label!r}")
    return matches[0]


def _exclude(rows, weights, labels, reason):
    """Check complete source axes before taking covariance submatrices."""
    if not labels:
        if reason is not None:
            raise ValueError("--reason requires --exclude")
        return rows, weights, []
    if len(set(labels)) != len(labels) or (reason is not None and not reason.strip()):
        raise ValueError("Expected distinct exclusions and a nonempty reason")
    excluded = []
    runs = []
    for label in labels:
        run = _set_key(rows, label)
        runs.append(run)
        group = rows[rows.runn.isin([run])]
        excluded.append(
            dict(
                set_id=run,
                reason=reason,
                observation_ids=group.index.tolist(),
                source_records=group.source_record.tolist(),
            )
        )
    retained = rows[~rows.runn.isin(runs)]
    if retained.empty:
        raise ValueError("Cannot exclude all measurement sets")

    subset = {}
    for key, block in weights.items():
        if key == "level_covariance":
            expected = {
                (r.runn, h) for r in rows.itertuples() for h in (r.level_1, r.level_2)
            }
            keys = [k for k in block.index if k[0] not in runs]
        else:
            expected = set(rows.index)
            keys = retained.index
        if expected != set(block.index):
            raise ValueError(
                "Covariance keys must cover the complete input before exclusions"
            )
        subset[key] = block.reindex(index=keys, columns=keys)
    return retained, subset, excluded


def _read_survey(args):
    path = args.survey or args.input
    if path == Path("-"):
        payload = sys.stdin.buffer.read()
        path = Path("stdin")
    else:
        payload = path.read_bytes()
    mapping = {}
    for item in args.column or []:
        key, _, value = item.partition("=")
        if (
            key
            not in {
                "runn",
                "level_1",
                "level_2",
                "delta_g",
                "tie_id",
                "campaign_id",
                "station",
            }
            or not value
            or key in mapping
        ):
            raise ValueError(f"Invalid column mapping {item}")
        mapping[key] = value
    rows = read_vertical_ties(
        BytesIO(payload),
        columns=mapping or None,
        height_unit=args.height_unit,
        gravity_unit=args.gravity_unit or "uGal",
        delimiter={None: ",", "tab": "\t"}.get(args.delimiter, args.delimiter),
        decimal=args.decimal or ".",
        encoding=args.encoding or "utf-8",
        comment=args.comment,
    )
    station = args.name or (rows.station.iloc[0] if "station" in rows else path.stem)
    if "station" in rows and not rows.station.eq(station).all():
        raise ValueError("Check station on every source row")
    weights = {}
    provenance = {}
    if args.level_covariance or args.tie_covariance:
        kind = "level" if args.level_covariance else "tie"
        filename = args.level_covariance or args.tie_covariance
        raw = filename.read_bytes()
        weights[kind + "_covariance"] = read_vertical_covariance(
            BytesIO(raw), kind=kind
        )
        provenance = dict(
            kind=kind, file=filename.name, sha256=hashlib.sha256(raw).hexdigest()
        )
    rows, weights, exclusions = _exclude(rows, weights, args.exclude, args.reason)
    metadata = dict(
        input=path.name,
        sha256=hashlib.sha256(payload).hexdigest(),
        exclusions=exclusions,
        covariance_input=provenance,
        **rows.attrs,
    )
    return path, station, rows, weights, metadata


def _review(args):
    path, station, rows, weights, metadata = _read_survey(args)
    if args.check:
        if any(
            (
                args.output,
                args.json,
                args.interval,
                args.gradient,
                args.mean_gradient,
                args.transfer,
                args.destination is not None,
                args.residuals,
                args.highlight,
                args.compare,
                args.loso,
                args.allow_extrapolation,
            )
        ):
            raise ValueError(
                "--check cannot be combined with fit or file output options"
            )
        result = validate_vertical_survey(
            rows,
            station=station,
            height_datum=args.datum or "mark",
            degree=args.degree,
            **weights,
        )
        result.update(metadata, valid=True)
        if args.json_stdout:
            print(json.dumps(result, allow_nan=False))
            return
        print("Valid survey (no fit)")
        for key, value in result.items():
            print(key, value)
        return
    review = review_vertical_survey(
        rows,
        station=station,
        height_datum=args.datum or "mark",
        degree=args.degree,
        transfers=args.transfer or (),
        interval=args.interval,
        compare=args.compare,
        omissions=args.loso or args.interval is not None,
        allow_extrapolation=args.allow_extrapolation,
        **weights,
    )
    graph = review.graph
    report = review.report(
        gradients=args.gradient or (),
        mean_gradients=args.mean_gradient or (),
        destination=args.destination,
    )
    report.update(
        **metadata,
        graph=[]
        if graph.empty
        else json.loads(
            rows.join(graph)
            .reset_index()
            .to_json(orient="records", double_precision=15)
        ),
    )
    if args.json_stdout:
        print(json.dumps(report, allow_nan=False))
        return
    if args.summary_only:
        print(_summary(report))
        return

    exclusions = metadata["exclusions"]
    provenance = metadata["covariance_input"]
    lines = [
        f"{station} | {report['height_datum']} | degree {args.degree} | {report['dof']} residual degrees of freedom",
        f"{path.name} SHA256 {report['sha256']}",
        f"Directed differences | {report['estimator']} | {report['weighting']}",
        "Amplitudes (µGal) in ascending powers of h / 1 m",
        str(report["amplitudes_ugal"]),
        f"Covariance {provenance['file']} SHA256 {provenance['sha256']}"
        if weights
        else f"Level scatter (µGal) {report['level_std_ugal']}",
        f"Measured heights (m) {report['height_range_m']}",
        f"Redundant derived ties {rows.index[~graph.tree_edge].tolist()}"
        if not graph.empty
        else "All measured ties retained",
    ]
    if exclusions:
        lines.append("Excluded sets " + json.dumps(exclusions, ensure_ascii=False))
    lines.extend(_interval_lines(report))
    if not graph.empty and graph.components.max() > 1:
        lines.append("Disconnected levels within sets. See component counts below.")
    tables = {
        "Sets": review.fit.set_diagnostics
        if graph.empty
        else review.fit.set_diagnostics.join(
            graph.components.groupby(rows.runn).first()
        ),
        "Transfers": review.transfers,
        "Omissions": review.omissions,
        "Held out": review.predictions,
        f"Held-out comparison ({report['score']}, µGal)": review.comparison,
    }
    if args.residuals:
        tables["Residuals"] = review.fit.diagnostics[
            [
                "runn",
                "prediction_ugal",
                "residual_ugal",
                "residual_std_ugal",
                "standardised",
            ]
        ]
    for title, table in tables.items():
        if not table.empty:
            lines.extend([title, table.to_string()])
    text = "\n".join(lines) + "\n"
    directory = args.output or Path.cwd()
    directory.mkdir(parents=True, exist_ok=True)
    stem = path.stem + "_vgg_fit"
    outputs = [
        directory / (stem + suffix)
        for suffix in ([".txt", ".png", ".json"] if args.json else [".txt", ".png"])
    ]
    for output in outputs:
        if output.exists():
            raise ValueError(f"Output exists: {output}. Choose another directory")
    highlight = _set_key(rows, args.highlight) if args.highlight else None
    figure = review.plot(highlight=highlight)
    try:
        with outputs[0].open("x", encoding="utf-8") as stream:
            stream.write(text)
        with outputs[1].open("xb") as stream:
            figure.savefig(stream, format="png")
        if args.json:
            with outputs[2].open("x", encoding="utf-8") as stream:
                json.dump(report, stream, indent=2, allow_nan=False)
                stream.write("\n")
    finally:
        import matplotlib.pyplot as plt

        plt.close(figure)
    print(text, end="")


def _summary(report):
    """Show fit, requested predictions and caveats without diagnostic tables."""
    interval = report["interval"]
    maximum = interval["maximum_transfer"]
    lines = [
        f"{report['station']} | {report['height_datum']} | degree {report['degree']} | {report['dof']} residual degrees of freedom",
        f"Directed differences | {report['estimator']} | {report['weighting']}",
        f"{len(report['ties'])} fitted ties in {len(report['sets'])} sets",
        f"Amplitudes (µGal) {report['amplitudes_ugal']}",
    ]
    if report["exclusions"]:
        lines.append(
            "Excluded sets "
            + json.dumps([item["set_id"] for item in report["exclusions"]])
        )
    if (
        report["gradients"]
        or report["mean_gradients"]
        or "fixed_destination" in interval
    ):
        lines.extend(_interval_lines(report))
    else:
        flag = " (extrapolated)" if interval["extrapolated"] else ""
        lines.append(
            f"Maximum transfer standard uncertainty {maximum['std_ugal']:.6f} µGal over {interval['lower_m']:g} to {interval['upper_m']:g} m{flag}"
        )
    for row in report["transfers"]:
        flag = " (extrapolated)" if row["extrapolated"] else ""
        lines.append(
            f"{row['source_m']:g} to {row['target_m']:g} m {row['change_ugal']:.6f} +/- {row['std_ugal']:.6f} µGal{flag}"
        )
    for row in report["comparison"]:
        score = row["rms_ugal"]
        value = "unavailable" if score is None else f"{score:.6f} µGal"
        lines.append(
            f"Degree {row['degree']} {report['score']} {value} ({row['extrapolated']} extrapolated, {len(row['failures'])} failed refits)"
        )
    return "\n".join(lines)


def _interval_lines(report):
    """Render the estimates in the structured review without recomputing them."""
    interval = report["interval"]

    def flag(row):
        return " (extrapolated)" if row["extrapolated"] else ""

    def estimate(row):
        return f"{row['value']:.6f} +/- {row['std']:.6f}"

    lines = [
        f"Profile interval {interval['lower_m']:g} to {interval['upper_m']:g} m{flag(interval)}",
        "Gradients (µGal/m), +/- one standard uncertainty",
    ]
    for key in ("minimum_gradient", "maximum_gradient", "mean_gradient"):
        lines.append(f"{key.split('_')[0].capitalize()} {estimate(interval[key])}")
    for row in report["gradients"]:
        lines.append(f"At {row['height_m']:g} m {estimate(row)}{flag(row)}")
    for row in report["mean_gradients"]:
        lines.append(
            f"Mean from {row['source_m']:g} to {row['target_m']:g} m {estimate(row)}{flag(row)}"
        )
    departure = interval["secant_departure_ugal"]
    lines.append(
        f"Peak profile minus chord at {departure['height_m']:g} m {estimate(departure)} µGal"
    )
    for key, label in (
        ("maximum_transfer", "Maximum transfer"),
        ("fixed_destination", "Fixed destination"),
    ):
        if key in interval:
            row = interval[key]
            lines.append(
                f"{label} standard uncertainty {row['std_ugal']:.6f} µGal from {row['source_m']:g} to {row['target_m']:g} m{flag(row)}"
            )
    return lines


def generate_report(report_file, data, res, gp, station):
    """Write a vertical gravity profile and its predictions to a text file.

    Parameters
    ----------
    report_file : str or path-like
        Destination to create or overwrite.
    data : pandas.DataFrame
        Original ties with heights in mm and gravity differences in µGal.
    res : statsmodels.regression.linear_model.RegressionResultsWrapper
        Fit returned by `gmeterpy.analysis.fit_floating_gravity`. The last
        coefficients must correspond to the powers of height in `gp`.
    gp : numpy.poly1d
        Fitted gravity in µGal as a function of height in metres.
    station : str
        Station name to print in the report heading.

    Notes
    -----
    The report lists differences from lower to higher control levels,
    mean gradients and their standard uncertainties. The fit summary
    uses two decimal places.
    """

    h_control = np.array(
        [0.000, 0.05, 0.130, 0.270, 0.700, 0.720, 0.900, 1.000, 1.200, 1.300, 1.4]
    )
    with open(report_file, "w") as f:
        f.write(
            "Results of the polynomial fit of the vertical gravity gradients at "
            + station
            + "\n\n"
        )
        f.write("Data:\n")
        f.write(5 * "*" + "\n")
        f.write("{}\n\n".format(data.to_string(index=False, na_rep="---")))
        f.write("Fit summary:\n" + 12 * "*" + "\n")
        f.write(f"{res.nobs:2.0f} observations -\n")
        f.write(f"{len(res.params):2.0f} parameters =\n")
        f.write(f"{res.df_resid:2.0f} degrees of freedom\n\n")

        if hasattr(res, "ssr"):
            f.write(f"Sum of squared residuals: {res.ssr}\n\n")

        summary = res.summary2(alpha=0.05).tables[1]
        f.write(summary.to_string(float_format="{:.2f}".format) + "\n\n")

        f.write("Covariance matrix\n")
        f.write(res.cov_params().to_string(float_format="{:.6f}".format) + "\n\n")

        f.write("Prediction table:\n")
        f.write(18 * "*" + "\n")
        f.write("{:17}\t{:^}\t\t{:>}\n".format("Heights", "Gravity diffs", "Gradients"))
        cov_params = res.cov_params().iloc[-gp.order :, -gp.order :]
        for hc in h_control:
            ha = h_control[np.where(h_control > hc)]
            for h1, h2 in zip(np.repeat(hc, len(ha)), ha, strict=False):
                dg = polynomial_vgg_correction(h1, h2, gp)
                se_dg = polynomial_vgg_correction_uncertainty(h1, h2, cov_params)
                grad = dg / (h2 - h1)
                se_grad = se_dg / abs(h2 - h1)
                f.write(
                    (
                        "{:.3f} --> {:.3f} m,\t{:6.1f} +/- {:.1f} uGal,"
                        + "\t{:6.1f} +/- {:.1f} uGal/m\n"
                    ).format(h1, h2, dg, se_dg, grad, se_grad)
                )
            f.write("\n")
