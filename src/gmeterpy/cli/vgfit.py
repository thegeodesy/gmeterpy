#!/usr/bin/env python

import argparse
import hashlib
import json
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

from gmeterpy.analysis import (
    fit_floating_gravity,
    review_vertical_survey,
    vertical_closures,
)
from gmeterpy.io import read_vertical_ties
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
        help="Historical floating fit unless review options are supplied",
    )
    parser.add_argument("-n", "--name", help="Station name")
    parser.add_argument("-d", "--degree", type=int, default=2)
    parser.add_argument("--datum", help="Common height origin (default mark)")
    parser.add_argument(
        "--column",
        action="append",
        metavar="FIELD=HEADER",
        help="Map runn, level_1, level_2, delta_g, campaign_id, station or tie_id",
    )
    parser.add_argument("--height-unit", choices=["mm", "cm", "m"])
    parser.add_argument("--gravity-unit", choices=["uGal", "mGal"])
    parser.add_argument(
        "--transfer", action="append", type=float, nargs=2, metavar=("FROM_M", "TO_M")
    )
    parser.add_argument("--interval", type=float, nargs=2, metavar=("LOW_M", "HIGH_M"))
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
    parser.add_argument("--highlight", help="Set or campaign/set for residual plot")
    parser.add_argument("--json", action="store_true", help="Also write a JSON report")
    parser.add_argument(
        "-o", "--output", type=Path, help="Output directory for directed adjustment"
    )
    args = parser.parse_args()
    if (args.input is None) == (args.survey is None):
        parser.error("Supply one positional CSV or -i FILE")
    try:
        if args.input and not any(
            v for k, v in vars(args).items() if k not in {"input", "degree", "name"}
        ):
            data = pd.read_csv(args.input)
            fit = fit_floating_gravity(data, deg=args.degree)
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
    except (ValueError, OSError, KeyError, np.linalg.LinAlgError) as exc:
        parser.error(str(exc))


def _review(args):
    path = args.survey or args.input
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
    )
    station = args.name or (rows.station.iloc[0] if "station" in rows else path.stem)
    if "station" in rows and not rows.station.eq(station).all():
        raise ValueError("Check station on every source row")
    graph = vertical_closures(rows)
    # Only roundoff in sums of the same level differences is admissible.
    tolerance = (
        32
        * np.finfo(float).eps
        * rows.delta_g.abs().groupby(rows.runn).transform("sum")
    )
    bad = graph.closure_ugal.abs() > tolerance
    if bad.any():
        raise ValueError(
            f"Nonclosing derived ties {rows.index[bad].tolist()}. For independent ties use fit_vertical_survey with tie_covariance"
        )
    review = review_vertical_survey(
        rows[graph.tree_edge],
        station=station,
        height_datum=args.datum or "mark",
        degree=args.degree,
        transfers=args.transfer or (),
        interval=args.interval,
        compare=args.compare,
        omissions=args.loso or args.interval is not None,
        allow_extrapolation=args.allow_extrapolation,
    )
    report = review.report()
    report.update(
        input=path.name,
        sha256=hashlib.sha256(payload).hexdigest(),
        weighting="equal level variance",
        **rows.attrs,
        graph=json.loads(
            rows.join(graph)
            .reset_index()
            .to_json(orient="records", double_precision=15)
        ),
    )
    lines = [
        f"{station} | {report['height_datum']} | degree {args.degree} | {report['dof']} residual degrees of freedom",
        f"{path.name} SHA256 {report['sha256']}",
        "Equal level variance. Amplitudes (µGal) in ascending powers of h / 1 m",
        str(report["amplitudes_ugal"]),
        f"Level scatter (µGal) {report['level_std_ugal']}",
        f"Measured heights (m) {report['height_range_m']}",
        f"Redundant derived ties {rows.index[~graph.tree_edge].tolist()}",
    ]
    if graph.components.max() > 1:
        lines.append("Disconnected levels within sets. See component counts below.")
    tables = {
        "Sets": review.fit.set_diagnostics.join(
            graph.components.groupby(rows.runn).first()
        ),
        "Transfers": review.transfers,
        "Omissions": review.omissions,
        "Held out": review.predictions,
        "Held-out comparison": review.comparison,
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
    highlight = None
    if args.highlight:
        matches = [
            r
            for r in rows.runn.unique()
            if ("/".join(r) if isinstance(r, tuple) else r) == args.highlight
        ]
        if len(matches) != 1:
            raise ValueError("Unknown or ambiguous measurement set")
        highlight = matches[0]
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
