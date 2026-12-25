#!/usr/bin/env python

import argparse

import numpy as np
import pandas as pd

from gmeterpy.analysis import fit_floating_gravity
from gmeterpy.models.vgrad import (
    polynomial_vgg_correction,
    polynomial_vgg_correction_uncertainty,
)
from gmeterpy.plotting.vgfit import plot_fit


def main():
    parser = argparse.ArgumentParser(
        description="Polynomial fit of the vertical gravity gradients data"
    )
    parser.add_argument(
        "-i",
        "--input",
        type=argparse.FileType("rt"),
        required=True,
        help="Input file",
        metavar="FILE",
    )
    parser.add_argument(
        "-n", "--name", default="", type=str, help="Station name", metavar="STATION"
    )
    parser.add_argument(
        "-d",
        "--degree",
        type=int,
        default=2,
        help="Degree of the polynomial model (default: 2).",
        metavar="DEGREE",
    )

    args = parser.parse_args()

    data = pd.read_csv(args.input)

    df, res = fit_floating_gravity(data, deg=args.degree)
    params = res.params.iloc[-args.degree :]
    cov_params = res.cov_params().iloc[-args.degree :, -args.degree :]

    df["resid"] = res.resid

    gp = np.poly1d(np.concatenate([params.values[::-1], np.zeros(1)]), variable="h")

    make_plot = True
    make_report = True

    station = args.name

    if make_plot:
        fig = plot_fit(df, gp, cov_params, station)
        plot_file = station + "_all.png"
        fig.savefig(plot_file)

    if make_report:
        report_file = "vg_" + station + "_fit_all.txt"
        generate_report(report_file, data, res, gp, station)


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
    mean gradients and their standard uncertainties. Generating the fit
    summary sets the pandas display format to two decimal places.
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

        pd.options.display.float_format = "{:.2f}".format
        f.write(res.summary2(alpha=0.05).tables[1].to_string() + "\n\n")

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
