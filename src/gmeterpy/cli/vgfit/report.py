"""Write text reports and format shared diagnostic tables."""

from collections.abc import Mapping
from datetime import UTC, datetime
from os import PathLike

import pandas as pd

import gmeterpy.units as u
from gmeterpy import __version__
from gmeterpy.models.vgg import FloatingGravityFitResults, PolynomialVerticalGravity

from .analysis import Review
from .input import resolve_columns


def write_report(
    results: FloatingGravityFitResults,
    path: str | PathLike[str],
    station: str = "",
    *,
    data: pd.DataFrame | None = None,
    input_source: str | None = None,
    columns: Mapping[str, str] | None = None,
    height_unit: u.UnitBase = u.mm,
    gravity_unit: u.UnitBase = u.uGal,
    include_full_fit: bool = True,
    review: Review | None = None,
) -> None:
    r"""Write a vertical gravity fit report.

    Parameters
    ----------
    results : FloatingGravityFitResults
        Fitted gravity model and diagnostics.
    path : str or os.PathLike
        Destination file.
    station : str, optional
        Station name shown in the fit summary.
    data : pandas.DataFrame, optional
        Original tie table. Printed with its original column names, units,
        and row order when supplied. Mapped ties include original row numbers.
    input_source : str, optional
        Source label accepted for compatibility with earlier callers.
    columns : mapping, optional
        Maps fit fields to headers in the original tie table.
    height_unit, gravity_unit : ~astropy.units.UnitBase, optional
        Source units for heights and gravity differences. Default to
        millimetres and microgals.
    review : Review, optional
        CLI provenance and requested gradient and measurement-set tables.
    include_full_fit : bool, optional
        Include the parameter table and full regression covariance. Defaults to True.

    Notes
    -----
    The fit summary includes the report generation time in UTC and lists
    excluded sets. Requested diagnostics follow the provenance.
    The transfer model section gives its full-precision coefficients, covariance, and base
    units, and summarizes transfer uncertainty, the fitted gradient range,
    and departure from the line joining the fitted endpoints. Heights are
    treated as exact in the model diagnostics. The full fit lists all parameters.
    """

    observations = results.observations
    source_columns = None
    if data is not None:
        mapped = resolve_columns(data, columns)
        if all(column in data.columns for column in mapped.values()):
            source_columns = mapped
    number_of_sets = observations.set_id.nunique()
    independent = len(observations) - number_of_sets
    set_label = "set" if number_of_sets == 1 else "sets"
    usage = f"{results.number_of_ties} ties in {number_of_sets} {set_label}"
    identifiers = results.tie_identifiers
    if "campaign_id" in identifiers:
        count = identifiers.campaign_id.nunique()
        usage += f" across {count} campaign" + ("s" if count != 1 else "")
    if results.number_of_ties > independent:
        usage += f" ({independent} independent differences)"
    degrees_of_freedom = results.degrees_of_freedom
    degree_label = "degree" if degrees_of_freedom == 1 else "degrees"
    excluded_sets = results.excluded_set_ids
    exclusion_summary = str(len(excluded_sets))
    if excluded_sets:
        exclusion_summary += f" ({', '.join(map(str, excluded_sets))})"
    observed_min, observed_max = results.fitted_height_range

    model = results.fitted_model
    coefficients = model.coefficients
    covariance = model.covariance
    if covariance is None:
        raise ValueError("Coefficient covariance is required to report uncertainty")
    with open(path, "w", encoding="utf-8") as f:
        f.write("Vertical gravity fit report\n\n")
        fit_summary = [
            ("Generated at", datetime.now(UTC).isoformat(timespec="seconds")),
            ("gMeterPy version", __version__),
            ("Station", station or "Unspecified"),
            ("Method", results.method_name),
            ("Polynomial degree", model.degree),
            ("Data used", usage),
            (
                "Residual SD",
                f"{results.residual_sd_ugal:.2f} uGal ({degrees_of_freedom:.0f} residual {degree_label} of freedom)",
            ),
            ("Excluded sets", exclusion_summary),
        ]
        if results.weighted:
            fit_summary.append(
                (
                    "Reduced chi-square",
                    f"{results.regression.ssr / results.degrees_of_freedom:.6g}",
                )
            )
        if results.weighted:
            fit_summary.extend(
                [
                    ("Design rank", results.regression.model.rank),
                    (
                        "Condition (raw / scaled)",
                        f"{results.regression.condition_number:.5g} / {results.scaled_condition:.5g}",
                    ),
                ]
            )
        f.write("Fit summary:\n" + 12 * "*" + "\n")
        for label, value in fit_summary:
            f.write(f"{label:<28} {value}\n")
        f.write("\n")

        if review is not None:
            meta = review.provenance
            f.write("Reproducibility:\n")
            f.write(f"Input file: {meta['input']}\nSHA-256: {meta['sha256']}\n")
            f.write(
                "Columns: "
                + ", ".join(f"{key}={value}" for key, value in meta["columns"].items())
                + "\n"
            )
            f.write(
                f"Units: heights={meta['height_unit']}, gravity={meta['gravity_unit']}\n"
            )
            f.write(f"Reference height: {meta['reference_height_m']:g} m\n")
            if "weighting" in meta:
                weight = meta["weighting"]
                if "file" in weight:
                    f.write(
                        f"Level covariance: {weight['file']}\nCovariance SHA-256: {weight['sha256']}\n"
                    )
                else:
                    f.write(
                        "Level uncertainty columns: "
                        + ", ".join(weight["columns"])
                        + "\n"
                    )
                f.write(
                    "Absolute level uncertainties. Parameter covariance is not rescaled by residual variance.\n"
                )
            f.write(f"Command: {meta['command']}\n")
            for line in review_lines(review):
                f.write(line + "\n")
            f.write("\n")
        f.write("Transfer model:\n" + 15 * "*" + "\n")
        coefficient_names = [f"a{k}" for k in range(model.degree + 1)]
        height_powers = ["1"]
        height_powers.extend(f"h^{k}" for k in range(1, model.degree + 1))
        polynomial_terms = ["a0"]
        polynomial_terms.extend(
            f"{name}*{power}"
            for name, power in zip(
                coefficient_names[1:], height_powers[1:], strict=True
            )
        )
        difference_terms = ["0"]
        difference_terms.extend(f"h2^{k} - h1^{k}" for k in range(1, model.degree + 1))
        covariance_rows = ",\n".join(f"    {row}" for row in covariance.tolist())
        f.write(
            "Use heights in metres.\n"
            "Gravity differences and uncertainties are in uGal.\n\n"
            "Gravity difference\n"
            f"  a = [{', '.join(coefficient_names)}]^T\n"
            f"  h = [{', '.join(height_powers)}]  (height vector)\n"
            f"  g(h) = {' + '.join(polynomial_terms)} = h @ a\n"
            f"  d = [{', '.join(difference_terms)}]\n"
            "  delta_g = g(h2) - g(h1) = d @ a\n\n"
            "Standard uncertainty (k = 1)\n"
            "  u(delta_g) = sqrt(d @ C @ d^T)\n"
            "  These uncertainties treat the transfer heights as exact.\n\n"
        )
        f.write(_transfer_diagnostics(model, observed_min, observed_max))
        f.write(
            "Full-precision coefficients and covariance\n"
            "a0 is fixed at 0.\n"
            f"a and the rows and columns of C follow the order [{', '.join(coefficient_names)}].\n"
            f"a = {coefficients.tolist()}\n"
            f"C = [\n{covariance_rows}\n]\n\n"
        )

        if include_full_fit:
            set_ids = observations.groupby("set_id").size().index
            offset_names = {f"offset[run={run}]": f"offset[{run}]" for run in set_ids}
            parameter_order = [*coefficient_names[1:], *offset_names]
            parameter_table = (
                results.parameter_summary()
                .loc[parameter_order, ["Coef.", "Std.Err.", "Unit"]]
                .rename(columns={"Coef.": "Estimate", "Std.Err.": "Std. err."})
            )
            reference_heights = results.reference_heights.reindex(set_ids).dropna()
            offset_labels = offset_names | {
                f"offset[run={run}]": f"offset[{run}, {height:z.3f} m]"
                for run, height in reference_heights.items()
            }
            parameter_table = (
                parameter_table.rename(index=offset_labels)
                .rename_axis("Parameter")
                .reset_index()
            )
            f.write("Full fit:\n" + 9 * "*" + "\n")
            f.write(
                "Offset labels give the set ID and reference height where available.\n"
                + parameter_table.to_string(index=False, float_format="{:z.3f}".format)
                + "\n\n"
            )
            covariance_table = (
                results.parameter_covariance.loc[parameter_order, parameter_order]
                .rename(index=offset_names, columns=offset_names)
                .rename_axis("Parameter")
                .reset_index()
            )
            f.write(
                "Full covariance matrix\n"
                "Entries use products of parameter units.\n"
                + covariance_table.to_string(index=False, float_format=str)
                + "\n\n"
            )

        if data is not None:
            data_table = data
            if len(data):
                populated = data.notna().any(axis="index")
                if source_columns is not None:
                    populated |= data.columns.isin(source_columns.values())
                data_table = data.loc[:, populated]
            f.write("Data:\n" + 5 * "*" + "\n")
            if excluded_sets:
                f.write("Original input ties, including excluded sets.\n")
            if source_columns is not None:
                f.write(
                    "Input columns  "
                    + ", ".join(
                        f"{field}={name}" for field, name in source_columns.items()
                    )
                    + "\n"
                )
                f.write(f"Input units  heights={height_unit}, gravity={gravity_unit}\n")
                rows = pd.Series(range(1, len(data) + 1), name="Row")
                data_table = pd.concat(
                    [rows, data_table.reset_index(drop=True)], axis="columns"
                )
            f.write(
                data_table.to_string(index=False, na_rep="", float_format=str) + "\n\n"
            )


def _transfer_diagnostics(
    model: PolynomialVerticalGravity,
    lower_height: float,
    upper_height: float,
) -> str:
    """Format the model's behavior over the fitted interval."""
    lower, upper = lower_height * u.m, upper_height * u.m

    maximum = model.max_transfer_uncertainty(lower, upper)
    transfer_summary = "Optimization failed"
    if maximum is not None:
        uncertainty, start, end = maximum
        transfer_summary = f"{uncertainty.to_value(u.uGal):.4g} uGal"
        if uncertainty.value > 0:
            transfer_summary += (
                f" from {start.to_value(u.m):z.3f} to {end.to_value(u.m):z.3f} m"
            )

    maximum_to_zero = model.max_transfer_uncertainty(lower, upper, destination=0 * u.m)
    assert maximum_to_zero is not None
    uncertainty, start, _ = maximum_to_zero
    zero_transfer_summary = f"{uncertainty.to_value(u.uGal):.4g} uGal"
    if uncertainty.value > 0:
        zero_transfer_summary += f" from {start.to_value(u.m):z.3f} m"

    gradients, _ = model.gradient_range(lower, upper)
    minimum, maximum_gradient = gradients.to_value(u.uGal / u.m)
    gradient_range = (
        f"{minimum:.4g} uGal/m (constant)"
        if minimum == maximum_gradient
        else f"{minimum:.4g} to {maximum_gradient:.4g} uGal/m"
    )

    secant, _ = model.mean_gradient(lower, upper)
    departure_summary = "0 uGal"
    if model.degree > 1:
        departure, height = model.max_secant_departure(lower, upper)
        departure_summary = (
            f"{departure.to_value(u.uGal):+.4g} uGal at {height.to_value(u.m):z.3f} m"
        )

    metrics = [
        ("Fitted height domain", f"{lower_height:z.3f} to {upper_height:z.3f} m"),
        ("Max transfer uncertainty", transfer_summary),
        ("Max transfer uncertainty to 0.000 m", zero_transfer_summary),
        ("Fitted gradient range", gradient_range),
        ("Reference gradient", f"{secant.to_value(u.uGal / u.m):.4g} uGal/m"),
        ("Largest departure from secant", departure_summary),
    ]
    return (
        "Model behaviour (in domain, except transfer to 0.000 m)\n"
        + "".join(f"{label:<35}  {value}\n" for label, value in metrics)
        + "\n"
    )


def gradient_line(row: dict) -> str:
    height = (
        f"{row['height_m']:g}"
        if "height_m" in row
        else f"{row['from_m']:g} to {row['to_m']:g}"
    )
    warning = " (extrapolated)" if row["extrapolated"] else ""
    return (
        f"  {height} m: {row['gradient_ugal_per_m']:+.3f} +/- "
        f"{row['standard_uncertainty_ugal_per_m']:.3f} uGal/m{warning}"
    )


def review_lines(review: Review, *, width: int = 120) -> list[str]:
    lines = []
    for title, rows in [
        ("Local gradients", review.gradients),
        ("Mean gradients", review.mean_gradients),
    ]:
        if rows:
            lines.extend(["", title + " (estimate +/- standard uncertainty)"])
            lines.extend(gradient_line(row) for row in rows)
    comparison = review.comparison
    predictions = review.predictions
    if comparison:
        lines.extend(comparison_lines(comparison, review.result.fitted_model.degree))
    if predictions is not None:
        lines.extend(
            [
                "",
                "Gravity transfers",
                "  From (m)    To (m)    Change (uGal)    Std. unc. (uGal)",
            ]
        )
        for row in predictions.itertuples():
            warning = "  Warning: extrapolation" if row.extrapolated else ""
            lines.append(
                f"  {row.h1:8g}  {row.h2:8g}  {row.gravity_difference:+15.2f}  {row.gravity_difference_uncertainty:18.2f}{warning}"
            )
    if review.set_summary:
        key_width = max(3, max(len(str(row["set_id"])) for row in review.set_summary))
        influence = review.omissions is not None
        header = f"  {'Set':<{key_width}}  Ties  Levels  Range (m)       RMS (uGal)"
        if influence:
            header += "  Shift (uGal)  Max |shift|/u"
        compact = len(header) > width
        heading = "Measurement sets"
        rows = review.set_summary
        if influence:
            heading += " | Leave-one-set-out transfers to 0 m"
            rows = sorted(
                rows,
                key=lambda r: (
                    r["transfer_ratio"] is None,
                    -(r["transfer_ratio"] or 0),
                ),
            )
        lines.extend(["", heading])
        if not compact:
            lines.append(header)
        for row in rows:
            low, high = row["height_range_m"]
            span = f"{low:.3f}-{high:.3f}"
            if compact:
                lines.extend(
                    [
                        f"  {row['set_id']}  {row['ties']} tie{'s' if row['ties'] != 1 else ''}, {row['levels']} levels",
                        f"    {span} m, RMS {row['rms_residual_ugal']:.3f} uGal",
                    ]
                )
            else:
                lines.append(
                    f"  {row['set_id']!s:<{key_width}}  {row['ties']:4}  {row['levels']:6}  {span:<14}  {row['rms_residual_ugal']:10.3f}"
                )
            if influence:
                shift = (
                    "--"
                    if row["transfer_shift_ugal"] is None
                    else f"{row['transfer_shift_ugal']:+.2f}"
                )
                ratio = (
                    "--"
                    if row["transfer_ratio"] is None
                    else f"{row['transfer_ratio']:.2f}"
                )
                if compact:
                    lines.append(f"    Shift {shift} uGal, max |shift|/u {ratio}")
                else:
                    lines[-1] += f"  {shift:>12}  {ratio:>13}"
    lines.extend(omission_lines(review))
    return lines


def omission_lines(review: Review) -> list[str]:
    """Show the signed shift at the largest standardized change for each set."""
    rows = review.omissions
    if rows is None:
        return []
    low, high = review.result.fitted_height_range
    warning = "" if low <= 0 <= high else " (extrapolated)"
    lines = []
    if not review.set_summary:
        rows = rows.sort_values("transfer_ratio", ascending=False, kind="stable")
        width = max(3, rows.omitted_set_id.astype(str).str.len().max())
        lines.extend(
            [
                "",
                f"Leave-one-set-out transfers to 0 m{warning}",
                f"  {'Set':<{width}}  From (m)  Shift (uGal)  Max |shift|/u",
            ]
        )
        for row in rows.itertuples():
            height = f"{row.h1:.3f}" if pd.notna(row.h1) else "--"
            shift = (
                f"{row.transfer_shift:+z.2f}" if pd.notna(row.transfer_shift) else "--"
            )
            ratio = (
                f"{row.transfer_ratio:.2f}" if pd.notna(row.transfer_ratio) else "--"
            )
            lines.append(
                f"  {row.omitted_set_id!s:<{width}}  {height:>8}  {shift:>12}  {ratio:>13}"
            )
    elif warning:
        lines.append("  Transfer to 0 m is extrapolated.")
    lines.append(
        "  Shift at peak |shift|/u, where u is the primary transfer standard uncertainty."
    )
    if (rows.h1.eq(0) & rows.transfer_ratio.notna()).any():
        lines.append(
            "  At 0 m the ratio is the limit as the starting height approaches zero."
        )
    for row in rows.itertuples():
        if row.fit_error:
            lines.append(f"  Set {row.omitted_set_id}: {row.fit_error}")
        elif pd.isna(row.transfer_ratio):
            lines.append(
                f"  Set {row.omitted_set_id}: ratio unavailable. Shift shown at maximum absolute change."
            )
        elif row.refit_extrapolated and not row.full_fit_extrapolated:
            lines.append(
                f"  Set {row.omitted_set_id}: transfer extrapolated after omission."
            )
    return lines


def comparison_lines(rows, selected):
    """Show candidate metrics without changing the primary model."""

    def fmt(value, spec=".2f"):
        return "--" if value is None else format(value, spec)

    score = "aic" if "aic" in rows[0] else "aicc"
    delta = "delta_" + score
    label = "AIC" if score == "aic" else "AICc"
    lines = [
        "",
        "Model comparison",
        f"  Degree    Residual SD (uGal)    df      {label}    d{label}   Weight",
    ]
    for row in rows:
        if "error" in row:
            lines.append(f"  {row['degree']:6}    {row['error']}")
            continue
        marker = " *" if row[delta] == 0 else ""
        lines.append(
            f"  {row['degree']:6}    {row['residual_sd_ugal']:18.2f}  {row['residual_df']:4}  "
            f"{fmt(row[score]):>8}  {fmt(row[delta]):>7}  {fmt(row['akaike_weight'], '.3f'):>7}{marker}"
        )
    if any(row[score] is not None for row in rows):
        lines.append(f"  * Lowest {label}. Weights use scored candidates only.")
    lines.append(f"  Selected degree: {selected}.  -- means unavailable.")
    fitted = [row for row in rows if row["rank"] is not None]
    if fitted:
        lines.extend(
            ["", "  Degree   Rank   Condition no.    Scaled   Max transfer u (uGal)"]
        )
        for row in fitted:
            lines.append(
                f"  {row['degree']:6}   {row['rank']:4}   {fmt(row['condition_number'], '.4g'):>13}  {fmt(row['scaled_condition_number'], '.4g'):>8}   {fmt(row['max_transfer_uncertainty_ugal'], '.4g'):>21}"
            )
    return lines
