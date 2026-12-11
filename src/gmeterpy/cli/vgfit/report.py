"""Plain-text reporting for the vgfit command."""

from collections.abc import Hashable, Mapping
from datetime import UTC, datetime
from os import PathLike

import numpy as np
import pandas as pd

import gmeterpy.units as u
from gmeterpy import __version__
from gmeterpy.models.vgg import FloatingGravityFitResults, PolynomialVerticalGravity

from .analysis import Review
from .input import resolve_columns
from .tables import gradient_line, quality_lines, review_lines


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
    held_out_ties: pd.DataFrame | None = None,
    held_out_transfers: pd.DataFrame | None = None,
    review_note: str | None = None,
    exclusion_reasons: Mapping[Hashable, str] | None = None,
    include_full_fit: bool = True,
    brief: bool = False,
    readable: bool = False,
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
    held_out_ties : pandas.DataFrame, optional
        Tie prediction table returned as the second item by
        ``FloatingGravityFit.leave_one_set_out()``. Supplies fitted height
        coverage after each omission.
    held_out_transfers : pandas.DataFrame, optional
        First table returned by leave-one-set-out for the domain test or
        a single transfer pair.
    review_note : str, optional
        Reviewer comments shown in the Review note section.
    exclusion_reasons : mapping, optional
        Reasons keyed by excluded set ID, shown in the fit summary.
    review : Review, optional
        CLI provenance and requested gradient and measurement-set tables.
    readable : bool, optional
        Use numbered sections and a leading model table.
    brief : bool, optional
        Stop after summary, requested diagnostics and coefficient estimates.
    include_full_fit : bool, optional
        Include the parameter table and full regression covariance. Defaults to True.

    Notes
    -----
    The fit summary includes the report generation time in UTC and lists
    excluded sets and their reasons. Reviewer notes and
    leave-one-set-out results have their own sections when available.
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
    reasons = exclusion_reasons or {}
    for set_id in reasons:
        if set_id not in excluded_sets:
            raise ValueError(
                f"An exclusion reason requires a manually excluded set: {set_id!r}"
            )
    observed_min, observed_max = results.fitted_height_range

    model = results.fitted_model
    coefficients = model.coefficients
    covariance = model.covariance
    if covariance is None:
        raise ValueError("Coefficient covariance is required to report uncertainty")
    held_out_check = ""
    if held_out_ties is not None or held_out_transfers is not None:
        held_out_check = _held_out_diagnostics(
            results,
            held_out_ties,
            held_out_transfers,
        )

    note = (review_note or "").strip()
    with open(path, "w", encoding="utf-8") as f:
        section_number = 0

        def heading(title, classic):
            nonlocal section_number
            if readable:
                section_number += 1
                f.write(f"{section_number}. {title.upper()}\n" + "-" * 72 + "\n")
            else:
                f.write(classic)

        if readable:
            f.write("VERTICAL GRAVITY FIT\n" + "=" * 72 + "\n\n")
        else:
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
        if readable or results.weighted:
            fit_summary.extend(
                [
                    ("Design rank", results.regression.model.rank),
                    (
                        "Condition (raw / scaled)",
                        f"{results.regression.condition_number:.5g} / {results.scaled_condition:.5g}",
                    ),
                ]
            )
        heading("Fit summary", "Fit summary:\n" + 12 * "*" + "\n")
        for label, value in fit_summary:
            f.write(f"{label:<28} {value}\n")
        for set_id in excluded_sets:
            reason = reasons.get(set_id, "").strip()
            if reason:
                f.write(f"  Set {set_id}: {reason}\n")
        f.write("\n")

        if readable:
            heading("Gravity model", "")
            terms = ["a1 h"] + [f"a{k} h^{k}" for k in range(2, model.degree + 1)]
            f.write("g(h) = " + " + ".join(terms) + "   (h in m, g in uGal, a0 = 0)\n")
            f.write(f"Fitted heights: {observed_min:g} to {observed_max:g} m\n\n")
            f.write(
                f"{'Parameter':<14}{'Estimate':>16}{'Std. uncertainty':>20}    Unit\n"
            )
            for order, value in enumerate(coefficients[1:], 1):
                unit = "uGal/m" if order == 1 else f"uGal/m^{order}"
                sigma = np.sqrt(covariance[order, order])
                f.write(f"{'a' + str(order):<14}{value:16.6f}{sigma:20.6f}    {unit}\n")
            if review is not None and review.reference_gradient not in review.gradients:
                f.write(
                    "\nReference gradient:"
                    + gradient_line(review.reference_gradient)
                    + "\n"
                )
            f.write("\n")

        if review is not None:
            meta = review.provenance
            requested = review_lines(review)
            if readable and requested:
                heading("Requested results", "")
                f.write("\n".join(requested).lstrip("\n") + "\n\n")
            if review.quality:
                heading("Quality assessment", "Quality assessment:\n")
                f.write("\n".join(quality_lines(review)) + "\n\n")
            heading("Reproducibility", "Reproducibility:\n")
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
            if not readable:
                for line in requested:
                    f.write(line + "\n")
            f.write("\n")
        if note:
            heading("Review note", "Review note:\n" + 12 * "*" + "\n")
            f.write(f"{note}\n\n")
        if held_out_check:
            heading(
                "Leave-one-set-out test", "Leave-one-set-out test:\n" + 23 * "*" + "\n"
            )
            f.write(held_out_check + "\n")

        if brief and readable:
            return
        if brief:
            f.write(f"Fitted heights: {observed_min:.3f} to {observed_max:.3f} m\n")
            f.write(
                "Coefficients (estimate +/- standard uncertainty, a0 fixed at zero)\n"
            )
            for order, value in enumerate(coefficients[1:], 1):
                unit = "uGal/m" if order == 1 else f"uGal/m^{order}"
                sigma = np.sqrt(covariance[order, order])
                f.write(f"  a{order}: {value:.6g} +/- {sigma:.6g} {unit}\n")
            if review is not None:
                f.write(
                    "Reference gradient:"
                    + gradient_line(review.reference_gradient)
                    + "\n"
                )
            return

        heading("Transfer model", "Transfer model:\n" + 15 * "*" + "\n")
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
            heading("Full fit", "Full fit:\n" + 9 * "*" + "\n")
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
            heading("Input observations", "Data:\n" + 5 * "*" + "\n")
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


def _held_out_diagnostics(
    results: FloatingGravityFitResults,
    held_out_ties: pd.DataFrame | None,
    held_out_transfers: pd.DataFrame | None,
) -> str:
    """Compare omission shifts and show the consequences of flagged omissions."""
    lines = [
        "Omit each set in turn, refit, and compare the transfer.",
        "",
        "Exclude a set only for a documented measurement problem!",
        "Compare the transfer uncertainty with your measurement requirements.",
    ]
    set_ids = results.observations.set_id.unique()
    fitted_height_range = results.fitted_height_range
    if held_out_transfers is None or held_out_transfers.empty:
        lines.extend(
            ["", "Transfer test unavailable. Supply two distinct transfer heights."]
        )
        return "\n".join(lines) + "\n"
    domain_test = "transfer_ratio" in held_out_transfers
    if not domain_test and len(held_out_transfers[["h1", "h2"]].drop_duplicates()) != 1:
        raise ValueError("The leave-one-set-out report requires a single transfer pair")

    transfers = {row.omitted_set_id: row for row in held_out_transfers.itertuples()}
    baseline = next(iter(transfers.values()))
    displayed_tolerance = tolerance = np.nan
    has_tolerance = False
    if domain_test:
        lower, upper = fitted_height_range
        extrapolation = "" if lower <= 0 <= upper else " (extrapolated)"
        lines.extend(
            [
                "",
                f"Transfers from [{lower:z.3f}, {upper:z.3f}] m to 0.000 m{extrapolation}",
                "",
                "Shift is the refitted transfer minus the primary transfer.",
                "Primary u and Refit u are the transfer standard uncertainties.",
                "Each row shows the height where |shift| / primary std. unc. is largest.",
                "Flag if the ratio exceeds 1.",
            ]
        )
        if not held_out_transfers.transfer_ratio.notna().any():
            lines.append("Automatic tolerance unavailable.")
    else:
        extrapolation = " (extrapolated)" if baseline.full_fit_extrapolated else ""
        lines.extend(
            [
                "",
                f"Transfer from {baseline.h1:z.3f} to {baseline.h2:z.3f} m{extrapolation}",
            ]
        )
        full_fit = getattr(baseline, "full_fit_delta_g", np.nan)
        full_fit_uncertainty = getattr(baseline, "full_fit_uncertainty", np.nan)
        tolerance = getattr(baseline, "transfer_tolerance", full_fit_uncertainty)
        automatic = getattr(
            baseline,
            "transfer_tolerance_automatic",
            not hasattr(baseline, "transfer_tolerance"),
        )
        has_tolerance = pd.notna(tolerance) and np.isfinite(tolerance) and tolerance > 0
        if pd.notna(full_fit):
            fit_sets = "retained sets" if results.excluded_set_ids else "all sets"
            correction = f"Primary fit ({fit_sets}) gives {full_fit:+z.2f}"
            if pd.notna(full_fit_uncertainty):
                correction += f" +/- {full_fit_uncertainty:.2f}"
            lines.append(correction + " uGal")
        lines.extend(
            [
                "",
                "Shift is the refitted transfer minus the primary transfer.",
                "Std. unc. is the refitted transfer uncertainty.",
            ]
        )
        displayed_tolerance = np.nan
        if has_tolerance:
            threshold = f"{tolerance:.2f}"
            if automatic and float(threshold) == 0:
                threshold = f"{tolerance:.2g}"
            elif not automatic and float(threshold) != tolerance:
                threshold = str(tolerance)
            displayed_tolerance = float(threshold)
            basis = " (primary transfer std. unc.)" if automatic else ""
            lines.append(f"Flag if |shift| > {threshold} uGal{basis}")
        else:
            lines.append("Automatic tolerance unavailable.")

    domains = {}
    bounds = ["refit_height_min", "refit_height_max"]
    if held_out_ties is not None and set(bounds).issubset(held_out_ties.columns):
        unique_ties = held_out_ties.drop_duplicates("set_id").set_index("set_id")
        domains = dict(
            zip(
                unique_ties.index,
                unique_ties[bounds].itertuples(index=False, name=None),
                strict=True,
            )
        )
    rows = []
    coverage_changes: dict[Hashable, list[tuple[str, str]]] = {}
    primary_domain = tuple(f"{height:z.3f}" for height in fitted_height_range)
    available = []
    flagged_sets = set()
    unavailable_reasons = []
    rounding_matters = False
    zero_height_limit = False
    columns = (
        ("Set", "From (m)", "Shift", "Primary u", "Refit u", "Ratio", "Flagged")
        if domain_test
        else ("Set", "Shift", "Std. unc.", "Flagged")
    )
    for set_id in set_ids:
        transfer = transfers.get(set_id)
        shift = getattr(transfer, "transfer_shift", np.nan)
        if pd.isna(shift) or not np.isfinite(shift):
            rows.append((str(set_id), *("--",) * (len(columns) - 2), ""))
            reason = getattr(transfer, "fit_error", None)
            if pd.notna(reason):
                unavailable_reasons.append(f"Set {set_id}: {reason}")
            continue
        available.append(transfer)
        flag = getattr(transfer, "transfer_tolerance_exceeded", None)
        flagged = (domain_test or has_tolerance) and (
            bool(flag) if pd.notna(flag) else has_tolerance and abs(shift) > tolerance
        )
        displayed_shift = f"{shift:+z.2f}"
        if domain_test:
            ratio = transfer.transfer_ratio
            displayed_ratio = f"{ratio:.2f}" if pd.notna(ratio) else "--"
            if pd.notna(ratio):
                rounding_matters |= (float(displayed_ratio) > 1) != flagged
                zero_height_limit |= transfer.h1 == 0
        elif has_tolerance:
            rounding_matters |= (
                abs(float(displayed_shift)) > displayed_tolerance
            ) != flagged
        if flagged:
            flagged_sets.add(set_id)
        changes = []
        domain = domains.get(set_id)
        if domain is not None and all(np.isfinite(domain)):
            lower, upper = (f"{height:z.3f}" for height in domain)
            if (lower, upper) != primary_domain:
                before_low, before_high = primary_domain
                changes.append(
                    (
                        "Fitted height range",
                        f"[{before_low}, {before_high}] -> [{lower}, {upper}] m",
                    )
                )
        if (
            domain_test
            and domain is not None
            and (transfer.h1 < domain[0] or transfer.h1 > domain[1])
        ):
            changes.append(
                (
                    "Transfer start",
                    f"{transfer.h1:z.3f} m (extrapolated after omission)",
                )
            )
        elif transfer.refit_extrapolated and not transfer.full_fit_extrapolated:
            changes.append(("Transfer coverage", "Extrapolated after omission"))
        if changes:
            coverage_changes[set_id] = changes
        uncertainty = getattr(transfer, "refit_uncertainty", np.nan)
        displayed_uncertainty = (
            f"{uncertainty:.2f}" if np.isfinite(uncertainty) else "--"
        )
        flag_marker = "*" if flagged else ""
        if domain_test:
            primary_u = transfer.full_fit_uncertainty
            rows.append(
                (
                    str(set_id),
                    f"{transfer.h1:z.3f}",
                    displayed_shift,
                    f"{primary_u:.2f}" if np.isfinite(primary_u) else "--",
                    displayed_uncertainty,
                    displayed_ratio,
                    flag_marker,
                )
            )
        else:
            rows.append(
                (str(set_id), displayed_shift, displayed_uncertainty, flag_marker)
            )

    missing_count = len(set_ids) - len(available)
    if rounding_matters:
        lines.append("Compared before rounding.")
    if zero_height_limit:
        lines.append(
            "At a starting height of exactly zero, the ratio is its limit as height approaches zero."
        )

    widths = [max(map(len, column)) for column in zip(columns, *rows, strict=True)]
    lines.extend(["", "If omitted (uGal)"])
    for set_label, *values, flag in (columns, *rows):
        numbers = "  ".join(
            f"{value:>{width}}"
            for value, width in zip(values, widths[1:-1], strict=True)
        )
        lines.append(
            f"{set_label:<{widths[0]}}  {numbers}  {flag:^{widths[-1]}}".rstrip()
        )
    if missing_count:
        lines.extend(
            [
                "",
                f"Test incomplete. Shifts available for {len(available)} of {len(set_ids)} sets.",
            ]
        )
        lines.extend(f"  {message}" for message in unavailable_reasons)

    largest_set = None
    largest_label = ""
    if available and not flagged_sets:
        scored = [
            row for row in available if pd.notna(getattr(row, "transfer_ratio", np.nan))
        ]
        if scored:
            largest = max(
                scored, key=lambda row: (row.transfer_ratio, abs(row.transfer_shift))
            )
            largest_label = "largest ratio"
        else:
            largest = max(available, key=lambda row: abs(row.transfer_shift))
            largest_label = "largest shift"
        largest_set = largest.omitted_set_id
    show_maxima = domain_test and "full_fit_max_uncertainty" in held_out_transfers
    if available and show_maxima:
        lines.extend(
            ["", "Maximum uncertainties use the primary height range for both fits."]
        )
    for omission in available:
        set_id = omission.omitted_set_id
        flagged = set_id in flagged_sets
        changes = coverage_changes.get(set_id, [])
        if flagged or changes or set_id == largest_set:
            if show_maxima:
                coverage = dict(changes)
                changes = []
                refit_domain = domains.get(set_id)
                if refit_domain is not None and all(np.isfinite(refit_domain)):
                    before_low, before_high = primary_domain
                    comparison = coverage.get(
                        "Fitted height range", f"[{before_low}, {before_high}] m"
                    )
                    if "Transfer start" in coverage or "Transfer coverage" in coverage:
                        comparison += " (transfer extrapolated after omission)"
                    changes.append(("Fitted height range", comparison))
            lines.extend(
                _omission_details(
                    omission,
                    changes,
                    qualifier=largest_label if set_id == largest_set else "",
                    show_maxima=show_maxima,
                )
            )
    return "\n".join(lines) + "\n"


def _omission_details(
    omission,
    coverage_changes: list[tuple[str, str]],
    *,
    qualifier: str,
    show_maxima: bool,
) -> list[str]:
    """Show how omitting a set changes the model and transfer."""
    effects = coverage_changes.copy()
    if show_maxima:
        for suffix, label in (
            ("", "Max unc. within range"),
            ("_to_zero", "Max unc. to 0.000 m"),
        ):
            before = getattr(omission, f"full_fit_max_uncertainty{suffix}")
            after = getattr(omission, f"refit_max_uncertainty{suffix}")
            before_text = f"{before:.2f}" if pd.notna(before) else "unavailable"
            after_text = f"{after:.2f}" if pd.notna(after) else "unavailable"
            unit = " uGal" if pd.notna(before) or pd.notna(after) else ""
            effects.append((label, f"{before_text} -> {after_text}{unit}"))
    else:
        full_fit = getattr(omission, "full_fit_delta_g", np.nan)
        refit = getattr(omission, "refit_delta_g", np.nan)
        if pd.notna(full_fit) and pd.notna(refit):
            effects.append(
                (
                    "Transfer correction",
                    f"{full_fit:+z.2f} -> {refit:+z.2f} uGal ({refit - full_fit:+z.2f} uGal)",
                )
            )
        full_fit_uncertainty = getattr(omission, "full_fit_uncertainty", np.nan)
        refit_uncertainty = getattr(omission, "refit_uncertainty", np.nan)
        if pd.notna(full_fit_uncertainty) and pd.notna(refit_uncertainty):
            effects.append(
                (
                    "Transfer uncertainty",
                    f"{full_fit_uncertainty:.2f} -> {refit_uncertainty:.2f} uGal"
                    f" ({refit_uncertainty - full_fit_uncertainty:+z.2f} uGal)",
                )
            )
    if not effects:
        return []
    suffix = f" ({qualifier})" if qualifier else ""
    lines = ["", f"If omitted: Set {omission.omitted_set_id}{suffix}"]
    lines.extend(f"  {label:<21}  {value}" for label, value in effects)
    return lines
