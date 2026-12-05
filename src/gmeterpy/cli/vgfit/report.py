"""Plain-text reporting for the vgfit command."""

from collections.abc import Hashable, Mapping
from datetime import UTC, datetime
from os import PathLike

import numpy as np
import pandas as pd

import gmeterpy.units as u
from gmeterpy import __version__
from gmeterpy.models.vgg import FloatingGravityFitResults, PolynomialVerticalGravity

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
    held_out_ties: pd.DataFrame | None = None,
    held_out_transfers: pd.DataFrame | None = None,
    review_note: str | None = None,
    exclusion_reasons: Mapping[Hashable, str] | None = None,
    full_covariance: bool = False,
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
        First table returned by leave-one-set-out for a single transfer pair.
    review_note : str, optional
        Reviewer comments shown in the Review note section.
    exclusion_reasons : mapping, optional
        Reasons keyed by excluded set ID, shown in the fit summary.
    full_covariance : bool, optional
        Include the full regression covariance as an appendix.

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
    number_of_ties = len(observations) - number_of_sets
    set_label = "set" if number_of_sets == 1 else "sets"
    degrees_of_freedom = results.degrees_of_freedom
    degree_label = "degree" if degrees_of_freedom == 1 else "degrees"
    excluded_sets = results.excluded_set_ids
    reasons = exclusion_reasons or {}
    for set_id in reasons:
        if set_id not in excluded_sets:
            raise ValueError(
                f"An exclusion reason requires a manually excluded set: {set_id!r}"
            )
    observed_min, observed_max = results.fitted_height_range
    offset_min_heights = observations.groupby("set_id").h.min()
    offset_names = {
        f"offset[run={run}]": f"offset[{run}]" for run in offset_min_heights.index
    }

    model = results.fitted_model
    coefficients = model.coefficients
    covariance = model.covariance
    if covariance is None:
        raise ValueError("Coefficient covariance is required to report uncertainty")
    transfer_diagnostics = _transfer_diagnostics(model, observed_min, observed_max)
    held_out_check = ""
    if held_out_ties is not None or held_out_transfers is not None:
        held_out_check = _held_out_diagnostics(
            results,
            held_out_ties,
            held_out_transfers,
        )

    note = (review_note or "").strip()
    with open(path, "w", encoding="utf-8") as f:
        f.write("Vertical gravity fit report\n\n")
        fit_summary = [
            ("Generated at", datetime.now(UTC).isoformat(timespec="seconds")),
            ("gMeterPy version", __version__),
            ("Station", station or "Unspecified"),
            ("Method", results.method_name),
            ("Polynomial degree", model.degree),
            ("Data used", f"{number_of_ties} ties in {number_of_sets} {set_label}"),
            (
                "Residual SD",
                f"{results.s0:.2f} uGal ({degrees_of_freedom:.0f} residual {degree_label} of freedom)",
            ),
            ("Excluded sets", len(excluded_sets)),
        ]
        f.write("Fit summary:\n" + 12 * "*" + "\n")
        for label, value in fit_summary:
            f.write(f"{label:<28} {value}\n")
        for set_id in excluded_sets:
            reason = reasons.get(set_id, "").strip() or "Unspecified reason"
            f.write(f"  Set {set_id}: {reason}\n")
        f.write("\n")

        if note:
            f.write("Review note:\n" + 12 * "*" + f"\n{note}\n\n")
        if held_out_check:
            f.write("Leave-one-set-out test:\n" + 23 * "*" + "\n")
            f.write(held_out_check + "\n")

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
        f.write(transfer_diagnostics)
        f.write(
            "Full-precision coefficients and covariance\n"
            "a0 is fixed at 0.\n"
            f"a and the rows and columns of C follow the order [{', '.join(coefficient_names)}].\n"
            f"a = {coefficients.tolist()}\n"
            f"C = [\n{covariance_rows}\n]\n\n"
        )

        parameter_order = [*coefficient_names[1:], *offset_names]
        parameter_table = (
            results.parameter_summary()
            .loc[parameter_order, ["Coef.", "Std.Err.", "Unit"]]
            .rename(columns={"Coef.": "Estimate", "Std.Err.": "Std. err."})
        )
        offset_labels = {
            f"offset[run={run}]": f"offset[{run}, {height:.4g} m]"
            for run, height in offset_min_heights.items()
        }
        parameter_table = (
            parameter_table.rename(index=offset_labels)
            .rename_axis("Parameter")
            .reset_index()
        )
        f.write("Full fit:\n" + 9 * "*" + "\n")
        f.write(
            "Offset labels give the set ID and minimum measured height.\n"
            + parameter_table.to_string(index=False, float_format="{:z.3f}".format)
            + "\n\n"
        )
        if data is not None:
            data_table = data
            if len(data):
                populated = data.notna().any(axis="index")
                if source_columns is not None:
                    populated |= data.columns.isin(source_columns.values())
                data_table = data.loc[:, populated]
            f.write("Data:\n")
            f.write(5 * "*" + "\n")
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
                f.write(
                    f"Input heights ({source_columns['h1']}, {source_columns['h2']}) in {height_unit}. "
                    f"Gravity differences ({source_columns['delta_g']}) in {gravity_unit}.\n"
                )
                rows = pd.Series(range(1, len(data) + 1), name="Row")
                data_table = pd.concat(
                    [rows, data_table.reset_index(drop=True)], axis="columns"
                )
            f.write(
                data_table.to_string(index=False, na_rep="", float_format=str) + "\n\n"
            )

        if full_covariance:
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
                f" from {start.to_value(u.m):.4g} to {end.to_value(u.m):.4g} m"
            )

    maximum_to_zero = model.max_transfer_uncertainty(lower, upper, destination=0 * u.m)
    assert maximum_to_zero is not None
    uncertainty, start, _ = maximum_to_zero
    zero_transfer_summary = f"{uncertainty.to_value(u.uGal):.4g} uGal"
    if uncertainty.value > 0:
        zero_transfer_summary += f" from {start.to_value(u.m):.4g} m"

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
            f"{departure.to_value(u.uGal):+.4g} uGal at {height.to_value(u.m):.4g} m"
        )

    metrics = [
        ("Fitted height domain", f"{lower_height:.4g} to {upper_height:.4g} m"),
        ("Max transfer uncertainty", transfer_summary),
        ("Max transfer uncertainty to 0 m", zero_transfer_summary),
        ("Fitted gradient range", gradient_range),
        ("Reference secant gradient", f"{secant.to_value(u.uGal / u.m):.4g} uGal/m"),
        ("Largest departure from secant", departure_summary),
    ]
    return (
        "Model behaviour (in domain, except transfer to 0 m)\n"
        + "".join(f"{label:<34}  {value}\n" for label, value in metrics)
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
        "  Exclude a set only for a documented measurement problem!",
        "  Compare the transfer uncertainty with your measurement requirements.",
    ]
    set_ids = results.observations.set_id.unique()
    fitted_height_range = results.fitted_height_range
    if held_out_transfers is None or held_out_transfers.empty:
        lines.extend(
            ["", "Transfer test unavailable. Supply two distinct transfer heights."]
        )
        return "\n".join(lines) + "\n"
    if len(held_out_transfers[["h1", "h2"]].drop_duplicates()) != 1:
        raise ValueError("The leave-one-set-out report requires a single transfer pair")

    transfers = {row.omitted_set_id: row for row in held_out_transfers.itertuples()}
    baseline = next(iter(transfers.values()))
    extrapolation = " (extrapolated)" if baseline.full_fit_extrapolated else ""
    lines.extend(
        ["", f"Transfer from {baseline.h1:z.3f} to {baseline.h2:z.3f} m{extrapolation}"]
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
    primary_domain = tuple(f"{height:.4g}" for height in fitted_height_range)
    available = []
    flagged_sets = set()
    unavailable_reasons = []
    rounding_matters = False
    for set_id in set_ids:
        transfer = transfers.get(set_id)
        shift = getattr(transfer, "transfer_shift", np.nan)
        if pd.isna(shift) or not np.isfinite(shift):
            rows.append((str(set_id), "--", "--", ""))
            reason = getattr(transfer, "fit_error", None)
            if pd.notna(reason):
                unavailable_reasons.append(f"Set {set_id}: {reason}")
            continue
        available.append(transfer)
        flag = getattr(transfer, "transfer_tolerance_exceeded", None)
        flagged = has_tolerance and (
            bool(flag) if pd.notna(flag) else abs(shift) > tolerance
        )
        displayed_shift = f"{shift:+z.2f}"
        if has_tolerance:
            rounding_matters |= (
                abs(float(displayed_shift)) > displayed_tolerance
            ) != flagged
        if flagged:
            flagged_sets.add(set_id)
        changes = []
        domain = domains.get(set_id)
        if domain is not None and all(np.isfinite(domain)):
            lower, upper = (f"{height:.4g}" for height in domain)
            if (lower, upper) != primary_domain:
                before_low, before_high = primary_domain
                changes.append(
                    (
                        "Fitted height range",
                        f"[{before_low}, {before_high}] -> [{lower}, {upper}] m",
                    )
                )
        if transfer.refit_extrapolated and not baseline.full_fit_extrapolated:
            changes.append(("Transfer coverage", "Extrapolated after omission"))
        if changes:
            coverage_changes[set_id] = changes
        uncertainty = getattr(transfer, "refit_uncertainty", np.nan)
        displayed_uncertainty = (
            f"{uncertainty:.2f}" if np.isfinite(uncertainty) else "--"
        )
        rows.append(
            (
                str(set_id),
                displayed_shift,
                displayed_uncertainty,
                "*" if flagged else "",
            )
        )

    missing_count = len(set_ids) - len(available)
    if rounding_matters:
        lines.append("Compared before rounding.")

    columns = ("Set", "Shift", "Std. unc.", "Flagged")
    widths = [max(map(len, column)) for column in zip(columns, *rows, strict=True)]
    lines.extend(["", "If omitted (uGal)"])
    for set_label, shift, uncertainty, flag in (columns, *rows):
        lines.append(
            f"{set_label:<{widths[0]}}  {shift:>{widths[1]}}  {uncertainty:>{widths[2]}}"
            f"  {flag:^{widths[3]}}".rstrip()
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
    if available and not flagged_sets:
        largest = max(available, key=lambda row: abs(row.transfer_shift))
        largest_set = largest.omitted_set_id
    for omission in available:
        set_id = omission.omitted_set_id
        flagged = set_id in flagged_sets
        changes = coverage_changes.get(set_id, [])
        if flagged or changes or set_id == largest_set:
            lines.extend(
                _omission_details(
                    omission,
                    changes,
                    largest=set_id == largest_set,
                )
            )
    return "\n".join(lines) + "\n"


def _omission_details(
    omission,
    coverage_changes: list[tuple[str, str]],
    *,
    largest: bool,
) -> list[str]:
    """Show how omitting a set changes the model and transfer."""
    effects = coverage_changes.copy()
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
    qualifier = " (largest shift)" if largest else ""
    lines = ["", f"If omitted: Set {omission.omitted_set_id}{qualifier}"]
    lines.extend(f"  {label:<21}  {value}" for label, value in effects)
    return lines
