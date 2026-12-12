"""Human-readable fit diagnostics, separate from the file paths on stdout."""

import sys

from .analysis import Review
from .report import gradient_line, review_lines


def print_summary(
    review: Review,
    source: str,
    *,
    verbose: bool = False,
    check: bool = False,
) -> None:
    result = review.result
    observations = result.observations
    sets = observations.set_id.nunique()
    degree = result.fitted_model.degree
    model = {1: "Linear", 2: "Quadratic"}.get(degree, f"Degree {degree}")
    counts = f"{result.number_of_ties} ties, {sets} sets"
    identifiers = result.tie_identifiers
    if "campaign_id" in identifiers:
        counts += f", {identifiers.campaign_id.nunique()} campaigns"
    lower, upper = result.fitted_height_range
    lines = [
        f"vgfit | {source}",
        "-" * 56,
        f"  {model} | {lower:.3f} to {upper:.3f} m",
        f"  {counts}",
        f"  Residual SD    {result.residual_sd_ugal:.2f} uGal ({result.degrees_of_freedom:.0f} residual df)",
    ]
    if result.weighted:
        lines.append(
            f"  Known level covariance | Reduced chi-square {result.regression.ssr / result.degrees_of_freedom:.3g}"
        )
    if verbose or check:
        lines.append(f"  Independent    {len(observations) - sets} differences")
    if result.excluded_set_ids or verbose:
        lines.append(
            f"  Excluded       {', '.join(map(str, result.excluded_set_ids)) or 'None'}"
        )
    if not check:
        lines.extend(["", "  Coefficients (estimate +/- std. unc.)"])
        for order, value in enumerate(result.fitted_model.coefficients[1:], 1):
            unit = "uGal/m" if order == 1 else f"uGal/m^{order}"
            lines.append(
                f"  a{order}  {value:.3f} +/- {review.coefficient_uncertainties[order]:.3f} {unit}"
            )
        if review.reference_gradient not in review.gradients:
            lines.append(
                "  Gradient at " + gradient_line(review.reference_gradient).strip()
            )
    lines.extend(review_lines(review))
    if check:
        info = review.inspection
        lines.extend(
            [
                "",
                "Input inspection",
                f"  Rows              {info['input_rows']} input, {info['retained_rows']} retained",
                f"  Distinct heights  {info['distinct_heights']}",
                f"  Redundant ties    {info['redundant_ties']}",
                f"  Requested degree  {degree}",
            ]
        )
        for label, key in [
            ("Duplicate", "duplicate_rows"),
            ("Reversed", "reversed_rows"),
        ]:
            if info[key]:
                lines.append(
                    f"  {label} ties in data rows " + ", ".join(map(str, info[key]))
                )
        lines.extend(
            [
                "",
                "Validation passed for retained sets.",
                "Connectivity, loop closure and model fit checked.",
            ]
        )
    print("\n".join(lines), file=sys.stderr)
