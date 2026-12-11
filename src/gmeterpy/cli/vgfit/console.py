"""Human-readable fit diagnostics, separate from the file paths on stdout."""

import os
import shutil
import sys
import textwrap

import pandas as pd

from .analysis import Review
from .tables import gradient_line, quality_lines, review_lines


def print_summary(
    review: Review,
    source: str,
    *,
    verbose: bool = False,
    check: bool = False,
) -> None:
    result = review.result
    transfers = review.omissions
    observations = result.observations
    sets = observations.set_id.nunique()
    degree = result.fitted_model.degree
    model = {1: "Linear", 2: "Quadratic"}.get(degree, f"Degree {degree}")
    counts = f"{result.number_of_ties} ties, {sets} sets"
    identifiers = result.tie_identifiers
    if "campaign_id" in identifiers:
        counts += f", {identifiers.campaign_id.nunique()} campaigns"
    lower, upper = result.fitted_height_range
    terminal = sys.stderr.isatty() and os.environ.get("TERM") != "dumb"
    rich_text = (
        terminal and (sys.stderr.encoding or "").lower().replace("-", "") == "utf8"
    )
    columns = shutil.get_terminal_size().columns if terminal else 120
    rule = ("─" if rich_text else "-") * min(columns, 56)
    title = (
        textwrap.shorten(f"vgfit | {source}", width=max(columns, 4), placeholder="...")
        if terminal
        else f"vgfit | {source}"
    )
    if terminal and "NO_COLOR" not in os.environ:
        title = f"\033[1;36m{title}\033[0m"
    lines = [
        title,
        rule,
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
        narrow = columns < 52
        lines.extend(
            [
                "",
                "  Coefficients (estimate +/- std. unc.)"
                if narrow
                else "  Coefficient       Estimate    Std. unc.    Unit",
            ]
        )
        for order, value in enumerate(result.fitted_model.coefficients[1:], 1):
            unit = "uGal/m" if order == 1 else f"uGal/m^{order}"
            if narrow:
                lines.append(
                    f"  a{order}  {value:.3f} +/- {review.coefficient_uncertainties[order]:.3f} {unit}"
                )
                continue
            lines.append(
                f"  a{order:<12} {value:12.3f} {review.coefficient_uncertainties[order]:12.3f}    {unit}"
            )
        if review.reference_gradient not in review.gradients:
            lines.append(
                "  Gradient at " + gradient_line(review.reference_gradient).strip()
            )
    lines.extend(review_lines(review, width=columns))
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
    if transfers is not None:
        ranked = transfers.sort_values("transfer_ratio", ascending=False, kind="stable")
        if not review.set_summary:
            width = max(11, ranked.omitted_set_id.astype(str).str.len().max())
            lines.extend(
                [
                    "",
                    "Leave-one-set-out transfers to 0 m",
                    f"  {'Omitted set':<{width}}  Shift (uGal)  Max |shift|/u",
                ]
            )
            for row in ranked.itertuples():
                shift = (
                    f"{row.transfer_shift:+z.2f}"
                    if pd.notna(row.transfer_shift)
                    else "--"
                )
                ratio = (
                    f"{row.transfer_ratio:.2f}"
                    if pd.notna(row.transfer_ratio)
                    else "--"
                )
                lines.append(
                    f"  {row.omitted_set_id!s:<{width}}  {shift:>12}  {ratio:>13}"
                )
        lines.append("  u = primary transfer standard uncertainty.")
        if not review.quality:
            ratios = ranked.transfer_ratio.dropna()
            if len(ratios) < len(ranked):
                lines.append("  Incomplete check. Some ratios are unavailable.")
            if (ratios > 1).any():
                lines.append(
                    f"  Ratios above 1: {(ratios > 1).sum()} of {len(ratios)} available."
                )
            elif len(ratios) == len(ranked):
                lines.append("  No transfer ratios exceed 1.")
    if review.quality:
        lines.extend(["", "Quality assessment", *quality_lines(review)])
    if terminal:
        rendered = []
        for index, line in enumerate(lines):
            if rich_text and index:
                line = (
                    line.replace("uGal", "µGal")
                    .replace("+/-", "±")
                    .replace("dAICc", "ΔAICc")
                )
            if len(line) > columns and index:
                rendered.extend(
                    textwrap.wrap(line, width=columns, subsequent_indent="    ")
                )
            else:
                rendered.append(line)
        lines = rendered
    print("\n".join(lines), file=sys.stderr)
