"""Shared plain-text tables for the console and saved report."""

from .analysis import Review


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


def quality_lines(review: Review) -> list[str]:
    return [
        f"  {row['status'].replace('_', ' ').upper():<11} {row['message']}"
        for row in review.quality
    ]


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
