"""Shared scientific results for terminal, JSON and text reports."""

from dataclasses import dataclass
from math import exp, isfinite, log, pi

import numpy as np
import pandas as pd

import gmeterpy.units as u
from gmeterpy.models.vgg import FloatingGravityFitResults


@dataclass
class Review:
    result: FloatingGravityFitResults
    predictions: pd.DataFrame | None
    omissions: pd.DataFrame | None
    omitted_ties: pd.DataFrame | None
    comparison: list[dict]
    inspection: dict | None
    provenance: dict
    reference_gradient: dict
    gradients: list[dict]
    mean_gradients: list[dict]
    set_summary: list[dict]
    coefficient_uncertainties: list[float]
    quality: list[dict[str, str]]


def evaluate_gradient(
    result: FloatingGravityFitResults, start: float, end: float | None = None
) -> dict:
    model = result.fitted_model
    lower, upper = result.fitted_height_range
    if end is None:
        value, uncertainty = model.gradient(start * u.m)
        heights = {"height_m": start}
    else:
        value, uncertainty = model.mean_gradient(start * u.m, end * u.m)
        heights = {"from_m": start, "to_m": end}
    return {
        **heights,
        "gradient_ugal_per_m": float(value.to_value(u.uGal / u.m)),
        "standard_uncertainty_ugal_per_m": float(uncertainty.to_value(u.uGal / u.m)),
        "extrapolated": any(not lower <= h <= upper for h in heights.values()),
    }


def summarize_sets(
    result: FloatingGravityFitResults, omissions: pd.DataFrame | None
) -> list[dict]:
    counts = result.tie_identifiers.set_key.value_counts()
    shifts = (
        {}
        if omissions is None
        else omissions.set_index("omitted_set_id").transfer_shift.to_dict()
    )
    ratios = (
        {}
        if omissions is None
        else omissions.set_index("omitted_set_id").transfer_ratio.to_dict()
    )
    rows = []
    for key, levels in result.observations.groupby("set_id", sort=False):
        row = {
            "set_id": key,
            "ties": int(counts[key]),
            "levels": len(levels),
            "height_range_m": [float(levels.h.min()), float(levels.h.max())],
            "rms_residual_ugal": float(np.sqrt((levels.resid**2).mean())),
        }
        if omissions is not None:
            shift = shifts.get(key)
            row["transfer_shift_ugal"] = float(shift) if pd.notna(shift) else None
            ratio = ratios.get(key)
            row["transfer_ratio"] = float(ratio) if pd.notna(ratio) else None
        rows.append(row)
    return rows


def build_review(
    result,
    args,
    provenance,
    *,
    omissions,
    omitted_ties,
    comparison,
    predictions,
    inspection,
):
    review = Review(
        quality=[],
        result=result,
        predictions=predictions,
        omissions=omissions,
        omitted_ties=omitted_ties,
        comparison=comparison,
        inspection=inspection,
        provenance=provenance,
        reference_gradient=evaluate_gradient(result, args.reference_height),
        gradients=[evaluate_gradient(result, h) for h in args.gradient],
        mean_gradients=[evaluate_gradient(result, a, b) for a, b in args.mean_gradient],
        set_summary=summarize_sets(result, omissions) if args.sets else [],
        coefficient_uncertainties=np.sqrt(
            np.diag(result.fitted_model.covariance)
        ).tolist(),
    )

    if args.quality:
        review.quality = assess_quality(review)
    return review


def assess_quality(review: Review) -> list[dict[str, str]]:
    """Report fit invariants and diagnostic coverage without selecting a model."""
    rows = []

    def add(check, status, message):
        rows.append({"check": check, "status": status, "message": message})

    # The fitter rejects rank deficiency and non-positive residual df.
    result = review.result
    df = int(result.degrees_of_freedom)
    add(
        "identifiability",
        "pass",
        f"Degree {result.fitted_model.degree} and all retained set offsets are identifiable.",
    )
    if df == 1 and not result.weighted:
        add(
            "residual_df",
            "review",
            "Only one residual degree of freedom estimates the variance.",
        )
    else:
        add("residual_df", "pass", f"Residual degrees of freedom: {df}.")
    if result.scaled_condition > 1 / np.sqrt(np.finfo(float).eps):
        add(
            "conditioning",
            "review",
            f"Scaled design condition number {result.scaled_condition:.3g} exceeds the inverse square root of machine precision.",
        )
    lower, upper = result.fitted_height_range
    outside = review.reference_gradient["extrapolated"]
    location = "outside" if outside else "within"
    add(
        "reference_height",
        "review" if outside else "pass",
        f"Reference height {review.reference_gradient['height_m']:g} m is {location} the fitted range [{lower:g}, {upper:g}] m.",
    )
    gradients = review.gradients + review.mean_gradients
    count = sum(row["extrapolated"] for row in gradients)
    total = len(gradients)
    if review.predictions is not None:
        count += int(review.predictions.extrapolated.sum())
        total += len(review.predictions)
    if total:
        add(
            "predictions",
            "review" if count else "pass",
            f"Requested predictions requiring extrapolation: {count} of {total}.",
        )
    if review.omissions is None:
        add(
            "leave_one_set_out",
            "not_run",
            "Set influence not checked. Use --loso to evaluate it.",
        )
    else:
        table = review.omissions
        available = table.transfer_tolerance_exceeded.notna()
        flagged = table.loc[
            table.transfer_tolerance_exceeded.fillna(False), "omitted_set_id"
        ]
        if not flagged.empty:
            add(
                "leave_one_set_out",
                "review",
                "Transfer ratio above 1 for sets " + ", ".join(map(str, flagged)) + ".",
            )
        elif available.all():
            add("leave_one_set_out", "pass", "No transfer ratios exceed 1.")
        if not available.all():
            missing = table.loc[~available, "omitted_set_id"]
            add(
                "influence_coverage",
                "incomplete",
                "Transfer ratio unavailable for sets "
                + ", ".join(map(str, missing))
                + ".",
            )
    return rows


def compare_degrees(primary, degrees, fit):
    """Use orthonormal within-set contrasts to eliminate nuisance offsets."""
    n = len(primary.observations) - primary.observations.set_id.nunique()
    rows = []
    score = "aic" if primary.weighted else "aicc"
    delta = "delta_" + score
    if primary.weighted:
        # Determinant of the known covariance in orthonormal within-set
        # contrasts, eliminating offsets without choosing a reference level.
        model = primary.regression.model
        groups = primary.observations.set_id.nunique()
        z = model.wexog[:, :groups]
        logdet = (
            -np.log(model.weights).sum()
            if hasattr(model, "weights")
            else np.linalg.slogdet(model.sigma)[1]
        )
        logdet += (
            np.linalg.slogdet(z.T @ z)[1]
            - np.log(primary.observations.groupby("set_id").size()).sum()
        )
    for degree in dict.fromkeys(degrees):
        row = dict(
            degree=degree,
            residual_sd_ugal=None,
            residual_df=None,
            aicc=None,
            delta_aicc=None,
            akaike_weight=None,
            rank=None,
            condition_number=None,
            max_transfer_uncertainty_ugal=None,
        )
        if primary.weighted:
            row.update(aic=None, delta_aic=None)
        rows.append(row)
        if degree >= n:
            row["error"] = "Insufficient independent differences"
            continue
        try:
            result = primary if degree == primary.fitted_model.degree else fit(degree)
        except ValueError as error:
            row["error"] = str(error)
            continue
        lower, upper = result.fitted_height_range
        maximum = result.fitted_model.max_transfer_uncertainty(lower * u.m, upper * u.m)
        row.update(
            rank=int(result.regression.model.rank),
            scaled_condition_number=result.scaled_condition,
            condition_number=float(result.regression.condition_number),
            max_transfer_uncertainty_ugal=float(maximum[0].to_value(u.uGal))
            if maximum is not None
            else None,
            residual_sd_ugal=result.residual_sd_ugal,
            residual_df=int(result.degrees_of_freedom),
        )
        # The floating-offset OLS residual sum of squares is unchanged by
        # projecting onto orthonormal within-set contrasts.
        rss = float(result.regression.ssr)
        k = degree + 1  # polynomial terms and the unknown variance
        if primary.weighted:
            row["aic"] = n * log(2 * pi) + logdet + rss + 2 * degree
        elif n > k + 1 and isfinite(rss) and rss > 0:
            row["aicc"] = (
                n * (log(2 * pi) + 1 + log(rss) - log(n))
                + 2 * k
                + 2 * k * (k + 1) / (n - k - 1)
            )
    scored = [row for row in rows if row[score] is not None]
    if scored:
        best = min(row[score] for row in scored)
        for row in scored:
            row[delta] = row[score] - best
            row["akaike_weight"] = exp(-0.5 * row[delta])
        total = sum(row["akaike_weight"] for row in scored)
        for row in scored:
            row["akaike_weight"] /= total
    return rows
