"""Model comparison and structured output for vgfit."""

import json
from math import isfinite

import numpy as np
import pandas as pd


def _clean(value):
    """Convert NumPy scalars and missing diagnostic values to strict JSON."""
    if isinstance(value, dict):
        return {key: _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if value is pd.NA or (isinstance(value, float) and not isfinite(value)):
        return None
    return value


def render_json(review, source, station, outputs):
    result = review.result
    predictions = review.predictions
    omissions = review.omissions
    model = result.fitted_model
    payload = {
        "source": source,
        "station": station,
        "degree": model.degree,
        "units": {"height": "m", "gravity": "uGal", "gradient": "uGal/m"},
        "coefficients": model.coefficients.tolist(),
        "covariance": model.covariance.tolist(),
        "coefficient_standard_uncertainties": review.coefficient_uncertainties,
        "provenance": review.provenance,
        "reference_gradient": review.reference_gradient,
        "gradients": review.gradients,
        "mean_gradients": review.mean_gradients,
        "set_summary": review.set_summary,
        "height_range_m": result.fitted_height_range,
        "ties": result.number_of_ties,
        "sets": result.observations.set_id.nunique(),
        "independent_differences": len(result.observations)
        - result.observations.set_id.nunique(),
        "residual_sd_ugal": result.residual_sd_ugal,
        "design": {
            "rank": int(result.regression.model.rank),
            "condition_number": result.regression.condition_number,
            "scaled_condition_number": result.scaled_condition,
        },
        "residual_df": int(result.degrees_of_freedom),
        "excluded_sets": result.excluded_set_ids,
        "transfers": predictions.to_dict("records") if predictions is not None else [],
        "leave_one_set_out": omissions.to_dict("records")
        if omissions is not None
        else [],
        "comparison": review.comparison,
        "outputs": [str(path) for path in outputs],
    }
    if result.weighted:
        payload["reduced_chi_square"] = (
            result.regression.ssr / result.degrees_of_freedom
        )
    if review.quality:
        payload["quality"] = review.quality
    if review.inspection is not None:
        payload["inspection"] = review.inspection
    return json.dumps(_clean(payload), allow_nan=False, indent=2)
