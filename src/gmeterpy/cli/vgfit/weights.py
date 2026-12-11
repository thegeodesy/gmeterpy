"""Resolve absolute uncertainties on distinct levels, never on individual ties."""

import hashlib
import json

import numpy as np
import pandas as pd

import gmeterpy.units as u


def _endpoint_variances(prepared, data, columns, unit):
    errors = {}
    for endpoint, header in zip(("h1", "h2"), columns, strict=True):
        if header not in data:
            raise ValueError(f"Missing level uncertainty column {header!r}")
        ties = prepared.ties
        values = pd.to_numeric(data.loc[ties.index, header], errors="coerce")
        for index, key, height, sigma in zip(
            ties.index, ties.set_id, ties[endpoint], values, strict=True
        ):
            if not np.isfinite(sigma) or sigma <= 0:
                raise ValueError(
                    f"Column {header!r} requires a positive level uncertainty in data row {index + 1}"
                )
            old = errors.setdefault((key, height), sigma)
            if old != sigma:
                raise ValueError(
                    f"Conflicting uncertainties for set {key} at {height:g} m in data row {index + 1}"
                )
    sd = np.array(
        [errors[(row.set_id, row.h)] for row in prepared.observations.itertuples()]
    )
    return (sd * unit) ** 2


def _blocks(prepared, raw):
    document = json.loads(raw)
    if not isinstance(document, dict):
        raise ValueError("Expected a JSON object keyed by set ID")
    levels = prepared.observations
    keys = set(map(str, levels.set_id)) | set(map(str, prepared.excluded_set_ids))
    if unknown := document.keys() - keys:
        raise ValueError(f"Unknown covariance sets: {', '.join(sorted(unknown))}")
    covariance = np.zeros((len(levels), len(levels)))
    for key, group in levels.groupby("set_id", sort=False):
        block = document.get(str(key))
        if not isinstance(block, dict) or set(block) != {
            "heights_m",
            "covariance_ugal2",
        }:
            raise ValueError(f"Set {key} requires heights_m and covariance_ugal2")
        try:
            heights = np.asarray(block["heights_m"], dtype=float)
            matrix = np.asarray(block["covariance_ugal2"], dtype=float)
        except (TypeError, ValueError) as error:
            raise ValueError(f"Invalid covariance block for set {key}") from error
        n = len(group)
        if heights.shape != (n,) or matrix.shape != (n, n):
            raise ValueError(
                f"Expected {n} heights and a {n} by {n} covariance for set {key}"
            )
        matches = np.isclose(
            group.h.to_numpy()[:, None], heights[None, :], rtol=1e-13, atol=0
        )
        if not (np.all(matches.sum(axis=0) == 1) and np.all(matches.sum(axis=1) == 1)):
            raise ValueError(
                f"Covariance heights must match each level once in set {key}"
            )
        order = matches.argmax(axis=1)
        covariance[np.ix_(group.index, group.index)] = matrix[np.ix_(order, order)]
    return covariance * u.uGal**2


def apply_weights(prepared, args, data, unit):
    if args.weights:
        covariance = _endpoint_variances(prepared, data, args.weights, unit)
        metadata = {"type": "independent_levels", "columns": args.weights}
    elif args.level_covariance:
        raw = args.level_covariance.read_bytes()
        covariance = _blocks(prepared, raw)
        metadata = {
            "type": "level_covariance",
            "file": args.level_covariance.name,
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
    else:
        return prepared, None
    return prepared.with_covariance(covariance), metadata
