"""Restore a GABL revision chain from measurements and saved numerical results."""

from dataclasses import fields
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID

import numpy as np
import pandas as pd
from thegeodesy.metrology import SourceRegistry

from gmeterpy.io import _gabl
from gmeterpy.meters.freefall import FreeFallDrop, FreeFallDropResults
from gmeterpy.meters.gabl import _repeatability, _review
from gmeterpy.meters.gabl.core import GABLProject, GABLSet, _ReductionSettings
from gmeterpy.meters.gabl.parser import _DropSource
from gmeterpy.meters.gabl.revision import GABLRevision
from gmeterpy.meters.gabl.state import _PROVIDERS, GABLFittedState


class _Regression:
    """Numerical diagnostics used by the fit, plotting and propagation APIs."""

    def __init__(self, fit):
        self.params = fit.params
        self.bse = fit.bse
        self.resid = fit.residuals
        self._covariance = fit.covariance
        self.model = SimpleNamespace(data=SimpleNamespace(missing_row_idx=fit.omitted))
        if fit.weights is not None:
            self.weights = fit.weights
            self.fit_history = fit.history

    def cov_params(self):
        return self._covariance.copy()


class _StoredFit(FreeFallDropResults):
    """Use stored derived values, including effective distance and uncertainty."""

    def __init__(self, fit, basis, binary, header):
        drop = FreeFallDrop(fit.time, fit.distance, meta=fit.metadata.copy())
        drop._gabl_time_offset = fit.time_offset
        drop._gabl_observation_id = fit.observation_id
        if pd.notna(binary):
            drop._gabl_source = _DropSource(*fit.id, Path(binary), Path(header))
        self._model = drop
        self._results = fit.results.copy()
        self._stats_results = _Regression(fit)
        self._gabl_basis = basis


class _Unavailable:
    """A custom correction remains inspectable until its inputs change."""

    def __init__(self, name):
        self.__qualname__ = name

    def __call__(self, **kwargs):
        raise ValueError(
            f"Supply the original custom provider {self.__qualname__} before recalculation"
        )


def _term(entry):
    kind = entry["kind"]
    if kind == "supplied":
        return entry["value"], {}
    if kind == "custom":
        return _Unavailable(entry["label"]), entry["bindings"]
    provider = _PROVIDERS[kind]
    if entry["constants"]:
        provider = partial(provider, **entry["constants"])
    return provider, entry["bindings"]


def _project(state, row):
    """Reconstitute the working copy without calling any numerical provider."""
    fits = [
        _StoredFit(fit, basis, binary, header)
        for fit, basis, binary, header in zip(
            state.fits,
            state.fit_basis,
            state.inventory.source,
            state.inventory.header,
            strict=True,
        )
    ]
    corrections = {key: _term(entry) for key, entry in state.corrections.items()}
    # Attaching a table in the constructor would evaluate the providers.
    project = GABLProject(
        fits,
        meta=state.metadata,
        units=state.units,
        corrections=corrections,
        proc=row["proc"],
    )
    project._data = state.data
    project._column_meta = state.column_metadata
    project._prolet_samples = state.samples
    project._source_id = state.source_id
    project._fit_count = state.fit_count
    project._fit_positions = np.array([fit.position for fit in state.fits])
    settings = state.settings.copy()
    project._reduction = _ReductionSettings(
        **{key: settings.pop(key) for key in _ReductionSettings._fields}
    )
    project._fit_gradient = settings.pop("gradient")
    project._fit_settings = settings
    project._reviews = row["reviews"]
    project._pressure_revisions = row["readings"]
    project._uncertainty_sources = row["sources"]
    project._transfer = state.transfer
    project._sync_acceptance()

    groups = GABLSet(state.group_means, transfer=state.transfer)
    project._set = groups
    groups._decisions = project._drop_decisions().copy()
    (
        groups._seances,
        groups._azimuths,
        groups._directions,
        groups._t_test,
        groups._final,
    ) = state.occupation
    return project


def save_revision(revision, path, overwrite):
    _gabl.save(path, "revision", revision_state(revision), overwrite=overwrite)


def revision_state(revision):
    """Record one root-to-leaf path, sharing its retained trajectories once."""
    chain = []
    while revision is not None:
        chain.append(revision)
        revision = revision.parent

    root = None
    history = []
    for step in reversed(chain):
        project = step._project
        state = GABLFittedState._capture(project, shared=root, recorded=step)
        if root is None:
            root = state
        reduction = {
            f.name: getattr(state, f.name)
            for f in fields(state)
            if f.name not in ("fits", "fit_basis")
        }
        history.append(
            dict(
                record=step.record,
                reduction=reduction,
                inputs=step._inputs,
                estimate=step._estimate,
                reviews=project._reviews,
                readings=project._pressure_revisions,
                sources=project._uncertainty_sources,
                proc=project._proc,
            )
        )
    return root.fits, root.fit_basis, history


def _validate_step(state, row, parent, previous, seen):
    """Check the saved links and selections using only stored results."""
    record = row["record"]
    reviews = row["reviews"]
    operations = {
        "initial",
        "review",
        "reprocess",
        "pressure",
        "calibration",
        "transfer",
        "uncertainty",
        "repeatability",
    }
    expected_parent = None if parent is None else parent.record.id
    if (
        not isinstance(record.id, UUID)
        or record.id in seen
        or record.parent_id != expected_parent
        or record.operation not in operations
        or not record.reason.strip()
        or (parent is None) != (record.operation == "initial")
    ):
        raise ValueError("Invalid GABL revision history")
    seen.add(record.id)
    if parent is not None:
        before = parent._project
        if (
            state.source_id != before._source_id
            or state.fit_count != before._fit_count
            or not state.inventory.equals(before.inventory)
            or reviews[: len(before._reviews)] != before._reviews
            or (record.operation == "review") != (len(reviews) > len(before._reviews))
        ):
            raise ValueError("Inconsistent parent observations or decisions")

    positions = _review.positions(state.drop_review.id)
    initial = _review.initial_flags(state.data, positions, reviews)
    reasons = {edit.key: edit.reason for edit in reviews}
    if not np.array_equal(
        initial, state.drop_review.initial_accepted
    ) or state.drop_review.explanation.tolist() != [
        reasons.get(key, "") for key in positions
    ]:
        raise ValueError("Inconsistent GABL review history")

    selected = tuple(state.drop_review.id[state.drop_review.accepted])
    old, new = set(previous), set(selected)
    added = tuple(key for key in selected if key not in old) if parent else ()
    removed = tuple(key for key in previous if key not in new)
    height = None if state.transfer is None else state.transfer.target_m
    if (
        record.accepted != len(selected)
        or record.added != added
        or record.removed != removed
        or record.gravity_ugal != state.occupation.final.g_result.item()
        or record.reference_height_m != height
    ):
        raise ValueError("Inconsistent GABL revision result")
    estimate = row["estimate"]
    model = row["inputs"].repeatability if row["inputs"] is not None else None
    if model is not None:
        _repeatability.validate(model, state.source_id, state.contributions)
    _repeatability.validate_step(parent, row["inputs"], record.operation)
    assessed = row["inputs"] is not None or state.settings["gradient"] == 0
    if assessed != (estimate is not None):
        raise ValueError("Missing or unexpected saved GABL estimate")
    if estimate is not None and (
        estimate._source_id != state.source_id
        or estimate.input_ids != tuple(state.drop_review.id)
        or estimate.drop_ids != selected
        or estimate.weights != tuple(state.drop_review.weight)
        or estimate.gravity.nominal.magnitude != record.gravity_ugal
        or not np.array_equal(
            estimate.drop_gravity.nominal.magnitude,
            state.contributions.loc[state.contributions.accepted, "g_result"],
        )
    ):
        raise ValueError("Inconsistent saved GABL estimate")
    return selected


def load_revision(path, sources):
    """Accept every source and step together or leave the caller's registry intact."""
    if sources is None:
        sources = SourceRegistry()
    if not isinstance(sources, SourceRegistry):
        raise TypeError("Expected a SourceRegistry")
    try:
        with sources.transaction() as staged:
            return restore_revision(_gabl.load(path, "revision", sources=staged))
    except (KeyError, IndexError, AttributeError, TypeError, OverflowError) as exc:
        raise ValueError("Invalid GABL revision history") from exc


def restore_revision(state):
    """Check and restore a decoded revision, including one embedded in a visit."""
    fits, basis, history = state
    parent, previous, seen = None, (), set()
    for row in history:
        state = GABLFittedState(fits=fits, fit_basis=basis, **row["reduction"])
        state._validate()
        previous = _validate_step(state, row, parent, previous, seen)
        project = _project(state, row)
        parent = GABLRevision(
            row["record"],
            parent,
            project,
            row["inputs"],
            row["estimate"],
            state.drop_review,
            state.contributions,
        )
    if parent is None:
        raise ValueError("Empty GABL revision history")
    return parent
