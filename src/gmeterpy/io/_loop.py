"""Data-only replay instructions for a reviewed Scintrex traverse."""

import json
from collections import defaultdict
from hashlib import sha256

import numpy as np
from astropy import units as u

from gmeterpy.models import VerticalGravityProfile
from gmeterpy.uncertainty import QuantityState

_FORMAT = "gmeterpy.relative-loop/1"


def _json(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def _basis(obs):
    """Match rows and independent errors across fresh imports, ignoring random UUIDs."""
    table = obs.table
    missing = np.zeros(len(table), dtype=bool)
    for effect in QuantityState.capture(obs.gravity).effects:
        if not effect.known:
            missing |= np.diff(effect.indptr) > 0
    table["missing"] = missing
    table["sigma"] = obs.gravity.uncertainty.known_std.to_value(u.mGal)
    rows = [
        (
            r.id,
            r.source,
            int(r.source_line),
            r.utc.isoformat(timespec="nanoseconds"),
            float(r.utc_offset_s),
            float(r.g_result),
            bool(r.missing),
            float(r.sigma),
        )
        for r in table.sort_values("number").itertuples()
    ]
    return dict(
        loop=obs.loop,
        instrument=obs.instrument,
        serial=obs.serial,
        active=list(obs.active_corrections),
        count=len(rows),
        fingerprint=sha256(_json(rows).encode()).hexdigest(),
    )


def _geometry(settings):
    sensor, datum, profiles, target = settings
    curves = None
    if profiles is not None:
        curves = [
            dict(
                station=p.station,
                height_datum=p.height_datum,
                coefficients=p.coefficients,
                height_range=p.height_range,
            )
            for p in profiles
        ]
    return dict(sensor_m=sensor, datum=datum, profiles=curves, target_m=target)


def _step(entry):
    fit = entry.fit
    return dict(
        reason=entry.reason,
        reference=fit.reference,
        weighting=fit.weighting,
        drift="none" if fit.drift_rate is None else "linear",
        reject=entry._reject,
        accept=entry._accept,
        sample_window=entry.sample_window,
    )


def recipe(revision):
    """Capture immutable inputs and the ordered decisions along one path."""
    history = revision.history
    obs = history[0].fit.observations
    stations = [
        dict(reason=plan.reason, layout=plan.layout) for plan in obs.assignments
    ]
    selection = {r.id: r.decisions for r in obs.table.itertuples() if r.decisions}
    return _json(
        dict(
            format=_FORMAT,
            inputs=_basis(obs),
            stations=stations,
            selection=selection,
            geometry=_geometry(revision._settings),
            steps=[_step(item) for item in history],
        )
    )


def _review(obs, doc):
    for plan in doc["stations"]:
        layout = plan["layout"]
        names = {i: p for i, p, _, _ in layout}
        starts = [i for i, _, _, sample in layout if sample == 1]
        obs = obs.assign(names, starts=starts, reason=plan["reason"])
        if _json(obs.assignments[-1].layout) != _json(layout):
            raise ValueError("Inconsistent station layout")

    # Replay in rounds to retain each row's order without copying a
    # complete survey for every individual decision in a batch.
    batches = defaultdict(list)
    for key, edits in doc["selection"].items():
        for n, (state, reason) in enumerate(edits):
            if type(state) is not bool:
                raise ValueError("Invalid decision state")
            batches[n, state, reason].append(key)
    for (_, state, reason), ids in sorted(batches.items()):
        action = obs.accept if state else obs.reject
        obs = action(ids, reason=reason)
    return obs


def _geometry_options(record):
    sensor = record["sensor_m"]
    target = record["target_m"]
    curves = record["profiles"]
    return dict(
        height_datum=record["datum"],
        heights=None if sensor is None else {i: h * u.m for i, h in sensor},
        height=None if target is None else target * u.m,
        profiles=None
        if curves is None
        else {p["station"]: VerticalGravityProfile(**p) for p in curves},
    )


def replay(observations, text):
    """Read only data. The input source and the fit procedure are supplied locally."""
    from gmeterpy.analysis.loop_revision import LoopRevision

    if observations.assignments or any(observations.table.decisions):
        raise ValueError("Replay needs unreviewed inputs")
    try:
        doc = json.loads(text)
        if doc["format"] != _FORMAT:
            raise ValueError("Unsupported loop recipe version")
        if _basis(observations) != doc["inputs"]:
            raise ValueError("Loop inputs do not match the recipe")
        assigned = _review(observations, doc)
        first, *later = doc["steps"]
        options = {
            key: first[key] for key in ("drift", "reference", "weighting", "reason")
        }
        current = LoopRevision.start(
            assigned, **options, **_geometry_options(doc["geometry"])
        )
        for step in later:
            if step["sample_window"] is not None:
                current = current.window(*step["sample_window"], reason=step["reason"])
            else:
                current = current.revise(
                    **{k: v for k, v in step.items() if k != "sample_window"}
                )
        if current.recipe() != _json(doc):
            raise ValueError("Inconsistent loop recipe")
        return current
    except (TypeError, KeyError, IndexError, OverflowError, AttributeError) as exc:
        raise ValueError("Invalid loop recipe") from exc
