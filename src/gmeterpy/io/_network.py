"""Portable decisions for re-adjusting an explicitly supplied relative survey."""

import json
from hashlib import sha256
from itertools import count

from scipy import sparse

from gmeterpy.uncertainty import QuantityState

from ._loop import _basis, _json

_FORMAT = "gmeterpy.relative-network/1"


def fingerprint(root, *, identities=False):
    """Bind sensor inputs and the joint signed source structure across blocks."""
    sources = {}
    order = count()

    def quantity(value):
        position = next(order)
        state = QuantityState.capture(value)
        for e in state.effects:
            # Canonicalize each signed map, then order *whole* sources.
            # Equal marginal uncertainties can conceal different dependencies.
            matrix = sparse.csr_matrix(
                (e.data, e.indices, e.indptr),
                shape=(state.nominal.size, e.width),
                copy=True,
            )
            matrix.sum_duplicates()
            matrix.eliminate_zeros()
            matrix.sort_indices()
            if matrix.nnz:
                sources.setdefault(e.key, []).append(
                    (
                        position,
                        e.name,
                        e.known,
                        e.width,
                        matrix.data.tolist(),
                        matrix.indices.tolist(),
                        matrix.indptr.tolist(),
                    )
                )
        return position, str(state.nominal.unit), state.nominal.value.tolist()

    problem = root.fit.problem
    inputs = []
    for item in root._inputs:
        t = item.traverse
        rows = t.readings
        table = rows.table.sort_values("number")
        ix = table.index.to_numpy()
        c = item.calibration
        level = item.levels
        profiles = []
        for supplied in level.profiles:
            curve = getattr(supplied, "profile", supplied)
            profiles.append(
                (
                    curve.station,
                    curve.height_datum,
                    curve.height_range,
                    curve.coefficients,
                )
            )
        inputs.append(
            dict(
                **(
                    {
                        "noise": (
                            item.noise.record.key,
                            quantity(item.noise.reading[ix]),
                            quantity(item.noise.installation[ix]),
                            quantity(item.noise.serial[ix]),
                        )
                    }
                    if item.noise is not None
                    else {}
                ),
                source=_basis(rows),
                state=t.state,
                evidence=t.evidence,
                tide=t.tide_system,
                stations=[(a.reason, a.layout) for a in rows.assignments],
                decisions=list(
                    zip(table.id, table.accepted, table.decisions, strict=True)
                ),
                calibration=(
                    c.key,
                    c.reference,
                    c.basis,
                    c.valid_from.isoformat(),
                    c.valid_until.isoformat(),
                    c.contributors,
                    c.source_rows,
                    quantity(c.factor),
                ),
                geometry=(
                    level.height_datum,
                    sorted(profiles),
                    quantity(level.height),
                    quantity(level.heights[ix]),
                ),
                readings=quantity(rows.gravity[ix]),
                sensor=quantity(item.indications[ix]),
                transfer=quantity(level.correction[ix]),
            )
        )
    blocks = [
        (
            b.name,
            b.epoch,
            b.state,
            b.reference,
            b.pairs,
            b.height.value,
            b.height_datum,
            b.tide_system,
            b.contributors,
            b.source_rows,
            b.calibration_ids,
            b.calibration_rows,
            quantity(b.gravity),
        )
        for b in problem.tie_blocks
    ]
    paths = sorted(
        _json([str(key) if identities else None, parts])
        for key, parts in sources.items()
    )
    return sha256(_json([problem.epoch, inputs, blocks, paths]).encode()).hexdigest()


def _step(node):
    model = node.fit.problem.model
    return dict(
        **({"setup_weights": model.setup_weights} if model.setup_weights else {}),
        **({"reml_terms": model.reml_terms} if model.reml_terms else {}),
        reason=node.reason,
        reject=node._reject,
        accept=node._accept,
        reduced=node.reduced,
        omit=node.omit,
        reference=model.reference,
        drift=model.drift,
        weighting=model.weighting,
        shifts=[(s.meter, s.at.isoformat()) for s in model.shifts],
    )


def recipe(revision):
    history = revision.history
    return _json(
        dict(
            format=_FORMAT,
            inputs=fingerprint(history[0]),
            epoch=revision.fit.problem.epoch,
            steps=[_step(item) for item in history],
        )
    )


def replay(items, ties, text):
    from gmeterpy.analysis import InstrumentShift, NetworkRevision, RelativeGravityModel

    def model(step):
        return RelativeGravityModel(
            reference=step["reference"],
            drift=step["drift"],
            weighting=step["weighting"],
            reml_terms=tuple(step.get("reml_terms", ())),
            setup_weights=tuple(
                (tuple(k), v) for k, v in step.get("setup_weights", ())
            ),
            shifts=tuple(InstrumentShift(tuple(k), t) for k, t in step["shifts"]),
        )

    try:
        doc = json.loads(text)
        if doc["format"] != _FORMAT:
            raise ValueError("Unsupported network recipe")
        first, *rest = doc["steps"]
        current = NetworkRevision.start(
            items,
            ties=ties,
            epoch=doc["epoch"],
            model=model(first),
            reason=first["reason"],
        )
        if fingerprint(current) != doc["inputs"]:
            raise ValueError("Network inputs or shared sources changed")
        for entry in rest:
            current = current.revise(
                reason=entry["reason"],
                model=model(entry),
                reduced=[tuple(key) for key in entry["reduced"]],
                omit=entry["omit"],
                reject=entry["reject"],
                accept=entry["accept"],
            )
        if current.recipe() != _json(doc):
            raise ValueError("Inconsistent network recipe")
        return current
    except (TypeError, KeyError, AttributeError, IndexError, OverflowError) as exc:
        raise ValueError("Invalid network recipe") from exc
