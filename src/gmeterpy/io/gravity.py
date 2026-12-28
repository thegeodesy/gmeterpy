"""Exchange reduced gravity, physical support and observation ancestry."""

from collections.abc import Mapping
from math import fsum, isclose, isfinite
from numbers import Real

import numpy as np
from thegeodesy import u
from thegeodesy.conventions import tide_system
from thegeodesy.data import ObservationVector
from thegeodesy.data.records import scientific_record
from thegeodesy.metrology import Quantity, propagate

from gmeterpy.survey.marks import SurveyMark, _elapsed, _survey_marks, _utc
from gmeterpy.survey.relative import _label


def _sample(loc):
    return dict(
        station=loc.mark.station,
        point=loc.mark.point,
        height_datum=loc.mark.height_datum,
        history=loc.mark.solution,
        offset=loc.offset,
        epoch=loc.site.position.epoch,
    )


def _mark_records(marks):
    records = {}
    histories = {}
    bindings = {}
    labels = {}
    frames = set()
    for key, mark in marks.items():
        for history in (mark.history, mark.solution) if mark.ties else (mark.history,):
            site = history.segments[0].site
            frames.add((site.position.frame, site.position.ellipsoid))
            digest = scientific_record(history)["sha256"]
            if histories.setdefault(site.id, digest) != digest:
                raise ValueError("Use one station history per physical mark")
        label = (mark.station, mark.point, mark.height_datum)
        if labels.setdefault(label, mark.id) != mark.id:
            raise ValueError("Inconsistent station and mark identifiers")
        record = dict(
            station=mark.station,
            point=mark.point,
            height_datum=mark.height_datum,
            history=mark.history,
            ties=mark.ties,
        )
        signature = scientific_record(record)["sha256"]
        if bindings.setdefault(mark.id, signature) != signature:
            raise ValueError("Inconsistent station and mark identifiers or local ties")
        records[key] = record
    if len(frames) != 1:
        raise ValueError("Use one frame and ellipsoid")
    return records


def _record(tide, basis, samples, rows, values, parents, evidence, reduction, marks):
    return dict(
        schema="gravity-observations/1",
        observable="gravity-magnitude",
        direction="downward",
        centrifugal="included",
        correction_sign="additive",
        tide_system=tide_system(tide),
        correction_basis=_label(basis, "correction basis"),
        samples=samples,
        marks=_mark_records(marks),
        rows=rows,
        observations=ObservationVector(tuple(rows), values),
        parents=parents,
        evidence=evidence,
        reduction=reduction,
    )


def _differences(pairs):
    if not isinstance(pairs, Mapping):
        raise TypeError("Supply a mapping of IDs to directed pairs")
    result = {}
    for key, pair in pairs.items():
        if not isinstance(pair, (tuple, list)) or len(pair) != 2 or pair[0] == pair[1]:
            raise ValueError("Supply distinct start and end labels")
        result[key] = dict(kind="difference", samples=tuple(pair), weights=(-1.0, 1.0))
    return result


def _occupation_rows(ids, differences, means):
    if means is None and differences is None:
        return {
            key: dict(kind="absolute", samples=(key,), weights=(1.0,)) for key in ids
        }

    if means is not None and not isinstance(means, Mapping):
        raise TypeError("Supply means as weights by output ID")
    rows = {} if differences is None else _differences(differences)
    for key, terms in ({} if means is None else means).items():
        if key in rows or not isinstance(terms, Mapping) or not terms:
            raise ValueError("Supply a distinct mean ID and weights by visit")
        if any(
            isinstance(w, bool) or not isinstance(w, Real) or not isfinite(w)
            for w in terms.values()
        ):
            raise ValueError("Supply finite numerical weights")
        weights = tuple(map(float, terms.values()))
        total = fsum(weights)
        if not isclose(total, 1.0, abs_tol=1e-14, rel_tol=0):
            raise ValueError("Mean weights must sum to one")
        # Canonicalise rounding in normalised weights before recording the map.
        weights = tuple(w / total for w in weights)
        if fsum(weights) != 1.0:
            raise ValueError("Mean weights must sum to one at binary64 precision")
        rows[key] = dict(kind="mean", samples=tuple(terms), weights=weights)
    if {k for row in rows.values() for k in row["samples"]} != set(ids):
        raise ValueError("Supply exactly the visits used in the reduction")
    return rows


def _combine(parents, rows):
    output = []
    for row in rows.values():
        q = parents.take(row["samples"]).values
        if row["kind"] == "difference":
            output.append(q[1] - q[0])
            continue
        # Centre large absolute values before reducing small gravity changes.
        g = q.nominal.m_as(u.uGal)
        w = row["weights"]
        change = fsum(a * (b - g[0]) for a, b in zip(w, g, strict=True))
        # Centre the responses as well. An unknown common offset has
        # exactly unit gain, even when a sparse dot product would round it.
        output.append(q[0] + propagate(change * u.uGal, (q - q[0], np.asarray([w]))))
    return Quantity.stack(output)


def _number(x):
    return float(x) if isfinite(x) else None


def _drops(revision):
    acquisition = revision.acquisition
    ids = dict(zip(acquisition.drop_ids, acquisition.observation_ids, strict=True))
    terms = revision.gravity_terms
    return tuple(
        dict(
            id=ids[row["id"]],
            key=row["id"],
            epoch=_utc(row["time"]),
            accepted=bool(row["accepted"]),
            weight=float(row["weight"]),
            sensor_m=_number(row["h_eff"]),
            initial_ugal=_number(row["g"]),
            changes_ugal={name: _number(row[name]) for name in terms},
            result_ugal=_number(row["g_result"]),
        )
        for row in revision.drop_contributions.to_dict("records")
    )


def _visit(visit):
    data = dict(
        instrument=visit.instrument,
        acquisition_id=visit.acquisition_id,
        observation_ids=visit.observation_ids,
        reference=visit.reference,
        start=_utc(visit.start),
        end=_utc(visit.end),
        statistical_error_ugal=None
        if visit.statistical_error is None
        else float(visit.statistical_error.m_as(u.uGal)),
        drops=None,
    )
    if visit.revision is not None:
        data.update(
            revisions=tuple(str(r.id) for r in visit.revision.history),
            terms=visit.revision.gravity_terms,
            drops=_drops(visit.revision),
        )
    return data


def occupation_record(
    visits, marks, *, differences=None, means=None, epochs=None, heights=None
):
    """Prepare a portable record of absolute gravity or reductions of visits.

    Parameters
    ----------
    visits : mapping of str to AbsoluteOccupation
        Independent acquisitions keyed by unique visit ID in input order.
        Supply gravity magnitudes including centrifugal acceleration,
        with a single tide system and correction basis across physical
        sites. The exporter cannot check the upstream physical reduction.
    marks : mapping of str to SurveyMark
        Dated mark for each visit ID. Heights follow the ellipsoid normal.
    differences : mapping of str to pair of str, optional
        Output ID to (start, end) visit IDs for end minus start gravity.
    means : mapping of str to mapping of str to float, optional
        Output ID to fixed dimensionless weights by visit, summing to one.
        Sums within 1e-14 of unity are normalised before use.
        If both reductions are omitted, return the original absolute rows.
        Otherwise output differences then means in the supplied orders.
    epochs, heights : mapping, optional
        Representative scalar UTC epochs or measured reporting heights by
        visit. See `AbsoluteOccupation.locate` for defaults and limits.

    Returns
    -------
    dict
        A gravity-observations/1 mapping for `thegeodesy.data.records.save_record`.
        The ``observable`` at each sample is gravity magnitude in µGal,
        positive down along the local plumb line, including centrifugal
        acceleration. This differs from the inward radial component.
        The visit's ``correction_basis`` identifies the physical corrections
        already included. The ``correction_sign`` is additive, so a recorded
        change of +1 µGal increases a drop result by 1 µGal. Each row
        retains the ordered samples and signed weights for applying the same
        operation to a field. Parent visits retain shared uncertainty. GABL
        drop changes are additive in µGal. A missing drop table means the
        upstream reduction is unspecified. Rebuild the dated marks and
        local ties with `replay_marks`. No correction is applied here.

    Raises
    ------
    ValueError
        For reused evidence, incompatible conventions, ambiguous geometry
        or invalid reduction rows.

    Examples
    --------
    >>> from gmeterpy.analysis import AbsoluteOccupation
    >>> from gmeterpy.io import occupation_record
    >>> from gmeterpy.survey import SurveyMark
    >>> from thegeodesy import u
    >>> from thegeodesy.geometry import Ellipsoid, Position, Site
    >>> from thegeodesy.referencing import Epoch, Interval
    >>> from thegeodesy.referencing.stations import StationHistory, StationSegment
    >>> t = Epoch.from_iso("2025-01-01", scale="utc")
    >>> e = Ellipsoid("sphere", "Earth", 6371*u.km, 0)
    >>> p = Position([6370999, 0, 0]*u.m, e, "F", t)
    >>> s = StationSegment(Site("A1",p), [0,0,0]*u.m/u.year,
    ...                    t, t + Interval(86400*10**9), "fixed")
    >>> mark = SurveyMark("A", "bolt", "mark", StationHistory([s]))
    >>> v = AbsoluteOccupation(station="A", point="bolt", instrument="G",
    ...     start="2025-01-01", end="2025-01-01", height=1*u.m,
    ...     height_datum="mark", tide_system="zero tide", correction_basis="test",
    ...     gravity=9.8*u.m/u.s**2, acquisition_id="visit", reference="report")
    >>> occupation_record({"a":v}, {"a":mark})["observations"].ids
    ('a',)
    """
    from gmeterpy.analysis import AbsoluteOccupation

    if (
        not isinstance(visits, Mapping)
        or not visits
        or not all(isinstance(v, AbsoluteOccupation) for v in visits.values())
    ):
        raise ValueError("Supply occupations keyed by visit ID")
    epochs = {} if epochs is None else epochs
    heights = {} if heights is None else heights
    if not all(isinstance(item, Mapping) for item in (marks, epochs, heights)):
        raise TypeError("Supply mappings keyed by visit ID")
    if set(marks) != set(visits) or (set(epochs) | set(heights)) - set(visits):
        raise ValueError("Check mark, epoch and height keys against visit IDs")
    first = next(iter(visits.values()))
    samples = {}
    evidence = {}
    acquisitions = set()
    observations = set()
    for key, v in visits.items():
        if (
            v.tide_system != first.tide_system
            or v.correction_basis != first.correction_basis
        ):
            raise ValueError("Incompatible tide system or correction basis")
        if v.acquisition_id in acquisitions or observations.intersection(
            v.observation_ids
        ):
            raise ValueError("Reused acquisition or observation")
        acquisitions.add(v.acquisition_id)
        observations.update(v.observation_ids)
        loc = v.locate(marks[key], epoch=epochs.get(key), height=heights.get(key))
        samples[key] = _sample(loc)
        evidence[key] = _visit(v)
        evidence[key]["report"] = loc.site

    parents = ObservationVector(
        tuple(visits), Quantity.stack(v.gravity for v in visits.values())
    )
    rows = _occupation_rows(parents.ids, differences, means)
    values = (
        parents.values
        if differences is None and means is None
        else _combine(parents, rows)
    )
    return _record(
        first.tide_system,
        first.correction_basis,
        samples,
        rows,
        values,
        parents,
        evidence,
        dict(kind="occupations"),
        marks,
    )


def _readings(item, marks):
    rows = item.traverse.readings
    locations = item.levels.locate(marks)
    cert = item.calibration
    evidence = {}
    for row, loc in zip(item.table.itertuples(), locations, strict=True):
        changes = {name: 1000 * getattr(row, name) for name in rows.active_corrections}
        changes.update(c_scale=row.scale_ugal, c_height=row.transfer_ugal)
        evidence[row.id] = dict(
            point=row.point,
            installation=loc.installation,
            state=item.traverse.state,
            accepted=loc.accepted,
            decisions=row.decisions,
            source=(row.source, row.source_line),
            sensor=loc.sensor.site,
            sensor_offset=loc.sensor.offset,
            report_offset=loc.report.offset,
            report=loc.report.site,
            solution=loc.report.reference,
            epoch=loc.report.site.position.epoch,
            initial_ugal=1000 * row.g,
            changes_ugal=changes,
            result_ugal=row.observed_ugal,
            calibration=cert.key,
            basis=cert.basis,
            reference=cert.reference,
        )
    return evidence


def _network_map(fit, pairs, reference):
    from gmeterpy.analysis._linear import projection

    problem = fit.problem
    gain = projection(problem.matrix, problem.working_covariance())
    effects = {problem.model.reference: np.zeros(gain.shape[1])}
    labels = []
    for (kind, key), row in zip(problem.labels, gain, strict=True):
        if kind == "gravity":
            effects[key] = row
        if kind == "shift":
            key = (key.meter, _utc(key.at))
        labels.append((kind, key))
    return dict(
        kind="network",
        reference=_label(reference, "reference"),
        campaign=problem.epoch,
        datum=problem.model.reference,
        drift=problem.model.drift,
        weighting=problem.model.weighting,
        labels=tuple(labels),
        parameters=fit.parameters,
        centres_ugal=(problem.matrix @ problem._centre()).tolist(),
        coefficients=[(effects[b] - effects[a]).tolist() for a, b in pairs],
    )


def network_record(fit, marks, differences, *, epoch, correction_basis, reference):
    """Prepare adjusted end-minus-start differences from relative readings.

    Parameters
    ----------
    fit : RelativeNetworkFit
        Single-epoch adjustment of calibrated traverses with raw reading
        ancestry. Reduced input blocks cannot supply that ancestry.
    marks : mapping of str to SurveyMark
        Every assigned point, including exclusions, in one frame. Heights
        follow the ellipsoid normal from each physical mark.
    differences : mapping of str to pair of str
        Output IDs and (start, end) point labels, in requested order.
    epoch : Epoch
        Representative UTC instant within the accepted campaign interval.
        Gravity at each mark is assumed constant for the campaign. A single
        solution must cover the reporting epoch and all readings at a mark.
    correction_basis, reference : str
        Identifier of the physical corrections already included in the
        readings and identifier of the survey report, respectively. Supply
        one common basis for all traverses. The adjusted differences
        must refer to gravity including centrifugal acceleration. The
        exporter cannot verify upstream corrections or apply them.

    Returns
    -------
    dict
        Portable gravity-observations/1 mapping for
        `thegeodesy.data.records.save_record`. Results in µGal retain
        fitted covariance. Each output is end minus start applied to
        gravity magnitudes at the reporting sites. At each site the
        direction is positive down along the local plumb line and the
        centrifugal acceleration is included. The ``correction_sign`` is
        additive for the changes to each parent indication.
        Reduction coefficients multiply the accepted
        parent indications in order, conditional on the fitted weights.
        Subtract the fixed numerical offsets in ``centres_ugal`` first.
        Parameters are in µGal with drift expressed as a one-hour increment.
        Evidence includes rejected readings and signed additive changes in
        µGal. Rebuild the sensor and reporting geometry from the
        retained local ties with `replay_marks`. Unlisted upstream
        corrections are unspecified.

    Raises
    ------
    ValueError
        For reduced inputs, incomplete geometry, incompatible reporting
        levels, invalid epochs or missing directions.
    """
    from gmeterpy.analysis import RelativeNetworkFit

    if not isinstance(fit, RelativeNetworkFit) or fit.problem.tie_blocks:
        raise ValueError("Supply a network fitted directly to calibrated traverses")
    problem = fit.problem
    table = problem.table
    rows = _differences(differences)
    ties = fit.ties(differences.values())
    first = problem.traverses[0]
    height = first.levels.height
    datum = first.levels.height_datum
    if (
        _elapsed(epoch, _utc(table.utc.min())) < 0
        or _elapsed(epoch, _utc(table.utc.max())) > 0
    ):
        raise ValueError("Reporting epoch outside the survey interval")

    labels = {p for t in problem.traverses for p in t.traverse.readings.table.point}
    selected = _survey_marks(marks, labels, datum)
    evidence = {}
    for item in problem.traverses:
        if not _same_report(item.levels.height, height):
            raise ValueError("Use one common measured reporting height")
        evidence.update(_readings(item, selected))

    for entry in evidence.values():
        mark = selected[entry["point"]]
        t = entry["epoch"]
        if _elapsed(t, epoch) < 0:
            mark._covering(t, epoch)
        else:
            mark._covering(epoch, t)

    samples = {}
    for pair in ties.pairs:
        for key in pair:
            if key not in samples:
                mark = selected[key]
                samples[key] = _sample(
                    mark.locate(epoch, height, point=f"{mark.id}/report")
                )

    parents = ObservationVector(tuple(table.id), problem.values)
    return _record(
        first.traverse.tide_system,
        correction_basis,
        samples,
        rows,
        ties.gravity,
        parents,
        evidence,
        _network_map(fit, ties.pairs, reference),
        selected,
    )


def replay_marks(record):
    """Rebuild dated marks and verify geometry in a gravity export.

    Parameters
    ----------
    record : mapping
        A loaded gravity record from `occupation_record` or `network_record`
        with original station solutions and measured local ties.

    Returns
    -------
    dict of str to SurveyMark
        Marks by visit ID for occupations or by point label for a relative
        survey. Reapply the archived heights along the tied mark normal.
        For a network, check the sensor and reporting position of every
        reading, including rejections and points outside the output pairs.

    Raises
    ------
    ValueError
        For absent geometry, conflicting solutions, ties, epochs or
        positions, including any changed signed uncertainty response.

    Notes
    -----
    This checks geometry only. It does not refit observations or establish
    the validity of the original survey or the assumption of shared motion.
    """
    try:
        if record["schema"] != "gravity-observations/1":
            raise ValueError("Unknown gravity record")
        marks = {key: SurveyMark(**data) for key, data in record["marks"].items()}
        if not marks:
            raise ValueError("Missing survey marks")
        if scientific_record(_mark_records(marks)) != scientific_record(
            record["marks"]
        ):
            raise ValueError("Incomplete survey mark evidence")
        kind = record["reduction"]["kind"]
        evidence = record["evidence"]
        samples = record["samples"]
        if kind == "occupations":
            if set(marks) != set(samples) or set(evidence) != set(samples):
                raise ValueError("Inconsistent visit geometry")
        elif kind == "network":
            if set(marks) != {item["point"] for item in evidence.values()}:
                raise ValueError("Inconsistent reading geometry")
        else:
            raise ValueError("Unknown gravity reduction")

        if set(samples) != {
            k for row in record["rows"].values() for k in row["samples"]
        }:
            raise ValueError("Missing or unused reporting geometry")
        for key, sample in samples.items():
            mark = marks[key]
            t = sample["epoch"]
            height = sample["offset"].height
            if kind == "occupations":
                visit = evidence[key]
                loc = mark._visit(visit["start"], visit["end"], height, t)
                if scientific_record(loc.site) != scientific_record(visit["report"]):
                    raise ValueError("Inconsistent visit geometry")
            else:
                loc = mark.locate(t, height, point=f"{mark.id}/report")
            if scientific_record(_sample(loc)) != scientific_record(sample):
                raise ValueError("Inconsistent reporting geometry")

        if kind == "network":
            _replay_readings(marks, samples, evidence)
    except (KeyError, AttributeError, TypeError, IndexError) as exc:
        raise ValueError("Incomplete survey geometry") from exc
    return marks


def _same_report(a, b):
    # Allow rounding when converting the same level to metres.
    delta = (a - b).uncertainty
    return (
        isclose(
            float(a.nominal.m_as(u.m)),
            float(b.nominal.m_as(u.m)),
            rel_tol=4 * np.finfo(float).eps,
        )
        and not delta.missing
        and delta.std.magnitude == 0
    )


def _replay_readings(marks, samples, evidence):
    first = next(iter(samples.values()), None)
    if first is None:
        raise ValueError("Missing network samples")
    epoch = first["epoch"]
    _survey_marks(marks, marks, first["height_datum"])
    if any(_elapsed(s["epoch"], epoch) for s in samples.values()):
        raise ValueError("Conflicting reporting epochs")
    heights = [s["offset"].height for s in samples.values()]
    heights.extend(item["report_offset"].height for item in evidence.values())
    for height in heights[1:]:
        if not _same_report(height, heights[0]):
            raise ValueError("Conflicting reporting heights")
    times = [
        _elapsed(item["epoch"], epoch) for item in evidence.values() if item["accepted"]
    ]
    if not times or min(times) > 0 or max(times) < 0:
        raise ValueError("Reporting epoch outside the survey interval")
    installations = {}
    for item in evidence.values():
        if (
            installations.setdefault(item["installation"], item["point"])
            != item["point"]
        ):
            raise ValueError("An installation must use one physical point")
        mark = marks[item["point"]]
        t = item["epoch"]
        if _elapsed(t, epoch) < 0:
            mark._covering(t, epoch)
        else:
            mark._covering(epoch, t)
        for label in ("sensor", "report"):
            offset = item[label + "_offset"]
            location = mark.locate(t, offset.height, point=f"{mark.id}/{label}")
            if (
                offset.mark != mark.id
                or location.reference != item["solution"]
                or scientific_record(location.site) != scientific_record(item[label])
            ):
                raise ValueError("Inconsistent reading position")
