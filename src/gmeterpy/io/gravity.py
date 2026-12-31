"""Exchange reduced gravity, physical support and observation ancestry."""

from collections.abc import Mapping
from math import isclose, isfinite

import numpy as np
from scipy.sparse import csr_matrix
from thegeodesy import analysis, u
from thegeodesy.analysis import ObservationOperator, ObservationRow
from thegeodesy.conventions import tide_system
from thegeodesy.data import ObservationVector
from thegeodesy.data.records import scientific_record
from thegeodesy.fields import FieldSites, ScalarField
from thegeodesy.metrology import Quantity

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


def _record(
    tide, basis, samples, operator, observations, parents, evidence, reduction, marks
):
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
        rows={
            key: dict(kind=row.kind, samples=row.samples, weights=row.weights)
            for key, row in operator.rows.items()
        },
        observations=observations,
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
        result[key] = ObservationRow("difference", tuple(pair), (-1, 1))
    return result


def _occupation_operator(ids, differences, means):
    if means is None and differences is None:
        return ObservationOperator(
            ids, {key: ObservationRow("absolute", (key,), (1,)) for key in ids}
        )

    if means is not None and not isinstance(means, Mapping):
        raise TypeError("Supply means as weights by output ID")

    rows = {} if differences is None else _differences(differences)
    for key, terms in ({} if means is None else means).items():
        if key in rows or not isinstance(terms, Mapping) or not terms:
            raise ValueError("Supply a distinct mean ID and weights by visit")
        rows[key] = ObservationRow.mean(terms)

    return ObservationOperator(ids, rows)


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
        Sums within 1e-14 of unity are normalised before use. The recorded
        coefficients follow `thegeodesy.analysis.ObservationRow.mean`.
        If both reductions are omitted, return the original absolute rows.
        Otherwise output differences then means in the supplied orders.
        Differences promote float16 and float32 samples to binary64.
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
    >>> from gmeterpy.io import gravity_corrections, occupation_record, reporting_sites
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
    >>> record = occupation_record({"a":v}, {"a":mark})
    >>> reporting_sites(record).ids
    ('a',)
    >>> from thegeodesy.data import ObservationVector
    >>> from thegeodesy.fields import ScalarField
    >>> def correction(points):
    ...     height = points.radii - 6370999*u.m
    ...     return ObservationVector(points.ids, height*(-300*u.uGal/u.m))
    >>> delta = gravity_corrections(record, ScalarField(u.uGal, correction, "Earth"))
    >>> delta.values.nominal.m_as(u.uGal).tolist()
    [-300.0]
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
    operator = _occupation_operator(parents.ids, differences, means)
    observations = (
        parents if differences is None and means is None else operator.apply(parents)
    )

    return _record(
        first.tide_system,
        first.correction_basis,
        samples,
        operator,
        observations,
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


def _network_map(fit, operator, reference):
    problem = fit.problem
    gain = fit._adjustment.gain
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
        coefficients=(
            operator.matrix @ np.stack([effects[key] for key in operator.ids])
        ).tolist(),
    )


def network_record(fit, marks, differences, *, epoch, correction_basis, reference):
    """Prepare adjusted end-minus-start differences from relative readings.

    Parameters
    ----------
    fit : RelativeNetworkFit
        Single-epoch least-squares adjustment of calibrated traverses
        with raw reading ancestry. Huber estimates have no fixed linear
        reduction. Reduced input blocks cannot supply that ancestry.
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
        For Huber fits, reduced inputs, incomplete geometry, incompatible
        reporting levels, invalid epochs or missing directions.
    """
    from gmeterpy.analysis import RelativeNetworkFit

    if not isinstance(fit, RelativeNetworkFit) or fit.problem.tie_blocks:
        raise ValueError("Supply a network fitted directly to calibrated traverses")
    if fit.huber is not None:
        raise ValueError("Network records require a fixed linear gain")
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

    operator = ObservationOperator(tuple(samples), rows)
    parents = ObservationVector(tuple(table.id), problem.values)
    return _record(
        first.traverse.tide_system,
        correction_basis,
        samples,
        operator,
        ObservationVector(tuple(operator.rows), ties.gravity),
        parents,
        evidence,
        _network_map(fit, operator, reference),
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
    marks, _ = _replay_geometry(record)
    return marks


def reporting_sites(record):
    """Recover ordered, dated sites for computing a reporting-level field.

    Parameters
    ----------
    record : mapping
        A gravity export from `occupation_record` or `network_record`,
        optionally restored with `thegeodesy.data.records.load_record`.

    Returns
    -------
    thegeodesy.fields.FieldSites
        Verified reporting locations in parent order for occupations.
        Visits may refer to the same physical mark at distinct UTC epochs.
        For networks, follow the saved observation order and include each
        endpoint once, at its first occurrence from start to end. Ties,
        motion and offsets retain their signed measurement responses.

    Raises
    ------
    ValueError
        For inconsistent marks, offsets, epochs or reading evidence.

    Notes
    -----
    The reporting offset follows the ellipsoid normal at the tied mark.
    The archived sensor positions and rejected observations are checked
    during network replay. They are excluded from the field supports.
    See `occupation_record` for an example.
    """
    _, sites = _replay_geometry(record)
    return sites


def gravity_corrections(record, field):
    """Reduce a prescribed additive correction at the reporting sites.

    Parameters
    ----------
    record : mapping
        A gravity export as for `reporting_sites`. It must describe
        downward gravity magnitude with additive corrections.
    field : thegeodesy.fields.ScalarField
        Model of the signed change in gravity, with acceleration units.
        It must return one active value for every dated reporting site.
        A positive correction increases the gravity magnitude. The caller
        checks the tide system and which terms are already included.

    Returns
    -------
    thegeodesy.data.ObservationVector
        Changes in µGal in observation order. Apply the recorded absolute,
        end-minus-start or weighted mean row to the corrections. Shared
        source effects propagate through the same row. The caller can add
        these changes to the recorded values or analyse them separately.

    Raises
    ------
    TypeError, ValueError
        For invalid geometry, directions, weights, units, masks or IDs,
        or inconsistent reduced values or signed uncertainty responses.

    Notes
    -----
    The function leaves the record unchanged. It evaluates a prescribed
    change at the reported locations. It cannot replace a correction to
    individual drops or readings that would require a new adjustment.
    For a network, check each saved difference against the fitted
    endpoints and the centred parent readings. The recorded coefficients
    act on signed responses without centring because the numerical offsets
    are fixed. This checks consistency without refitting the network or
    authenticating its ancestry. Use a trusted record.
    Replay uses `thegeodesy.analysis.verify_linear_map` with an input-only
    rounding scale. Occupation means retain their sample order and centre.
    Network and occupation corrections promote float16 and float32
    samples to binary64 before subtraction. Replay also accepts older
    records that rounded all differences at sample precision. The comparison uses
    the same binary64 rounding bound for all records.
    See `occupation_record` for a runnable example.
    """
    if not isinstance(field, ScalarField):
        raise TypeError("Supply a scalar correction field")
    if not isinstance(record, Mapping) or any(
        record.get(key) != value
        for key, value in (
            ("observable", "gravity-magnitude"),
            ("direction", "downward"),
            ("correction_sign", "additive"),
            ("centrifugal", "included"),
        )
    ):
        raise ValueError("Expected additive corrections to downward gravity magnitude")
    sites = reporting_sites(record)
    try:
        observations = record["observations"]
        stored = record["rows"]
        if (
            not isinstance(observations, ObservationVector)
            or any(observations.mask)
            or set(stored) != set(observations.ids)
        ):
            raise ValueError("Inconsistent gravity observation rows")
        observations.values.to(u.uGal)
        rows = {k: ObservationRow(**stored[k]) for k in observations.ids}
        if record["reduction"]["kind"] == "network" and any(
            r.kind != "difference" for r in rows.values()
        ):
            raise ValueError("Expected directed network differences")
        operator = ObservationOperator(sites.ids, rows)
        _verify_reduction(record, operator)
    except (TypeError, KeyError, AttributeError) as exc:
        raise ValueError("Invalid gravity observation rows") from exc

    correction = field.sample(sites).rows
    return operator.apply(
        ObservationVector(sites.ids, correction.values.to(u.uGal), correction.mask)
    )


def _check_reduction(
    name, saved, inputs, matrix, terms, *, centres=None, intermediates=()
):
    """Check a saved µGal reduction and its signed source responses."""
    try:
        analysis.verify_linear_map(
            matrix,
            inputs,
            saved,
            summation_length=terms,
            include_output=False,
            centres=centres,
            conversion_basis="recorded",
            intermediates=intermediates,
        )
    except (ValueError, FloatingPointError) as exc:
        if str(exc) == "Unexplained uncertainty source":
            raise ValueError(f"{name} has an unexplained uncertainty source") from exc
        if str(exc).startswith("Inconsistent signed response"):
            raise ValueError(
                f"{name} uncertainty disagrees with the declared reduction"
            ) from exc
        if str(exc) == "Output values disagree with the linear reduction":
            raise ValueError(
                f"{name} gravity disagrees with the declared reduction"
            ) from exc
        raise ValueError(f"{name} reduction: {exc}") from exc


class _LegacyReplayOperator(ObservationOperator):
    """Preserve sample precision before stacking differences with means."""

    def apply(self, samples):
        nominal = samples.values.nominal
        kinds = {row.kind for row in self.rows.values()}
        if "difference" not in kinds:
            return super().apply(samples)

        if nominal.dtype.kind in "iu" and "mean" in kinds:
            # Subtract integer endpoints exactly with the public operator.
            # Only the subsequent stack with a mean rounds to binary64.
            def reduce_row(key, row):
                part = ObservationOperator(row.samples, {key: row})
                value = part.apply(samples.take(row.samples)).values[0]
                return value.with_nominal(value.nominal.astype(float))

            values = Quantity.stack(reduce_row(k, r) for k, r in self.rows.items())
            return ObservationVector(tuple(self.rows), values)

        result = super().apply(samples)
        if nominal.dtype not in (np.float16, np.float32):
            return result

        readings = dict(zip(self.ids, nominal.magnitude, strict=True))
        levels = result.values.nominal
        for i, row in enumerate(self.rows.values()):
            if row.kind != "difference":
                continue
            start, end = row.samples
            levels.magnitude[i] = readings[end] - readings[start]
        if kinds == {"difference"}:
            levels = levels.astype(nominal.dtype)
        return ObservationVector(result.ids, result.values.with_nominal(levels))


def _occupation_replays(inputs, observations, operator):
    """Yield whole-vector replays in the recorded parent units."""
    legacy = _LegacyReplayOperator(operator.ids, operator.rows)
    differences = [r.samples for r in operator.rows.values() if r.kind == "difference"]
    if not differences or inputs.nominal.dtype not in (np.float16, np.float32):
        yield inputs, legacy
        return

    # Conversion retains the original samples, but rebuilding the output
    # resets its origin. Output units can suggest which input to try first.
    units = dict.fromkeys((inputs.nominal.units, inputs.original_unit))
    hints = (observations.original_unit, observations.nominal.units)
    for unit in sorted(units, key=lambda unit: unit not in hints):
        working = inputs.to(unit)
        nominal = working.nominal
        # Only the promoted writer could produce a finite vector if
        # any difference would overflow at sample precision.
        limit = np.finfo(nominal.dtype)
        threshold = float(limit.max) + 2.0 ** (limit.maxexp - limit.nmant - 2)
        levels = dict(zip(operator.ids, map(float, nominal.magnitude), strict=True))
        changes = [levels[b] - levels[a] for a, b in differences]
        if all(abs(change) < threshold for change in changes):
            # Only a differences-only stack retains sample precision.
            # Probe its display conversion without touching any responses.
            if len(differences) == len(operator.rows):
                narrow = u.Quantity(np.asarray(changes, dtype=nominal.dtype), unit)
                with np.errstate(over="ignore"):
                    if not np.isfinite(narrow.m_as(u.uGal)).all():
                        yield working, operator
                        continue
            yield working, legacy
        yield working, operator


def _verify_reduction(record, operator):
    """Check that field weights describe the archived gravity observations."""
    parents = record["parents"]
    if not isinstance(parents, ObservationVector) or any(parents.mask):
        raise ValueError("Expected active parent observations")
    observations = record["observations"].values
    saved = observations.to(u.uGal)
    if record["reduction"]["kind"] == "network":
        _verify_network(record, operator, parents, saved)
        return

    inputs = parents.take(operator.ids, require_all=True).values
    # Earlier exports used a different summation order for means.
    terms = max(len(r.samples) for r in operator.rows.values())
    for working, replay in _occupation_replays(inputs, observations, operator):
        try:
            _check_reduction("Occupation", saved, working, replay, terms)
        except ValueError as exc:
            if str(exc.__cause__) != "Output values disagree with the linear reduction":
                raise
            mismatch = exc
        else:
            return
    raise mismatch


def _network_numbers(values):
    """Check before NumPy can discard units, masks or imaginary parts."""
    if isinstance(values, (tuple, list)):
        for item in values:
            _network_numbers(item)
    elif (
        hasattr(values, "units")
        or hasattr(values, "unit")
        or np.ma.isMaskedArray(values)
        or np.asarray(values).dtype.kind not in "iuf"
    ):
        raise ValueError("Expected bare real network coefficients and centres")


def _verify_network(record, operator, parents, saved):
    """Replay the directed contrasts from two archived stages of the fit."""
    reduction = record["reduction"]
    _network_numbers(reduction["coefficients"])
    _network_numbers(reduction["centres_ugal"])
    a = np.asarray(reduction["coefficients"], dtype=float)
    centres = np.asarray(reduction["centres_ugal"], dtype=float)
    if (
        a.shape != (len(operator.rows), len(parents.ids))
        or centres.shape != (len(parents.ids),)
        or not np.isfinite(a).all()
        or not np.isfinite(centres).all()
    ):
        raise ValueError("Invalid network coefficients or centres")

    evidence = record["evidence"]
    if {key for key, item in evidence.items() if item["accepted"]} != set(parents.ids):
        raise ValueError("Network parents must match the accepted readings")
    points, states = {}, {}
    for i, key in enumerate(parents.ids):
        entry = evidence[key]
        points.setdefault(entry["point"], []).append(i)
        states.setdefault(entry["state"], []).append(i)

    # A unit change at a point must map to its signed incidence column.
    # Each instrument zero must cancel, including its numerical centre.
    expected = operator.matrix.tocsc()
    columns = {key: i for i, key in enumerate(operator.ids)}
    for point in points.keys() | columns.keys():
        incidence = (
            expected[:, columns[point]].toarray().ravel() if point in columns else 0.0
        )
        if not np.allclose(
            a[:, points.get(point, [])].sum(axis=1), incidence, rtol=0, atol=1e-10
        ):
            raise ValueError(
                "Network coefficients disagree with the reporting direction"
            )
    for indices in states.values():
        if not np.all(centres[indices] == centres[indices[0]]) or not np.allclose(
            a[:, indices].sum(axis=1), 0, rtol=0, atol=1e-10
        ):
            raise ValueError("Network contrast depends on an instrument zero")

    labels = reduction["labels"]
    parameters = reduction["parameters"].to(u.uGal)
    datum = reduction["datum"]
    gravity = {key: i for i, (kind, key) in enumerate(labels) if kind == "gravity"}
    if (
        parameters.nominal.shape != (len(labels),)
        or len(gravity) != sum(kind == "gravity" for kind, _ in labels)
        or datum not in points
        or set(gravity) != points.keys() - {datum}
    ):
        raise ValueError("Inconsistent network gravity parameters or datum")
    # The datum has no fitted column. Make its exact zero explicit when
    # needed to represent a two-term sum with a single fitted parameter.
    if len(labels) == 1:
        gravity[datum] = 1
        parameters = Quantity.stack([parameters[0], Quantity.exact(0 * u.uGal)])
    selection = np.zeros((len(operator.ids), len(parameters.nominal)))
    for i, point in enumerate(operator.ids):
        if point in gravity:
            selection[i, gravity[point]] = 1
    endpoints = csr_matrix(operator.matrix @ selection)
    _check_reduction("Network", saved, parameters, endpoints, 2)

    # A small net reading coefficient can hide two large contributions
    # from the separately rounded endpoints. Preserve the recorded input
    # unit so conversion before centring is counted only when needed.
    _check_reduction(
        "Network",
        saved,
        parents.values,
        csr_matrix(a),
        len(parents.ids),
        centres=centres * u.uGal,
        intermediates=((endpoints, parameters),),
    )


def _replay_geometry(record):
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

        # Serialisation may sort mapping keys. Only the observation and
        # parent vectors and the directed endpoints carry physical order.
        rows = record["rows"]
        outputs = record["observations"].ids
        if set(rows) != set(outputs):
            raise ValueError("Inconsistent gravity observation rows")
        endpoints = dict.fromkeys(k for key in outputs for k in rows[key]["samples"])
        if set(samples) != set(endpoints):
            raise ValueError("Missing or unused reporting geometry")
        order = record["parents"].ids if kind == "occupations" else tuple(endpoints)
        if set(order) != set(samples):
            raise ValueError("Inconsistent visit parents and reporting geometry")

        locations = {}
        for key in order:
            sample = samples[key]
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
            locations[key] = loc.site
            if scientific_record(_sample(loc)) != scientific_record(sample):
                raise ValueError("Inconsistent reporting geometry")

        if kind == "network":
            _replay_readings(marks, samples, evidence)
    except (KeyError, AttributeError, TypeError, IndexError) as exc:
        raise ValueError("Incomplete survey geometry") from exc
    return marks, FieldSites(locations)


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
