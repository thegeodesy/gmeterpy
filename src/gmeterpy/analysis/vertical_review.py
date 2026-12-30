"""Review the effect of omitting complete measurement sets."""

from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from thegeodesy import analysis, u

from .vertical import (
    VerticalSurveyFit,
    _vertical_graph,
    _vertical_inputs,
    fit_vertical_survey,
)


@dataclass(frozen=True)
class VerticalReview:
    """Full fit and advisory comparisons in input set order.

    All tables use metres and µGal. Amplitudes multiply powers of h / 1 m.
    Shifts are refit minus full, prediction errors are observed minus
    predicted. Each refit estimates its own scatter for equal weights.
    A reported standard uncertainty belongs to a prediction, never to
    the shift between dependent fits. Failed omissions carry an error.
    """

    fit: VerticalSurveyFit
    transfers: pd.DataFrame
    omissions: pd.DataFrame
    predictions: pd.DataFrame
    comparison: pd.DataFrame
    observations: pd.DataFrame
    graph: pd.DataFrame
    weighting: str

    interval: tuple[float, float] | None = None
    allow_extrapolation: bool = False

    def report(self, *, gradients=(), mean_gradients=(), destination=None):
        """Collect fit results and review tables for JSON serialisation.

        Parameters
        ----------
        gradients : iterable of float, optional
            Upward heights in metres for local gradient queries.
        mean_gradients : iterable of pairs of float, optional
            Distinct height pairs in metres for mean gradient queries.
        destination : float, optional
            Additional fixed destination in metres for maximum transfer
            uncertainty. The source varies over the review interval.

        Returns
        -------
        dict
            Nominal amplitudes in µGal for powers of h / 1 m starting
            at one, their covariance in µGal² and labelled diagnostics.
            Gradients use µGal/m. The interval summary uses exact heights
            and reports the signed departure at its absolute maximum.
            Missing values are null. This summary cannot restore sources.

        Raises
        ------
        ValueError
            For invalid queries or extrapolation without permission in
            review_vertical_survey.

        Examples
        --------
        >>> import pandas as pd
        >>> from gmeterpy.analysis import review_vertical_survey
        >>> rows = pd.DataFrame(dict(runn=[1,2],level_1=[0,0],
        ...                          level_2=[1000,1000],delta_g=[-299,-301]))
        >>> result = review_vertical_survey(rows, station="A", height_datum="mark",
        ...                                 degree=1, omissions=False)
        >>> round(result.report()["interval"]["mean_gradient"]["value"])
        -300
        """
        import json

        def records(table):
            # Preserve integer and tuple IDs and map missing fields to null.
            return json.loads(table.to_json(orient="records", double_precision=15))

        fit = self.fit

        def keyed(table):
            # Store the index separately when an input field already uses this name.
            result = records(table)
            for row, key in zip(result, table.index.tolist(), strict=True):
                if "observation_id" in row:
                    name = "source_observation_id"
                    while name in row:
                        name = "source_" + name
                    row[name] = row.pop("observation_id")
                row["observation_id"] = key
            return result

        return dict(
            **_profile_report(self, gradients, mean_gradients, destination),
            station=fit.profile.station,
            height_datum=fit.profile.height_datum,
            height_range_m=list(fit.profile.height_range),
            dof=int(fit.dof),
            degree=int(fit.amplitudes.nominal.size),
            amplitudes_ugal=fit.amplitudes.nominal.magnitude.tolist(),
            covariance_ugal2=fit.amplitudes.covariance(
                fit.amplitudes
            ).magnitude.tolist(),
            level_std_ugal=None
            if fit.level_std is None
            else float(fit.level_std.magnitude),
            estimator="Huber" if fit.huber is not None else "least squares",
            weighting=self.weighting,
            score="tie RMS" if self.graph.empty else "centred level RMS per contrast",
            observations=keyed(self.observations),
            ties=keyed(fit.diagnostics),
            sets=records(fit.set_diagnostics.reset_index()),
            transfers=records(self.transfers),
            omissions=records(self.omissions),
            held_out=keyed(self.predictions),
            comparison=records(self.comparison),
        )

    def plot(self, *, highlight=None):
        """Plot the fitted change from the lowest level and tie residuals.

        Parameters
        ----------
        highlight : optional
            Run identifier as stored in the input, including the campaign
            where present. Highlight the set in orange.

        Returns
        -------
        matplotlib.figure.Figure
            Profile with pointwise ±1 standard uncertainty at fixed
            heights and observed minus fitted residuals in fit order.
            For derived differences, relative levels are aligned to
            the curve by subtracting the mean discrepancy within each
            component. This display convention uses equal weights even
            when the fit uses a supplied level covariance.
            The caller controls display and saving.

        Raises
        ------
        ValueError
            If the requested set is absent.
        """
        import matplotlib.pyplot as plt

        fit = self.fit
        rows = fit.table
        if highlight is not None and highlight not in set(rows.runn):
            raise ValueError("Unknown measurement set")
        low, high = fit.profile.height_range
        h = np.linspace(low, high, 201)
        design = np.vander(h, fit.amplitudes.nominal.size + 1, increasing=True)[:, 1:]
        contrast = design - design[0]
        covariance = fit.amplitudes.covariance(fit.amplitudes).magnitude
        std = np.sqrt(np.maximum(0, np.sum((contrast @ covariance) * contrast, axis=1)))
        y = fit.profile.difference(low, h)

        fig, (profile, residual) = plt.subplots(
            1, 2, figsize=(10, 4), layout="constrained"
        )
        fig.suptitle(fit.profile.station)
        profile.plot(h, y, color="C0")
        profile.fill_between(
            h, y - std, y + std, alpha=0.25, label="±1 standard uncertainty"
        )
        profile.set(
            xlabel=f"Height above {fit.profile.height_datum} (m)",
            ylabel=f"Gravity change from {low:g} m (µGal)",
        )
        if not self.graph.empty:
            _, levels = _vertical_graph(self.observations)
            first = True
            for run, blocks in levels.items():
                for heights, gravity in blocks:
                    predicted = fit.profile.difference(low, heights)
                    aligned = gravity + np.mean(predicted - gravity)
                    profile.scatter(
                        heights,
                        aligned,
                        color="C1" if run == highlight else "C0",
                        edgecolors="white",
                        linewidths=0.6,
                        zorder=4 if run == highlight else 3,
                        label="Aligned levels" if first else None,
                    )
                    first = False
        profile.legend()
        residual.axhline(0, color="0.6", linewidth=0.8)
        residual.scatter(
            np.arange(len(rows)),
            rows.residual_ugal,
            c=["C1" if key == highlight else "C0" for key in rows.runn],
        )
        if highlight is not None:
            label = (
                "/".join(map(str, highlight))
                if isinstance(highlight, tuple)
                else str(highlight)
            )
            residual.plot([], [], "o", color="C1", label=f"Set {label}")
            residual.legend()
        if len(rows) <= 20:
            residual.set_xticks(
                np.arange(len(rows)), list(map(str, rows.index)), rotation=60
            )
            residual.set_xlabel("Tie ID")
        else:
            ticks = np.linspace(0, len(rows) - 1, 8, dtype=int)
            residual.set_xticks(ticks, ticks + 1)
            residual.set_xlabel("Tie position in fit")
        residual.set_ylabel("Observed minus fitted (µGal)")
        return fig


def _profile_report(review, gradients, mean_gradients, destination):
    """Use the same interval and extrapolation policy as the omission analysis."""
    fit = review.fit
    lo, hi = fit.profile.height_range
    low, high = review.interval or (lo, hi)
    ends = (low * u.m, high * u.m)
    options = dict(allow_extrapolation=review.allow_extrapolation)

    def estimate(value):
        return dict(
            value=float(value.nominal.magnitude),
            std=float(value.uncertainty.std.magnitude),
        )

    def outside(*heights):
        return any(not lo <= h <= hi for h in heights)

    def maximum(target=None):
        std, x, y = fit.max_transfer_uncertainty(*ends, destination=target, **options)
        return dict(
            std_ugal=float(std.magnitude),
            source_m=float(x.magnitude),
            target_m=float(y.magnitude),
            extrapolated=outside(x.magnitude, y.magnitude),
        )

    minimum, maximum_gradient = fit.gradient_range(*ends, **options)
    departure, height = fit.max_secant_departure(*ends, **options)
    interval = dict(
        lower_m=float(low),
        upper_m=float(high),
        extrapolated=outside(low, high),
        mean_gradient=estimate(fit.mean_gradient(*ends, **options)),
        minimum_gradient=estimate(minimum),
        maximum_gradient=estimate(maximum_gradient),
        secant_departure_ugal=dict(
            height_m=float(height.nominal.magnitude), **estimate(departure)
        ),
        maximum_transfer=maximum(),
    )
    if destination is not None:
        interval["fixed_destination"] = maximum(float(destination) * u.m)
    local = []
    for height in gradients:
        h = float(height)
        if not np.isfinite(h):
            raise ValueError("Expected finite gradient height")
        local.append(
            dict(
                height_m=h,
                extrapolated=outside(h),
                **estimate(fit.gradient(h * u.m, **options)),
            )
        )
    means = []
    for source, target in mean_gradients:
        a, b = float(source), float(target)
        means.append(
            dict(
                source_m=a,
                target_m=b,
                extrapolated=outside(a, b),
                **estimate(fit.mean_gradient(a * u.m, b * u.m, **options)),
            )
        )
    return dict(
        interval=interval, gradient_unit="µGal/m", gradients=local, mean_gradients=means
    )


@dataclass
class _Score:
    """Pool errors after eliminating one arbitrary zero per floating block."""

    count: int = 0
    squares: float = 0.0

    def add(self, errors, *, centre=False):
        if len(errors) <= int(centre):
            return
        if centre:
            errors = errors - errors.mean()
        self.count += len(errors) - int(centre)
        self.squares += float(errors @ errors)

    @property
    def rms(self):
        return np.sqrt(self.squares / self.count) if self.count else None


def _subset(rows, options):
    options = options.copy()
    if (cov := options.get("tie_covariance")) is not None:
        options["tie_covariance"] = cov.reindex(index=rows.index, columns=rows.index)
    if (cov := options.get("level_covariance")) is not None:
        keep = set(rows.runn)
        keys = [k for k in cov.index if k[0] in keep]
        options["level_covariance"] = cov.reindex(index=keys, columns=keys)
    if (huber := options.get("huber")) is not None:
        if isinstance(huber.groups, Mapping):
            huber = replace(huber, groups={k: huber.groups[k] for k in rows.index})
        if isinstance(huber.cutoff, Mapping):
            if not isinstance(huber.groups, Mapping):
                raise ValueError(
                    "Use explicit group IDs for per-group cutoffs in refits"
                )
            huber = replace(
                huber, cutoff={k: huber.cutoff[k] for k in huber.groups.values()}
            )
        options["huber"] = huber
    return options


def _peak(delta, low, high):
    # All extrema of the difference polynomial occur at endpoints or its vertex.
    heights = [low, high]
    if len(delta) == 2 and delta[1]:
        vertex = -delta[0] / (2 * delta[1])
        if low < vertex < high:
            heights.append(vertex)
    values = np.polynomial.polynomial.polyval(heights, [0, *delta])
    return np.ptp(values)


def _transfer(fit, a, b):
    low, high = fit.profile.height_range
    change = fit.difference(a * u.m, b * u.m, allow_extrapolation=True)
    return dict(
        source_m=a,
        target_m=b,
        change_ugal=float(change.nominal.magnitude),
        std_ugal=float(change.uncertainty.std.magnitude),
        extrapolated=bool(min(a, b) < low or max(a, b) > high),
    )


def _prepare_review(ties, station, options):
    """Select independent contrasts only for differences of shared levels."""
    if "station" in ties and (
        ties.station.isna().any() or not ties.station.eq(station).all()
    ):
        raise ValueError("Check station on every source row")
    if options.get("tie_covariance") is None:
        graph, levels = _vertical_graph(ties)
        tolerance = (
            32
            * np.finfo(float).eps
            * ties.delta_g.abs().groupby(ties.runn).transform("sum")
        )
        bad = graph.closure_ugal.abs() > tolerance
        if bad.any():
            raise ValueError(
                f"Nonclosing derived ties {ties.index[bad].tolist()}. For independent ties supply tie_covariance"
            )
        ties = ties[graph.tree_edge]
        weighting = (
            "equal level variance"
            if options.get("level_covariance") is None
            else "level covariance"
        )
    else:
        graph, levels = pd.DataFrame(), None
        weighting = "tie covariance"
    return ties, graph, levels, weighting


def validate_vertical_survey(
    ties, *, station, height_datum, degree=2, level_covariance=None, tie_covariance=None
):
    """Check whether directed ties support a vertical fit without estimating it.

    Parameters
    ----------
    ties : pandas.DataFrame
        Directed differences with the columns of fit_vertical_survey.
    station, height_datum : str
        Physical point and common upward height origin.
    degree : {1, 2}, optional
        Requested polynomial degree, default 2.
    level_covariance, tie_covariance : pandas.DataFrame, optional
        Known covariance in µGal² keyed by (run, mm) or tie ID. Supply
        at most one. With neither, require residual degrees of freedom.

    Returns
    -------
    dict
        Counts, design rank, degrees of freedom, height coverage in metres,
        weighting and IDs of redundant derived ties. No model is fitted.

    Raises
    ------
    ValueError
        For inconsistent observations, invalid covariance, rank loss or
        missing redundancy when estimating scatter.

    Examples
    --------
    >>> import pandas as pd
    >>> rows = pd.DataFrame(dict(runn=[1,2],level_1=[0,0],
    ...                          level_2=[1000,1000],delta_g=[-299,-301]))
    >>> validate_vertical_survey(rows, station="A", height_datum="mark", degree=1)["dof"]
    1
    """
    options = dict(level_covariance=level_covariance, tie_covariance=tie_covariance)
    selected, graph, _, weighting = _prepare_review(ties, station, options)
    station, datum, estimate, h, design, y, cov = _vertical_inputs(
        selected, station=station, height_datum=height_datum, degree=degree, **options
    )
    if (
        not np.isfinite(y).all()
        or not np.isfinite(cov).all()
        or not np.allclose(cov, cov.T, rtol=1e-12, atol=0)
    ):
        raise ValueError("Expected finite ties and finite symmetric covariance")
    try:
        factor = np.linalg.cholesky(cov)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Expected positive definite tie covariance") from exc
    rank = int(np.linalg.matrix_rank(np.linalg.solve(factor, design)))
    if rank < degree:
        raise ValueError("Insufficient rank for requested degree")
    if estimate and len(selected) <= rank:
        raise ValueError("Need redundant ties to estimate level scatter")
    return dict(
        station=station,
        height_datum=datum,
        degree=int(degree),
        records=len(ties),
        sets=ties.runn.nunique(),
        retained=len(selected),
        rank=rank,
        dof=len(selected) - rank,
        weighting=weighting,
        height_range_m=[float(h.min()), float(h.max())],
        redundant_ids=[] if graph.empty else graph.index[~graph.tree_edge].tolist(),
    )


def review_vertical_survey(
    ties,
    *,
    station,
    height_datum,
    degree=2,
    transfers=(),
    interval=None,
    compare=False,
    omissions=True,
    allow_extrapolation=False,
    **options,
):
    """Assess sensitivity to omitting each complete measurement set.

    Parameters
    ----------
    ties : pandas.DataFrame
        Directed differences as for fit_vertical_survey. Consistent
        cycles of derived differences are reduced to a forest for fitting.
        Supply tie_covariance for independently observed differences.
    station, height_datum : str
        Physical point and common height origin.
    degree : {1, 2}, optional
        Degree of the reported profile, default 2.
    transfers : iterable of pairs of float, optional
        Source and target heights in metres, positive upwards.
    interval : pair of float, optional
        Increasing limits in metres for the maximum absolute change
        over all transfers. Defaults to full survey coverage.
    compare : bool, optional
        Compare both degrees by holding out entire runs. For derived
        differences, centre level errors within each connected component
        and divide their pooled sum of squares by the number of independent
        contrasts before taking the square root. For supplied tie covariance,
        score observed differences directly. Scores are unweighted in µGal.
        Failed refits invalidate both scores.
    omissions : bool, optional
        Refit after removing each set (default True). Comparison
        requires these refits even if the tables are suppressed.
    allow_extrapolation : bool, optional
        Permit requests beyond full survey coverage. Refits always
        flag reduced coverage, including for held-out predictions.
    **options
        Covariance and Huber options of fit_vertical_survey. Use explicit
        group IDs when supplying group-specific cutoffs.

    Returns
    -------
    VerticalReview
        Predictions, shifts and failures. No observations are rejected.
        Scores describe this survey and can reflect shared errors across sets.

    Raises
    ------
    ValueError
        For invalid full fits, transfers or intervals.

    Examples
    --------
    >>> import pandas as pd
    >>> rows = pd.DataFrame(dict(runn=[1, 2], level_1=[0, 0],
    ...                          level_2=[1000, 1000], delta_g=[-300, -302]))
    >>> review = review_vertical_survey(rows, station="A", height_datum="mark",
    ...                                 degree=1, transfers=[(0, 1)])
    >>> round(float(review.transfers.change_ugal.iloc[0]))
    -301
    """
    options.update(station=station, height_datum=height_datum)
    original = ties.copy()
    ties, graph, levels, weighting = _prepare_review(original, station, options)
    fit = fit_vertical_survey(ties, degree=degree, **options)
    low, high = fit.profile.height_range if interval is None else map(float, interval)
    pairs = [(float(a), float(b)) for a, b in transfers]
    if not low < high or not np.isfinite([(low, high), *pairs]).all():
        raise ValueError("Expected finite transfers and increasing interval")
    lo, hi = fit.profile.height_range
    if not allow_extrapolation and any(
        min(a, b) < lo or max(a, b) > hi for a, b in [(low, high), *pairs]
    ):
        raise ValueError("Outside measured height range")
    full = [_transfer(fit, *pair) for pair in pairs]
    checks, held, scores = [], [], []
    for order in [1, 2] if compare else [degree] if omissions else []:
        total = _Score()
        inside = _Score()
        predicted = extrapolated = 0
        failures = []
        for run, group in original.groupby(original.runn, sort=False, observed=True):
            kept = ties[~ties.index.isin(group.index)]
            record = dict(runn=run, error=None)
            try:
                refit = fit_vertical_survey(
                    kept, degree=order, **_subset(kept, options)
                )
            except (
                ValueError,
                np.linalg.LinAlgError,
                analysis.ConvergenceError,
            ) as exc:
                failures.append(f"{run}: {exc}")
                if order == degree and omissions:
                    checks.append(dict(record, error=str(exc)))
                continue

            left, right = refit.profile.height_range
            a, b = (
                group.level_1.to_numpy(float) / 1000,
                group.level_2.to_numpy(float) / 1000,
            )
            prediction = refit.profile.difference(a, b)
            residual = group.delta_g.to_numpy(float) - prediction
            covered = (np.minimum(a, b) >= left) & (np.maximum(a, b) <= right)
            predicted += len(group)
            extrapolated += int((~covered).sum())
            if levels is None:
                total.add(residual)
                inside.add(residual[covered])
            else:
                for heights, gravity in levels[run]:
                    error = gravity - refit.profile.difference(heights[0], heights)
                    total.add(error, centre=True)
                    inside.add(
                        error[(heights >= left) & (heights <= right)], centre=True
                    )
            if order != degree or not omissions:
                continue
            for key, value, error, x, y in zip(
                group.index, prediction, residual, a, b, strict=True
            ):
                held.append(
                    dict(
                        id=key,
                        runn=run,
                        prediction_ugal=value,
                        error_ugal=error,
                        extrapolated=bool(min(x, y) < left or max(x, y) > right),
                    )
                )
            delta = (
                refit.amplitudes.nominal.magnitude - fit.amplitudes.nominal.magnitude
            )
            record.update(
                dof=refit.dof,
                interval_low_m=low,
                interval_high_m=high,
                peak_shift_ugal=_peak(delta, low, high),
                interval_extrapolated=bool(low < left or high > right),
            )
            for i, (shift, std) in enumerate(
                zip(delta, refit.amplitudes.uncertainty.std.magnitude, strict=True), 1
            ):
                record[f"a{i}_shift_ugal"] = shift
                record[f"a{i}_std_ugal"] = std
            if not pairs:
                checks.append(record)
            for pair, base in zip(pairs, full, strict=True):
                change = _transfer(refit, *pair)
                checks.append(
                    dict(
                        record,
                        **change,
                        shift_ugal=change["change_ugal"] - base["change_ugal"],
                    )
                )
        if compare:
            scores.append(
                dict(
                    degree=order,
                    predicted=predicted,
                    extrapolated=extrapolated,
                    contrasts=total.count,
                    in_range_contrasts=inside.count,
                    in_range_rms_ugal=None if failures else inside.rms,
                    failures=failures,
                    rms_ugal=None if failures else total.rms,
                )
            )
    predictions = pd.DataFrame(held)
    if held:
        predictions = (
            predictions.set_index("id")
            .reindex(original.index)
            .dropna(subset=["prediction_ugal"])
        )
    return VerticalReview(
        fit,
        pd.DataFrame(full),
        pd.DataFrame(checks),
        predictions,
        pd.DataFrame(scores),
        original,
        graph,
        weighting,
        (float(low), float(high)),
        allow_extrapolation,
    )
