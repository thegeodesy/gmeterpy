"""Floating gravity polynomial adjustment following Jaakko Mäkinen (2010)."""

import itertools
from collections.abc import Hashable, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, ClassVar, cast
from urllib.parse import quote

import numpy as np
import pandas as pd
from numpy.polynomial import Polynomial
from numpy.typing import ArrayLike, NDArray
from statsmodels.iolib.summary2 import summary_params

import gmeterpy.units as u
from gmeterpy.numerics import polynomial

from .polynomial import PolynomialVerticalGravity, PolynomialVerticalGravityFitResults

if TYPE_CHECKING:
    from matplotlib.figure import Figure
    from statsmodels.iolib.summary2 import Summary
    from statsmodels.regression.linear_model import RegressionResultsWrapper


_UNIT_LEVERAGE = 1.0 - 1e-12


class _InsufficientFitData(ValueError):
    """The observations cannot support the requested fit."""


def _tie_identifiers(
    count: int,
    set_id: ArrayLike | None,
    runn: ArrayLike | None,
    campaign_id: ArrayLike | None,
) -> pd.DataFrame:
    """Keep source IDs separate from the labels used for offsets and exclusions."""
    if set_id is None:
        set_id = runn
    if set_id is None:
        raise ValueError("Every tie must have a set identifier (set_id or runn)")
    ids = pd.DataFrame({"source_row": np.arange(1, count + 1)})
    for name, values in (
        ("campaign_id", campaign_id),
        ("set_id", set_id),
    ):
        if values is None:
            continue
        array = np.asarray(values)
        if array.shape != (count,):
            raise ValueError(f"Supply one {name} per tie")
        ids[name] = array
        missing = ids[name].isna() | ids[name].astype(str).str.strip().eq("")
        if missing.any():
            if name == "set_id":
                raise ValueError("Every tie must have a set identifier")
            raise ValueError(f"Missing {name} in data row {missing.idxmax() + 1}")
    if campaign_id is None:
        ids["set_key"] = ids.set_id
    else:
        ids["set_key"] = [
            f"{quote(str(c), safe='')}/{quote(str(s), safe='')}"
            for c, s in zip(ids.campaign_id, ids.set_id, strict=True)
        ]
    return ids


def _floating_levels(ties: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Recover adjusted levels, checking redundant paths against each other."""
    rows = []
    references = {}
    for identifier, group in ties.groupby("set_id", sort=False):
        neighbors: dict[float, list[tuple[float, float]]] = {}
        for start, end, dg in group[["h1", "h2", "dg"]].itertuples(
            index=False, name=None
        ):
            neighbors.setdefault(start, []).append((end, dg))
            neighbors.setdefault(end, []).append((start, -dg))

        reference = min(neighbors)
        levels = {reference: 0.0}
        pending = [reference]
        while pending:
            start = pending.pop()
            for end, dg in neighbors[start]:
                value = levels[start] + dg
                if end not in levels:
                    levels[end] = value
                    pending.append(end)
                elif not np.isclose(levels[end], value, rtol=0, atol=1e-8):
                    raise ValueError(
                        f"Set {identifier} has inconsistent ties between "
                        f"{start} m and {end} m (closure error "
                        f"{abs(value - levels[end]):g} uGal)"
                    )
        if len(levels) != len(neighbors):
            raise ValueError(
                f"Set {identifier} has disconnected ties. Connect all heights "
                "or use separate IDs for independently adjusted sets."
            )
        rows.extend((h, g, identifier) for h, g in levels.items())
        references[identifier] = reference

    observations = pd.DataFrame(rows, columns=["h", "g", "set_id"]).sort_values(
        ["set_id", "g"], ascending=[True, False], ignore_index=True
    )
    return observations, pd.Series(references, name="h").rename_axis("set_id")


def _included_ties(
    set_id: NDArray[Any], exclude_sets: ArrayLike | Sequence[Hashable]
) -> NDArray[np.bool_]:
    """Select ties from all sets except the requested exclusions."""
    excluded = pd.Index(np.atleast_1d(np.asarray(exclude_sets, dtype=object)))
    if excluded.empty:
        return np.ones(set_id.shape, dtype=bool)
    unknown = excluded[~excluded.isin(set_id)].unique()
    if len(unknown):
        raise ValueError(f"Unknown measurement sets: {', '.join(map(str, unknown))}")
    included = ~pd.Index(set_id).isin(excluded)
    if not included.any():
        raise _InsufficientFitData("No measurement sets remain after exclusions")
    return included


def _peak_transfer_ratio(
    primary: PolynomialVerticalGravity,
    refit: PolynomialVerticalGravity,
    height_range: tuple[float, float],
) -> tuple[float, float, float]:
    """Return the source height, signed shift and peak ratio for transfers to zero."""
    # Shift = h * p(h), and primary variance = h**2 * q(h).
    shift_per_metre = Polynomial(primary.coefficients[1:] - refit.coefficients[1:])
    covariance = primary.covariance
    if covariance is not None and np.isfinite(covariance).all():
        covariance = covariance[1:, 1:]
        powers = np.arange(shift_per_metre.coef.size)
        variance_per_metre_squared = Polynomial(
            np.bincount(
                np.add.outer(powers, powers).ravel(), weights=covariance.ravel()
            )
        )
        # Differentiate p**2 / q. Zeros of p cannot give a positive maximum.
        p, q = shift_per_metre, variance_per_metre_squared
        stationary = 2 * p.deriv() * q - p * q.deriv()
        heights = polynomial.extremum_candidates(stationary.coef, *height_range)
        values, uncertainties = polynomial.polyval(
            heights, p.coef, covariance=covariance
        )
        valid = np.isfinite(uncertainties) & (uncertainties > 0)
        if valid.any():
            heights, values, uncertainties = (
                heights[valid],
                values[valid],
                uncertainties[valid],
            )
            shifts = heights * values
            ratios = np.abs(values) / uncertainties
            # When the ratio is constant, show the most consequential transfer.
            peak = np.lexsort((np.abs(shifts), ratios))[-1]
            return float(heights[peak]), float(shifts[peak]), float(ratios[peak])

    shift = shift_per_metre * Polynomial([0, 1])
    heights = polynomial.extremum_candidates(shift.deriv().coef, *height_range)
    shifts = shift(heights)
    peak = np.abs(shifts).argmax()
    return float(heights[peak]), float(shifts[peak]), np.nan


def _domain_transfer(
    primary: "FloatingGravityFitResults",
    refit: "FloatingGravityFitResults | None",
) -> dict[str, float | bool | None]:
    """Describe the transfer to zero at the peak omission ratio."""
    if refit is not None:
        start, shift, ratio = _peak_transfer_ratio(
            primary.fitted_model, refit.fitted_model, primary.fitted_height_range
        )
    else:
        start = shift = ratio = np.nan
    row: dict[str, float | bool | None] = {
        "h1": start,
        "h2": 0.0,
        "transfer_ratio": ratio,
        "transfer_shift": shift,
    }
    for name, fit in (("full_fit", primary), ("refit", refit)):
        correction = uncertainty = np.nan
        extrapolated = None
        if fit is not None and np.isfinite(start):
            value, sigma = fit.fitted_model.gravity_difference(start * u.m, 0 * u.m)
            correction = float(value.to_value(u.uGal))
            if sigma is not None:
                uncertainty = float(sigma.to_value(u.uGal))
            lower, upper = fit.fitted_height_range
            extrapolated = not (lower <= start <= upper and lower <= 0 <= upper)
        row[f"{name}_delta_g"] = correction
        row[f"{name}_uncertainty"] = uncertainty
        row[f"{name}_extrapolated"] = extrapolated
    return row


def _maximum_transfer_uncertainties(
    fit: "FloatingGravityFitResults | None", height_range: tuple[float, float]
) -> tuple[float, float]:
    """Return maximum uncertainties in microgals within the range and to zero."""
    if fit is None:
        return np.nan, np.nan
    lower, upper = (height * u.m for height in height_range)
    model = fit.fitted_model
    within_range = model.max_transfer_uncertainty(lower, upper)
    to_zero = model.max_transfer_uncertainty(lower, upper, destination=0 * u.m)
    return (
        float(within_range[0].to_value(u.uGal)) if within_range is not None else np.nan,
        float(to_zero[0].to_value(u.uGal)) if to_zero is not None else np.nan,
    )


@dataclass(frozen=True)
class PreparedTies:
    """Validated ties in metres and microgals, with source rows and reconstructed levels.

    Treat the tables as read-only. Use FloatingGravityFit.prepare_ties to construct.
    """

    ties: pd.DataFrame
    observations: pd.DataFrame
    references: pd.Series
    identifiers: pd.DataFrame
    excluded_set_ids: tuple
    input_rows: int
    level_covariance: np.ndarray | None = None

    def with_covariance(self, covariance: u.Quantity) -> "PreparedTies":
        """Attach known level variances or a within-set covariance matrix in observation order."""
        matrix = np.asarray(covariance.to_value(u.uGal**2), dtype=float)
        n = len(self.observations)
        if not np.isfinite(matrix).all() or matrix.shape not in ((n,), (n, n)):
            raise ValueError(
                "Supply a finite variance per level or a square level covariance matrix"
            )
        if matrix.ndim == 1:
            if (matrix <= 0).any():
                raise ValueError("Level variances must be positive")
        else:
            keys = self.observations.set_id.to_numpy()
            if (matrix[keys[:, None] != keys[None, :]] != 0).any():
                raise ValueError("Cross-set covariance is not supported")
            if not np.allclose(matrix, matrix.T, atol=0, rtol=1e-12):
                raise ValueError("Level covariance must be symmetric")
            matrix = (matrix + matrix.T) / 2
            try:
                np.linalg.cholesky(matrix)
            except np.linalg.LinAlgError as error:
                raise ValueError(
                    "Level covariance must be positive definite"
                ) from error
        return replace(self, level_covariance=matrix.copy())

    def without_set(self, key: Hashable) -> "PreparedTies":
        """Remove a complete offset group without reconstructing other levels."""
        if key not in self.references.index:
            raise ValueError(f"Unknown measurement set: {key}")
        if len(self.references) == 1:
            raise _InsufficientFitData("No measurement sets remain")
        keep = self.ties.set_id != key
        retained = (self.observations.set_id != key).to_numpy()
        covariance = self.level_covariance
        if covariance is not None:
            covariance = (
                covariance[retained]
                if covariance.ndim == 1
                else covariance[np.ix_(retained, retained)]
            )
        return PreparedTies(
            self.ties.loc[keep],
            self.observations.loc[self.observations.set_id != key].reset_index(
                drop=True
            ),
            self.references.drop(key),
            self.identifiers.loc[keep.to_numpy()].reset_index(drop=True),
            (*self.excluded_set_ids, key),
            self.input_rows,
            covariance,
        )

    @property
    def independent_differences(self) -> int:
        return len(self.observations) - len(self.references)


class FloatingGravityFit:
    """Fit a shared vertical gravity polynomial to floating gravity values.

    Parameters
    ----------
    degree : int, optional
        Positive polynomial degree. Default is 2.

    Attributes
    ----------
    method_name : str
        Display name of the fitting method.
    """

    method_name: ClassVar[str] = "Floating gravity OLS"

    def __init__(self, degree: int = 2) -> None:
        if degree < 1:
            raise ValueError("Polynomial degree must be at least one")
        self._degree = degree

    @property
    def degree(self) -> int:
        """Degree used for each fit."""
        return self._degree

    @u.quantity_input(h1=u.m, h2=u.m, delta_g=u.uGal)
    def fit(
        self,
        h1: u.Quantity,
        h2: u.Quantity,
        delta_g: u.Quantity,
        *,
        set_id: ArrayLike | None = None,
        campaign_id: ArrayLike | None = None,
        runn: ArrayLike | None = None,
        exclude_sets: ArrayLike | Sequence[Hashable] = (),
        **kwargs: Any,
    ):
        r"""Fit a vertical gravity gradient from measured gravity differences.

        Parameters
        ----------
        h1, h2 : ~astropy.units.Quantity
            Reference and target heights for each tie, in compatible length
            units. Connect all heights in each set, in either direction.
        delta_g : ~astropy.units.Quantity
            Measured differences :math:`\Delta g_{ij}=g(h_j)-g(h_i)`, where
            :math:`h_i` is the reference and :math:`h_j` is the target.
        set_id : array_like
            One identifier per tie. Use the same identifier for ties
            derived from the same set of adjusted gravity levels. Each
            identifier gets its own fitted offset. Arrays are paired by
            position.
        campaign_id : array_like, optional
            Field campaign per tie. Set labels become campaign/set.
        runn : array_like, optional
            Legacy alias used when set_id is absent.
        exclude_sets : scalar or array_like, optional
            Set keys to omit. Use campaign/set when campaigns are supplied. All ties in those sets are excluded from the fit.
        **kwargs
            Arguments passed to statsmodels OLS.

        Returns
        -------
        gmeterpy.models.vgg.floating.FloatingGravityFitResults
            Fitted model and diagnostics for the reconstructed level values.

        Raises
        ------
        ValueError
            If ties are disconnected or inconsistent, the coefficients cannot
            be estimated uniquely, or the fit has no
            residual degrees of freedom to estimate uncertainty. Also raised
            if an exclusion is unknown or leaves no measurement sets.

        Notes
        -----
        Fit levels with one offset per set following Mäkinen (2010) [Makinen2010]_.
        For a tie incidence matrix B and equally precise independent levels,
        tie covariance is proportional to B B.T. Reconstructing levels and
        fitting a free offset is equivalent to GLS with this covariance,
        including singular cycles. Each distinct height contributes once per
        set, with zero at the lowest height. Repeated and reversed ties
        must agree and loops must close within 1e-8 microgals.
        """
        if "tie_id" in kwargs:
            raise TypeError("tie_id is CSV metadata only. Omit it from fit().")
        if "auto_exclude" in kwargs:
            raise TypeError(
                "auto_exclude has been removed. Use exclude_sets to omit sets."
            )
        prepared = self.prepare_ties(
            h1,
            h2,
            delta_g,
            set_id=set_id,
            runn=runn,
            campaign_id=campaign_id,
            exclude_sets=exclude_sets,
            drop_missing=kwargs.get("missing") == "drop",
        )
        return self.fit_prepared(prepared, **kwargs)

    @staticmethod
    @u.quantity_input(h1=u.m, h2=u.m, delta_g=u.uGal)
    def prepare_ties(
        h1,
        h2,
        delta_g,
        *,
        set_id=None,
        campaign_id=None,
        runn=None,
        exclude_sets=(),
        drop_missing=False,
        collect_errors=False,
    ):
        """Validate ties and recover levels once for inspection and multiple fits.

        Heights and differences are quantities. Set keys and exclusions follow
        fit(). Set collect_errors to report errors across all invalid sets.
        """
        identifiers = _tie_identifiers(len(h1), set_id, runn, campaign_id)
        set_id = identifiers.set_key.to_numpy()
        included = _included_ties(set_id, exclude_sets)
        excluded_set_ids = tuple(pd.unique(set_id[~included]).tolist())
        ties = pd.DataFrame(
            {
                "set_id": set_id,
                "h1": np.asarray(h1.to_value(u.m), dtype=float),
                "h2": np.asarray(h2.to_value(u.m), dtype=float),
                "dg": np.asarray(delta_g.to_value(u.uGal), dtype=float),
            }
        )
        ties = ties.loc[included]
        if drop_missing:
            ties = ties.dropna()
        if ties.empty:
            raise ValueError("No measurement ties remain")
        if not np.isfinite(ties[["h1", "h2", "dg"]].to_numpy()).all():
            raise ValueError("Tie heights and gravity differences must be finite")
        try:
            observations, references = _floating_levels(ties)
        except ValueError:
            if not collect_errors:
                raise
            errors = []
            for _, group in ties.groupby("set_id", sort=False):
                try:
                    _floating_levels(group)
                except ValueError as error:
                    errors.append(str(error))
            raise ValueError("\n".join(errors)) from None
        return PreparedTies(
            ties,
            observations,
            references,
            identifiers.loc[ties.index].reset_index(drop=True),
            excluded_set_ids,
            len(identifiers),
        )

    def fit_prepared(self, prepared: "PreparedTies", **kwargs: Any):
        """Solve on centered and scaled heights, returning physical parameters."""
        from .adjustment import NoResidualDegreesOfFreedom, solve_levels

        observations = prepared.observations
        try:
            regression, offset_count, scaled_condition = solve_levels(
                observations, self.degree, prepared.level_covariance, **kwargs
            )
        except NoResidualDegreesOfFreedom as error:
            raise _InsufficientFitData(
                "The fit needs residual degrees of freedom to estimate uncertainty"
            ) from error
        except (ValueError, np.linalg.LinAlgError, OverflowError) as error:
            raise _InsufficientFitData(
                f"The observations cannot identify a degree-{self.degree} polynomial and all run offsets ({error})"
            ) from error
        coefficient_slice = slice(offset_count, None)
        coefficients = regression.params.iloc[coefficient_slice].to_numpy()
        covariance = regression.cov_params().iloc[coefficient_slice, coefficient_slice]
        fitted_model = PolynomialVerticalGravity(
            np.concatenate(([0.0], coefficients)),
            np.pad(covariance.to_numpy(), ((1, 0), (1, 0))),
            units=(u.uGal, u.m),
        )
        return FloatingGravityFitResults(
            observations,
            regression,
            fitted_model,
            method_name=self.method_name
            if prepared.level_covariance is None
            else "Floating gravity GLS (known level covariance)",
            scaled_condition=scaled_condition,
            level_covariance=prepared.level_covariance,
            excluded_set_ids=prepared.excluded_set_ids,
            reference_heights=prepared.references,
            tie_identifiers=prepared.identifiers,
        )

    @u.quantity_input(
        h1=u.m,
        h2=u.m,
        delta_g=u.uGal,
        transfer_h1=u.m,
        transfer_h2=u.m,
        uncertainty_destination=u.m,
    )
    def leave_one_set_out(
        self,
        h1: u.Quantity,
        h2: u.Quantity,
        delta_g: u.Quantity,
        *,
        set_id: ArrayLike | None = None,
        campaign_id: ArrayLike | None = None,
        runn: ArrayLike | None = None,
        exclude_sets: ArrayLike | Sequence[Hashable] = (),
        transfer_h1: u.Quantity | None = None,
        transfer_h2: u.Quantity | None = None,
        transfer_tolerance: float | None = None,
        transfer_over_domain: bool = False,
        uncertainty_destination: u.Quantity | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Refit without each set and predict its held-out ties.

        Parameters
        ----------
        h1, h2, delta_g : ~astropy.units.Quantity
            Tie reference heights, target heights, and measured gravity
            differences (target minus reference), as in ``fit()``.
        set_id : array_like
            Adjusted-level set identifiers as in ``fit()``. Supply one per
            tie with no missing identifiers.
        campaign_id : array_like, optional
            Field campaign per tie. Set labels become campaign/set.
        runn : array_like, optional
            Legacy alias used when set_id is absent.
        exclude_sets : scalar or array_like, optional
            Set identifiers to omit from the baseline, refits, and held-out
            ties. Use campaign/set when campaigns are supplied.
        transfer_h1, transfer_h2 : ~astropy.units.Quantity, optional
            Initial and final heights for optional transfer comparisons.
            When supplied, arrays must broadcast and heights in each pair
            must differ.
        transfer_tolerance : float or None, optional
            Maximum magnitude of an omission shift in microgals. With None,
            use the full-fit standard uncertainty of each transfer pair.
        transfer_over_domain : bool, optional
            Compare transfers from the full fit's measured height range to
            zero metres. Report one row per set at the maximum ratio of
            absolute shift to full-fit standard uncertainty. This mode uses
            the uncertainty-based limit and selects the transfer heights.
        uncertainty_destination : ~astropy.units.Quantity, optional
            Scalar destination for a comparison of maximum transfer
            uncertainty over each refit's own height domain.

        Returns
        -------
        transfers : pandas.DataFrame
            One row per omitted set and transfer pair. Includes the full-fit
            gravity difference and its standard uncertainty, the refitted
            difference and standard uncertainty (``refit_delta_g`` and
            ``refit_uncertainty``), and ``transfer_shift`` (refit minus full fit).
            ``transfer_tolerance`` gives the limit in microgals and
            ``transfer_tolerance_automatic`` identifies the uncertainty-based
            limit. An automatic limit is unavailable for a zero or nonfinite
            full-fit standard uncertainty.
            ``transfer_tolerance_exceeded`` is true when the shift magnitude
            exceeds the limit and missing when the shift or limit is unavailable.
            ``full_fit_extrapolated`` and
            ``refit_extrapolated`` flag either endpoint outside the
            respective fitted height range.
            ``fit_error`` gives the reason when an omission leaves too little
            data to fit. The refitted difference, shift, and extrapolation
            flag are missing in that case. The table is empty when no
            transfer heights are supplied and the domain check is disabled.
            For the domain check, ``transfer_ratio`` gives the peak ratio
            (its limiting value if the source is zero), and a ratio greater
            than one flags the omission. If the uncertainty is unavailable,
            the largest absolute shift is reported without a flag.
            The ``full_fit_max_uncertainty`` and ``refit_max_uncertainty``
            columns give the maximum transfer standard uncertainties between
            any two heights in the primary fit's measured range. The
            corresponding ``_to_zero`` columns fix the destination at zero.
            Both fits are evaluated over the same range.
        held_out_ties : pandas.DataFrame
            One row per retained tie, in input order. ``source_row`` gives its
            1-based position before exclusions. Includes its observed
            difference, the prediction from the fit that omitted its set,
            and ``prediction_error`` (predicted minus observed). Predictions
            and errors are NaN when the refit is unavailable. The fitted
            height range after omission is given by ``refit_height_min`` and
            ``refit_height_max``. ``fit_error`` records why a refit was unavailable.
            When requested, ``uncertainty_destination`` gives the fixed
            destination and ``refit_max_transfer_uncertainty`` the maximum
            standard uncertainty to that destination, repeated per set.

        Raises
        ------
        ValueError
            If just one transfer height is supplied, the tolerance is invalid,
            or exclusions are invalid.

        Notes
        -----
        Heights in the tables are in metres, and gravity values are in
        microgals. The full fit and refits use the same polynomial degree
        and equal weights. Transfer shifts measure sensitivity to set omission.
        """
        if (transfer_h1 is None) != (transfer_h2 is None):
            raise ValueError("Supply both transfer heights or omit both")
        if transfer_over_domain and (
            transfer_h1 is not None or transfer_tolerance is not None
        ):
            raise ValueError(
                "The domain check selects the transfer heights and tolerance"
            )
        if transfer_tolerance is not None and (
            not np.isfinite(transfer_tolerance) or transfer_tolerance <= 0
        ):
            raise ValueError("Transfer tolerance must be finite and greater than zero")
        if uncertainty_destination is not None and (
            not uncertainty_destination.isscalar
            or not np.isfinite(uncertainty_destination)
        ):
            raise ValueError(
                "The uncertainty destination must be a finite scalar height"
            )
        prepared = self.prepare_ties(
            h1,
            h2,
            delta_g,
            set_id=set_id,
            runn=runn,
            campaign_id=campaign_id,
            exclude_sets=exclude_sets,
        )
        return self._omission_tables(
            prepared,
            self.fit_prepared(prepared),
            transfer_h1=transfer_h1,
            transfer_h2=transfer_h2,
            transfer_tolerance=transfer_tolerance,
            transfer_over_domain=transfer_over_domain,
            uncertainty_destination=uncertainty_destination,
        )

    def fit_with_omissions(self, prepared: PreparedTies):
        """Return the primary fit, domain transfer checks and held-out tie predictions."""
        primary = self.fit_prepared(prepared)
        transfers, predictions = self._omission_tables(
            prepared, primary, transfer_over_domain=True
        )
        return primary, transfers, predictions

    def _omission_tables(
        self,
        prepared: PreparedTies,
        full_fit,
        *,
        transfer_h1=None,
        transfer_h2=None,
        transfer_tolerance=None,
        transfer_over_domain=False,
        uncertainty_destination=None,
    ):
        identifiers = prepared.identifiers
        set_id = identifiers.set_key.to_numpy()
        h1 = prepared.ties.h1.to_numpy() * u.m
        h2 = prepared.ties.h2.to_numpy() * u.m
        delta_g = prepared.ties.dg.to_numpy() * u.uGal
        held_out_ties = pd.DataFrame(
            {
                "source_row": identifiers.source_row,
                "set_id": set_id,
                "h1": h1.to_value(u.m),
                "h2": h2.to_value(u.m),
                "observed_delta_g": delta_g.to_value(u.uGal),
                "predicted_delta_g": np.nan,
                "refit_height_min": np.nan,
                "refit_height_max": np.nan,
                "fit_error": None,
            }
        )
        if "campaign_id" in identifiers:
            held_out_ties["campaign_id"] = identifiers.campaign_id
            held_out_ties["source_set_id"] = identifiers.set_id
        if uncertainty_destination is not None:
            held_out_ties["uncertainty_destination"] = uncertainty_destination.to_value(
                u.m
            )
            held_out_ties["refit_max_transfer_uncertainty"] = np.nan
        refits = {}
        fit_errors = {}
        for omitted_set_id in pd.unique(set_id):
            omitted = set_id == omitted_set_id
            try:
                refit = self.fit_prepared(prepared.without_set(omitted_set_id))
            except _InsufficientFitData as error:
                held_out_ties.loc[omitted, "fit_error"] = str(error)
                if transfer_over_domain or transfer_h1 is not None:
                    fit_errors[omitted_set_id] = str(error)
                continue

            if transfer_over_domain or transfer_h1 is not None:
                refits[omitted_set_id] = refit
            predicted, _ = refit.fitted_model.gravity_difference(
                cast(u.Quantity, h1[omitted]), cast(u.Quantity, h2[omitted])
            )
            held_out_ties.loc[omitted, "predicted_delta_g"] = predicted.to_value(u.uGal)
            refit_min, refit_max = refit.fitted_height_range
            held_out_ties.loc[omitted, ["refit_height_min", "refit_height_max"]] = (
                refit_min,
                refit_max,
            )
            if uncertainty_destination is not None:
                maximum = refit.fitted_model.max_transfer_uncertainty(
                    refit_min * u.m,
                    refit_max * u.m,
                    destination=uncertainty_destination,
                )
                if maximum is not None:
                    held_out_ties.loc[omitted, "refit_max_transfer_uncertainty"] = (
                        maximum[0].to_value(u.uGal)
                    )

        held_out_ties["prediction_error"] = (
            held_out_ties.predicted_delta_g - held_out_ties.observed_delta_g
        )
        if transfer_over_domain:
            height_range = full_fit.fitted_height_range
            full_max, full_max_to_zero = _maximum_transfer_uncertainties(
                full_fit, height_range
            )
            domain_transfers = []
            for omitted_set_id in pd.unique(set_id):
                refit = refits.get(omitted_set_id)
                refit_max, refit_max_to_zero = _maximum_transfer_uncertainties(
                    refit, height_range
                )
                domain_transfers.append(
                    {
                        "omitted_set_id": omitted_set_id,
                        **_domain_transfer(full_fit, refit),
                        "full_fit_max_uncertainty": full_max,
                        "full_fit_max_uncertainty_to_zero": full_max_to_zero,
                        "refit_max_uncertainty": refit_max,
                        "refit_max_uncertainty_to_zero": refit_max_to_zero,
                        "fit_error": fit_errors.get(omitted_set_id),
                    }
                )
            transfers = pd.DataFrame(domain_transfers)
            ratios = transfers.transfer_ratio
            uncertainty = transfers.full_fit_uncertainty
            transfers["transfer_tolerance"] = uncertainty.where(uncertainty.gt(0))
            transfers["transfer_tolerance_automatic"] = True
            transfers["transfer_tolerance_exceeded"] = (
                ratios.gt(1).astype("boolean").where(ratios.notna())
            )
            return transfers, held_out_ties
        if transfer_h1 is None or transfer_h2 is None:
            return pd.DataFrame(
                columns=pd.Index(
                    [
                        "h1",
                        "h2",
                        "full_fit_delta_g",
                        "full_fit_uncertainty",
                        "full_fit_extrapolated",
                        "omitted_set_id",
                        "refit_delta_g",
                        "refit_uncertainty",
                        "transfer_shift",
                        "transfer_tolerance",
                        "transfer_tolerance_automatic",
                        "transfer_tolerance_exceeded",
                        "refit_extrapolated",
                        "fit_error",
                    ]
                )
            ), held_out_ties
        baseline = (
            full_fit.prediction_table(transfer_h1, transfer_h2)
            .filter(
                items=[
                    "h1",
                    "h2",
                    "gravity_difference",
                    "gravity_difference_uncertainty",
                    "extrapolated",
                ]
            )
            .rename(
                columns={
                    "gravity_difference": "full_fit_delta_g",
                    "gravity_difference_uncertainty": "full_fit_uncertainty",
                    "extrapolated": "full_fit_extrapolated",
                }
            )
        )
        transfers = []
        for omitted_set_id in pd.unique(set_id):
            refit = refits.get(omitted_set_id)
            refit_delta_g = np.full(len(baseline), np.nan)
            refit_uncertainty = np.full(len(baseline), np.nan)
            refit_extrapolated = None
            if refit is not None:
                predictions = refit.prediction_table(transfer_h1, transfer_h2)
                refit_delta_g = predictions.gravity_difference.to_numpy()
                refit_uncertainty = (
                    predictions.gravity_difference_uncertainty.to_numpy()
                )
                refit_extrapolated = predictions.extrapolated.to_numpy()

            transfers.append(
                baseline.assign(
                    omitted_set_id=omitted_set_id,
                    refit_delta_g=refit_delta_g,
                    refit_uncertainty=refit_uncertainty,
                    transfer_shift=refit_delta_g - baseline.full_fit_delta_g,
                    refit_extrapolated=refit_extrapolated,
                    fit_error=fit_errors.get(omitted_set_id),
                )
            )

        transfer_results = pd.concat(transfers, ignore_index=True)
        shifts = transfer_results.transfer_shift
        if transfer_tolerance is None:
            uncertainty = transfer_results.full_fit_uncertainty
            transfer_results["transfer_tolerance"] = uncertainty.where(
                np.isfinite(uncertainty) & uncertainty.gt(0)
            )
        else:
            transfer_results["transfer_tolerance"] = transfer_tolerance
        limits = transfer_results.transfer_tolerance
        transfer_results["transfer_tolerance_automatic"] = transfer_tolerance is None
        transfer_results["transfer_tolerance_exceeded"] = (
            shifts.abs()
            .gt(limits)
            .astype("boolean")
            .where(np.isfinite(shifts) & limits.notna())
        )
        return transfer_results, held_out_ties


class FloatingGravityFitResults(PolynomialVerticalGravityFitResults):
    r"""Floating gravity observations, diagnostics and their fitted model.

    Parameters
    ----------
    observations : pandas.DataFrame
        Prepared level values: ``h`` in metres, ``g`` in microgals, and
        ``set_id`` identifying measurement sets. Copied at construction.
    regression : statsmodels.regression.linear_model.RegressionResultsWrapper
        Fitted equal-weight regression, including set offsets.
    fitted_model : PolynomialVerticalGravity
        Gravity model with coefficient covariance, constructed once by fit.
    method_name : str, optional
        Display name of the fitting method.
    excluded_set_ids : tuple, optional
        Set identifiers excluded before fitting.
    reference_heights : pandas.Series, optional
        Reference height in metres indexed by retained set ID.
    tie_identifiers : pandas.DataFrame, optional
        Retained source identifiers and corresponding fitted set keys.

    Notes
    -----
    For measured level :math:`i` in set :math:`s`, the fitted gravity value
    includes a set offset :math:`b_s`. The geodetic residual is

    .. math::

       \hat g_{is} = b_s + g(h_{is}),
       \qquad v_{is} = \hat g_{is} - g_{is}.

    The fit minimizes :math:`\sum_{i,s} v_{is}^2` with equal observation
    weights, following Jaakko Mäkinen (2010) [Makinen2010]_. The full
    parameter covariance includes the set offsets and polynomial
    coefficients. The fitted model uses the coefficient block to propagate
    gravity difference uncertainty.

    Public tables are independent copies.
    The underlying statsmodels object is shared for read-only inspection.
    Plot returns a caller-owned figure.
    """

    def __init__(
        self,
        observations: pd.DataFrame,
        regression: "RegressionResultsWrapper",
        fitted_model: PolynomialVerticalGravity,
        *,
        method_name: str = FloatingGravityFit.method_name,
        scaled_condition: float | None = None,
        level_covariance: np.ndarray | None = None,
        excluded_set_ids: tuple[Hashable, ...] = (),
        reference_heights: pd.Series | None = None,
        tie_identifiers: pd.DataFrame | None = None,
    ) -> None:
        """Retain the fitted model and snapshot the prepared observations."""
        super().__init__(regression, fitted_model)
        self._observations = observations.drop(columns="resid", errors="ignore").copy()
        self._tie_identifiers = (
            pd.DataFrame() if tie_identifiers is None else tie_identifiers.copy()
        )
        self._method_name = method_name
        self.scaled_condition = scaled_condition
        self._level_covariance = level_covariance
        self._excluded_set_ids = excluded_set_ids
        self._reference_heights = (
            pd.Series(dtype=float)
            if reference_heights is None
            else reference_heights.copy()
        )

    @property
    def weighted(self) -> bool:
        """Whether absolute level covariances were supplied."""
        return self._level_covariance is not None

    @property
    def residual_sd_ugal(self) -> float:
        """Residual norm per square root of residual df in physical units."""
        return (
            float(np.linalg.norm(self.residuals) / np.sqrt(self.degrees_of_freedom))
            if self.weighted
            else float(self.s0)
        )

    @property
    def number_of_ties(self) -> int:
        """Retained source ties, including redundant loops."""
        if self._tie_identifiers.empty:
            return len(self._observations) - self._observations.set_id.nunique()
        return len(self._tie_identifiers)

    @property
    def tie_identifiers(self) -> pd.DataFrame:
        """Retained source rows, original IDs and fitted set keys in input order."""
        return self._tie_identifiers.copy()

    @property
    def method_name(self) -> str:
        """Display name of the method used to fit the model."""
        return self._method_name

    @property
    def excluded_set_ids(self) -> tuple[Hashable, ...]:
        """Explicitly excluded set IDs, in input order."""
        return self._excluded_set_ids

    @property
    def reference_heights(self) -> pd.Series:
        """Reference heights in metres by set ID, as an independent copy."""
        return self._reference_heights.copy()

    @property
    def observations(self) -> pd.DataFrame:
        """Prepared floating observations with geodetic residuals.

        Returns
        -------
        pandas.DataFrame
            Independent table with ``h`` in metres, ``g`` and ``resid`` in
            microgals, and set identifiers ``set_id``.
        """
        return self._observations.assign(resid=self.residuals)

    @property
    def fitted_height_range(self) -> tuple[float, float]:
        """Minimum and maximum heights included in the fit, in metres."""
        observations = self.observations
        heights = observations.loc[observations.resid.notna(), "h"]
        return float(heights.min()), float(heights.max())

    def prediction_table(self, h1: u.Quantity, h2: u.Quantity) -> pd.DataFrame:
        """Return transfer predictions and flag extrapolation.

        Parameters
        ----------
        h1, h2 : ~astropy.units.Quantity
            Distinct initial and final heights. Arrays must broadcast.

        Returns
        -------
        pandas.DataFrame
            Gravity differences, average gradients, and their uncertainties
            in microgals and microgals per metre, respectively. Heights are
            in metres. ``extrapolated`` marks pairs with either height
            outside the fitted height range.
        """
        predictions = super().prediction_table(h1, h2)
        lower, upper = self.fitted_height_range
        endpoints = predictions[["h1", "h2"]]
        predictions["extrapolated"] = ((endpoints < lower) | (endpoints > upper)).any(
            axis="columns"
        )
        return predictions

    def summary(self, *, alpha: float = 0.05) -> "Summary":
        """Return the statsmodels summary for the floating-gravity fit.

        Parameters
        ----------
        alpha : float, optional
            Significance level for the parameter confidence intervals.

        Returns
        -------
        statsmodels.iolib.summary2.Summary
            Regression summary with parameter estimates and fit statistics.
        """
        return self.regression.summary2(alpha=alpha)

    def parameter_summary(self, *, alpha: float = 0.05) -> pd.DataFrame:
        """Return the statsmodels coefficient table for the floating-gravity fit.

        Parameters
        ----------
        alpha : float, optional
            Significance level for the confidence intervals. Defaults to
            0.05 for 95% intervals.

        Returns
        -------
        pandas.DataFrame
            Estimates, standard errors, test statistics, p-values, and
            confidence bounds indexed by fitted parameter name. The
            ``Unit`` column applies to the estimates, standard errors,
            and confidence bounds.
        """
        regression = self.regression
        table = summary_params(regression, alpha=alpha, use_t=regression.use_t)
        coefficient_units = {
            f"a{order}": "uGal/m" if order == 1 else f"uGal/m^{order}"
            for order in range(1, self.fitted_model.degree + 1)
        }
        table["Unit"] = [coefficient_units.get(name, "uGal") for name in table.index]
        return table

    def influence_table(self) -> pd.DataFrame:
        """Return influence diagnostics for the floating observations.

        Known covariance uses marginal residual standard deviations.
        Cook's distance is unavailable for correlated level errors.

        Returns
        -------
        pandas.DataFrame
            The floating observations with leverage, internally studentized
            residuals (fitted minus observed), and Cook's distance. The three
            diagnostics are dimensionless. The ``unit_leverage`` flag marks
            leverage numerically equal to one. Studentized residuals and
            Cook's distance are NaN when undefined, including at unit leverage.
            The ``inspect`` flag marks observations that exceed an inspection
            threshold or have unit leverage.
        """
        if self.weighted:
            # Marginal residual variances are diag(C - X Cov(beta) X.T).
            # Work in the solved basis to avoid loss from translating powers.
            scaled = self.regression.scaled
            x = scaled.model.exog
            projected = np.sum(
                (x @ np.asarray(scaled.normalized_cov_params)) * x, axis=1
            )
            c = self._level_covariance
            variances = c if c.ndim == 1 else np.diag(c)
            leverage = np.clip(projected / variances, 0, 1)
            unit_leverage = leverage >= _UNIT_LEVERAGE
            with np.errstate(divide="ignore", invalid="ignore"):
                scores = np.asarray(self.residuals) / np.sqrt(
                    variances * (1 - leverage)
                )
                cooks = (
                    scores**2 * leverage / ((1 - leverage) * self.number_of_unknowns)
                    if c.ndim == 1
                    else np.nan
                )
            diagnostics = pd.DataFrame(
                dict(
                    leverage=leverage,
                    unit_leverage=unit_leverage,
                    studentized_residual=scores,
                    cooks_distance=cooks,
                ),
                index=self._observations.index,
            )
        else:
            influence = self.regression.get_influence()
            leverage = influence.hat_matrix_diag
            unit_leverage = leverage >= _UNIT_LEVERAGE
            with np.errstate(divide="ignore", invalid="ignore"):
                diagnostics = pd.DataFrame(
                    {
                        "leverage": leverage,
                        "unit_leverage": unit_leverage,
                        "studentized_residual": -influence.resid_studentized_internal,
                        "cooks_distance": influence.cooks_distance[0],
                    },
                    index=self.regression.model.data.row_labels,
                )
        columns = ["studentized_residual", "cooks_distance"]
        values = diagnostics[columns]
        diagnostics[columns] = values.where(
            np.isfinite(values) & (leverage[:, None] < _UNIT_LEVERAGE)
        )
        table = self.observations.join(diagnostics)
        residual_limit, leverage_limit, cook_limit = self.inspection_limits
        table["inspect"] = (
            table.studentized_residual.abs().gt(residual_limit)
            | table.leverage.gt(leverage_limit)
            | table.cooks_distance.gt(cook_limit)
            | table.leverage.ge(_UNIT_LEVERAGE)
        )
        return table

    @property
    def inspection_limits(self) -> tuple[float, float, float]:
        """Cutoffs for absolute studentized residual, leverage, and Cook's distance."""
        n, p = self.number_of_observations, self.number_of_unknowns
        return 2, 2 * p / n, 4 / n

    def plot(
        self,
        station: str = "",
        *,
        h_ref: float = 0.710,
        subtract_gradient: float | None = None,
        xlim: tuple[float, float] | list[float] | None = None,
        ylim: tuple[float, float] | list[float] | None = None,
        height_range: tuple[float, float] | list[float] | None = None,
        highlight_set: str | int | list[str] | None = None,
        label_sets: bool = False,
        style: str = "standard",
    ) -> "Figure":
        r"""Plot the detrended gravity fit and its transfer uncertainty.

        Parameters
        ----------
        station : str, optional
            Station name used in the title.
        h_ref : float, optional
            Uncertainty reference height in metres. Default is 0.710.
        subtract_gradient : float, optional
            Linear gradient to subtract in microgals per metre. Defaults
            to the secant between the lowest observed height and 1 m, or the
            local gradient at 1 m if those heights coincide.
        xlim : tuple or list of float, optional
            Displayed gravity limits in microgals. Default uses automatic limits.
        ylim : tuple or list of float, optional
            Height axis limits in metres. Default uses automatic limits.
        height_range : tuple or list of float, optional
            Height range in metres over which to sample the model curve.
            Default is the observed height range.
        highlight_set : str, int or list of str, optional
            Set identifier to highlight. Other sets are muted. Identifiers
            can be supplied as displayed in the report.
        label_sets : bool, optional
            Show a legend with the IDs of the measurement sets.
        style : str, optional
            Plot layout: standard, publication or monochrome.

        Returns
        -------
        matplotlib.figure.Figure
            Figure with heights in metres and gravity in microgals.
            The caller is responsible for closing it.

        Raises
        ------
        ValueError
            If the specified set is absent or coefficient covariance is unavailable.

        Notes
        -----
        With display gradient :math:`s`, the center
        curve is :math:`g(h)-s h` and the observations are plotted at
        :math:`g(h)-s h-v`, where :math:`v` is fitted minus observed.
        The band is centered on the curve with half-width
        :math:`u\bigl(g(h)-g(h_{\mathrm{ref}})\bigr)`. The reference height
        is marked when it lies within the plotted curve's range. Dashed
        curve segments extend beyond the observed height range.
        """
        import matplotlib.pyplot as plt

        if style not in {"standard", "publication", "monochrome"}:
            raise ValueError(f"Unknown plot style {style!r}")
        observations = self.observations
        sets = observations.groupby("set_id")
        selected = highlight_set if isinstance(highlight_set, list) else [highlight_set]
        highlighted_ids = list(
            dict.fromkeys(str(item) for item in selected if item is not None)
        )
        known = set(map(str, sets.groups))
        for identifier in highlighted_ids:
            if identifier not in known:
                raise ValueError(f"Unknown measurement set {identifier!r}")

        model = self.fitted_model
        observed_min, observed_max = self.fitted_height_range
        height_min, height_max = (
            (observed_min, observed_max)
            if height_range is None
            else sorted(height_range)
        )
        reference_visible = height_min <= h_ref <= height_max
        heights = np.linspace(height_min, height_max, 100)
        # Include exact boundaries so the lines meet and the band closes at h_ref.
        boundaries = [observed_min, observed_max, h_ref]
        heights = np.union1d(
            heights,
            [height for height in boundaries if height_min <= height <= height_max],
        )
        _, uncertainty = model.gravity_difference(h_ref * u.m, heights * u.m)
        if uncertainty is None:
            raise ValueError("Coefficient covariance is required to plot uncertainty")
        sigma = np.asarray(uncertainty.to_value(u.uGal), dtype=float)

        gradient = subtract_gradient
        if gradient is None:
            if observed_min == 1.0:
                slope, _ = model.gradient(1.0 * u.m)
            else:
                slope, _ = model.mean_gradient(1.0 * u.m, observed_min * u.m)
            gradient = np.asarray(slope.to_value(u.uGal / u.m), dtype=float).item()

        def display_gravity(heights):
            return (
                model.gravity(np.asarray(heights) * u.m)[0].to_value(u.uGal)
                - gradient * heights
            )

        fitted_gravity = display_gravity(heights)

        fig, ax = plt.subplots(figsize=(6, 7))
        ax.set_ylabel("Height ($m$)", fontsize=12)
        ax.set_xlabel(r"Detrended gravity ($\mu$Gal)", fontsize=12)
        if xlim is not None:
            ax.set_xlim(*xlim)
        if ylim is not None:
            ax.set_ylim(*ylim)

        markers = itertools.cycle(("*", "s", "^", "p", "o", "D"))
        colors = itertools.cycle(("g", "r", "m", "c", "y"))
        set_lines = []

        for set_id, group in sets:
            group = group.sort_values("h", kind="stable")
            color = next(colors)
            highlighted = str(set_id) in highlighted_ids
            muted = bool(highlighted_ids) and not highlighted
            (line,) = ax.plot(
                display_gravity(group.h) - group.resid,
                group.h,
                "--",
                marker=next(markers),
                color="0.5" if muted else color,
                markersize=10,
                alpha=0.25 if muted else 0.8,
                linewidth=1.8 if highlighted else 1.0,
                zorder=4 if highlighted else 2,
            )
            if label_sets or style != "standard":
                set_lines.append((str(set_id), line))

        observed = (observed_min <= heights) & (heights <= observed_max)
        curve = extrapolation = reference = None
        if observed.any():
            (curve,) = ax.plot(
                fitted_gravity[observed], heights[observed], "b-", linewidth=2.0
            )
        if not observed.all():
            # Include the observed boundary in each extrapolated segment.
            extrapolated = ((height_min < observed_min) & (heights <= observed_min)) | (
                (height_max > observed_max) & (heights >= observed_max)
            )
            (extrapolation,) = ax.plot(
                np.where(extrapolated, fitted_gravity, np.nan),
                heights,
                "--",
                color="0.4",
                linewidth=1.5,
                label="Extrapolated fit",
            )
        uncertainty_label = f"Standard uncertainty relative to {h_ref:.3f} m"
        band = ax.fill_betweenx(
            heights,
            fitted_gravity - sigma,
            fitted_gravity + sigma,
            color="royalblue",
            alpha=0.18,
            label=uncertainty_label,
        )
        if reference_visible:
            reference = ax.axhline(
                h_ref, color="0.5", linestyle=":", linewidth=1, zorder=1
            )

        subtitle = (
            rf"Degree {model.degree} · ${gradient:.1f}\,\mu$Gal/m subtracted"
            rf" · Ref. height {h_ref:.3f} m"
        )
        title = station
        if highlighted_ids:
            label = "Set" if len(highlighted_ids) == 1 else "Sets"
            selection = f"{label} {', '.join(highlighted_ids)}"
            title = f"{station} · {selection}" if station else selection
        if style != "standard":
            from gmeterpy.plotting.vgg import style_fit

            style_fit(
                ax,
                style=style,
                set_lines=set_lines,
                highlighted_ids=highlighted_ids,
                label_sets=label_sets,
                band=band,
                curve=curve,
                extrapolation=extrapolation,
                reference=reference,
                h_ref=h_ref,
                observed_range=(observed_min, observed_max),
                title=title,
                degree=model.degree,
                gradient=gradient,
            )
            return fig
        if title:
            fig.suptitle(title, fontsize=14, y=0.95)
        ax.set_title(subtitle, fontsize=11)
        if set_lines:
            labels, handles = zip(*set_lines, strict=True)
            legend = ax.legend(
                handles,
                labels,
                title="Set ID",
                loc="best",
                ncols=(len(labels) + 19) // 20,
                fontsize=9,
                markerscale=0.7,
            )
            for text in legend.get_texts():
                text.set_parse_math(False)
                if text.get_text() in highlighted_ids:
                    text.set_fontweight("bold")

        return fig
