"""Relative scales from a repeated, externally surveyed gravity interval."""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from thegeodesy import analysis, u
from thegeodesy.metrology import Quantity, propagate

from gmeterpy.survey import RelativeSurvey
from gmeterpy.survey.relative import _label

from ._linear import transform
from .relative import fit_relative_loop


@dataclass(frozen=True, slots=True, kw_only=True)
class LineControl:
    """Identify the external end-minus-start gravity interval for a scale fit.

    Parameters
    ----------
    start, end : str
        Distinct physical marks, in the reporting direction.
    gravity : thegeodesy.metrology.Quantity
        Nonzero, signed scalar reference difference in acceleration units.
        Reuse this quantity for all scales based on the same evidence.
    height : pint.Quantity
        Fixed common sensor and control height above each local origin.
    height_datum, tide_system : str
        Declared origins and tidal convention for the reference.
    reference : str
        Source and revision of the independent control.

    Raises
    ------
    ValueError
        For missing labels, identical endpoints, invalid units or a zero span.
    """

    start: str
    end: str
    gravity: Quantity
    height: u.Quantity
    height_datum: str
    tide_system: str
    reference: str

    def __post_init__(self):
        for name in ("start", "end", "height_datum", "tide_system", "reference"):
            object.__setattr__(self, name, _label(getattr(self, name), name))
        if self.start == self.end:
            raise ValueError("Specify distinct control marks")
        if (
            not isinstance(self.gravity, Quantity)
            or self.gravity.nominal.ndim != 0
            or self.gravity.nominal.magnitude == 0
        ):
            raise ValueError("Supply one nonzero reference gravity interval")
        object.__setattr__(self, "gravity", self.gravity.to(u.uGal))
        if (
            not isinstance(self.height, u.Quantity)
            or self.height.ndim != 0
            or not np.isfinite(self.height.magnitude)
        ):
            raise ValueError("Specify a finite common sensor height")
        height = self.height.to(u.m).copy()
        height.magnitude.setflags(write=False)
        object.__setattr__(self, "height", height)


@dataclass(frozen=True, slots=True, eq=False)
class CalibrationLineFit:
    """Scale estimates ordered by physical meter, conditional on the line model.

    ``factors`` are dimensionless. ``intervals`` and ``residuals`` give
    each traverse's indicated difference and observed minus fitted
    discrepancy in µGal. ``loops`` contains the individual drift fits.
    """

    control: LineControl
    survey: RelativeSurvey
    configurations: tuple
    loops: tuple = field(repr=False)
    intervals: Quantity
    residuals: Quantity
    factors: Quantity
    weighting: str

    @property
    def table(self):
        """Traverse intervals, residuals and fitted scale with retained counts."""
        return pd.DataFrame(
            [
                dict(
                    traverse=item.key,
                    readings=len(loop.table),
                    indicated_ugal=self.intervals.nominal.magnitude[i],
                    residual_ugal=self.residuals.nominal.magnitude[i],
                    factor=self.factors.nominal.magnitude[
                        self.survey.meters.index(item.meter)
                    ],
                )
                for i, (item, loop) in enumerate(
                    zip(self.survey.traverses, self.loops, strict=True)
                )
            ]
        )

    @property
    def dof(self):
        """Between-traverse residual degrees of freedom, excluding within-loop fits."""
        return len(self.loops) - len(self.survey.meters)

    @property
    def chi_square(self):
        """Between-traverse weighted residual sum of squares, or None for equal weights."""
        if self.weighting == "equal":
            return None
        residual = self.residuals.nominal.magnitude
        return float(
            residual
            @ np.linalg.solve(
                self.intervals.covariance(self.intervals).magnitude, residual
            )
        )

    def covariance(self):
        """Dimensionless joint scale covariance in ``survey.meters`` order."""
        return self.factors.covariance(self.factors)

    def certificate(self, meter, *, certificate_id, version, valid_from, valid_until):
        """Bind a reviewed factor to an explicitly justified validity interval.

        Parameters
        ----------
        meter : tuple of str
            Model and physical serial from ``survey.meters``.
        certificate_id, version : str
            Document and revision of this line reduction.
        valid_from, valid_until : datetime or str
            Inclusive start and exclusive end in UTC. The caller must
            establish configuration stability across this interval.

        Returns
        -------
        gmeterpy.meters.scintrex.ScaleCalibration
            Record on the corrected pre-drift basis retaining the shared
            control error and the meter's contributing acquisition rows.

        Raises
        ------
        ValueError
            For an unknown meter or invalid record fields.
        """
        from gmeterpy.meters.scintrex import ScaleCalibration

        i = self.survey.meters.index(meter)
        ids = []
        sources = []
        for t in self.survey.traverses:
            if t.meter == meter:
                table = t.readings.table
                rows = table.loc[table.accepted]
                ids.extend(rows.id)
                sources.extend(zip(rows.source, rows.source_line, strict=True))
        return ScaleCalibration(
            meter=meter,
            configuration=self.configurations[i],
            certificate_id=certificate_id,
            version=version,
            reference=self.control.reference,
            valid_from=valid_from,
            valid_until=valid_until,
            factor=self.factors[i],
            basis="corrected",
            contributors=ids,
            source_rows=sources,
        )


def fit_calibration_line(
    survey, control, *, configurations, drift, weighting="uncertainty"
):
    """Estimate one positive scale per meter on a common calibration interval.

    Parameters
    ----------
    survey : RelativeSurvey
        Reviewed pre-drift traverses of the control marks. By supplying
        these you assert all measurements are at the control height
        and use compatible environmental corrections. Each traverse
        must have an independent zero and cover both marks.
    control : LineControl
        Independent end-minus-start reference, shared across meters.
    configurations : mapping
        One verified configuration label per (model, serial) key.
    drift : {'none', 'linear'}
        Fit one intercept per station and optionally one rate per traverse.
    weighting : {'uncertainty', 'equal'}, optional
        Use supplied independent reading uncertainties and corresponding
        interval covariance, or equal weights at both stages. Unknown
        standard uncertainties remain unknown with equal weights.

    Returns
    -------
    CalibrationLineFit
        Indicated intervals, drift fits and correlated scale estimates.

    Raises
    ------
    ValueError
        For missing control, mismatched metadata, reused zeros, deficient
        geometry, incompatible signs or an already scaled input.

    Notes
    -----
    For control D and positive scale k, each indicated interval estimates
    D/k. With an independent external D and a free factor per meter,
    estimate each mean indication by least squares, then divide D by the
    mean. This parameterization keeps the single reference observation
    shared. First-order uncertainty assumes well resolved, nonzero spans.
    This procedure estimates no offsets or nonlinear response.
    """
    if not isinstance(survey, RelativeSurvey) or not isinstance(control, LineControl):
        raise ValueError(
            "A survey and external line control are needed to identify scale"
        )
    meters = survey.meters
    if set(configurations) != set(meters):
        raise ValueError("Supply one configuration per physical meter")
    settings = tuple(_label(configurations[m], "configuration") for m in meters)
    if len({t.state for t in survey.traverses}) != len(survey.traverses):
        raise ValueError("Line reductions require separate traverse zeros")

    channels = {}
    loops = []
    spans = []
    design = np.zeros((len(survey.traverses), len(meters)))
    for i, item in enumerate(survey.traverses):
        rows = item.readings
        if (
            channels.setdefault(item.meter, rows.active_corrections)
            != rows.active_corrections
        ):
            raise ValueError("Inconsistent correction choices for the same meter")
        if item.tide_system != control.tide_system:
            raise ValueError("Inconsistent tide system on the line")
        if set(rows.active_corrections).intersection(
            {"c_calibr", "c_scale", "c_height"}
        ):
            raise ValueError("Use unscaled indications at the control height")
        if "c_drift" in rows.active_corrections:
            raise ValueError("Use pre-drift indications on the line")
        fit = fit_relative_loop(
            rows, drift=drift, weighting=weighting, reference=control.start
        )
        if control.end not in fit.points:
            raise ValueError("Missing end mark on the calibration line")
        spans.append(fit.ties([(control.start, control.end)]).gravity[0])
        loops.append(fit)
        design[i, meters.index(item.meter)] = 1

    intervals = Quantity.stack(spans)
    if np.any(intervals.covariance(control.gravity).magnitude):
        raise ValueError("Use an independent external control")
    cov = (
        intervals.covariance(intervals).magnitude
        if weighting == "uncertainty"
        else np.eye(len(spans))
    )
    adjustment = analysis.adjust_linear(design, intervals.nominal.magnitude, cov)
    means = propagate(adjustment.parameters * u.uGal, (intervals, adjustment.gain))
    if np.any(intervals.nominal.magnitude * control.gravity.nominal.magnitude <= 0):
        raise ValueError("Check interval direction and nonzero scale leverage")
    return CalibrationLineFit(
        control,
        survey,
        settings,
        tuple(loops),
        intervals,
        intervals - transform(design, means),
        control.gravity / means,
        weighting,
    )
