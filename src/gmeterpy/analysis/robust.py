"""Huber loss on physical groups of gravity observations."""

from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Real
from types import MappingProxyType

import numpy as np
from thegeodesy import analysis
from thegeodesy.metrology import Source


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Huber:
    """Choose which observations may be disturbed together in an adjustment.

    Parameters
    ----------
    groups : {'setup', 'run'} or mapping, optional
        Default to one group per retained reading or tie. Use 'setup' for
        a shared disturbance within each installation of a raw traverse,
        or 'run' for all ties from each vertical run. These groups are
        numbered from zero in order of first appearance. Alternatively,
        map every retained ID (tie index for vertical surveys) to an
        integer or non-blank string. Repeated labels share one weight.
    cutoff : float or mapping, optional
        Positive dimensionless threshold, common or keyed by group.
        The default of 1.345 is a tuning choice for scalar observations.
        Choose explicitly for multi-row groups, accounting for the
        dimension of each group.
    shared : tuple of thegeodesy.metrology.Source, optional
        Trusted Gaussian sources from a relative network's
        ``design.values.responses`` under full covariance weighting.
        Their signed responses in µGal are already in the covariance.
        ``huber.source_offsets`` follows source order and then column
        order within each response. The remaining errors must be
        independent between groups.
    max_iterations : int, default 200
        Positive limit on weighted solves, including the initial fit.
    rtol : float, default 1e-10
        Relative tolerance on successive weights, between zero and one.

    Notes
    -----
    Pass as ``huber`` to a loop, network or vertical adjustment. In each
    group let d² = eᵀ C⁻¹ e for errors e in µGal after allowing for
    shared sources, with fixed group covariance C in µGal². The precision
    multiplier is one up to the cutoff c and c/d above it. This extends
    the scalar rule in [1]_ (equation 17) to group distances with external
    scales. A single group without shared effects gives the same estimates
    as least squares under the supplied covariance. Leverage can conceal
    a disturbance.

    Inspect ``huber_group``, ``huber_cutoff``, ``huber_radius`` and
    ``huber_weight`` in the result table. Weights do not change the
    selection. Uncertainties use the local derivative of the estimates
    with respect to the observations, including changes in the weights.
    They exclude model selection and uncertainty in the supplied
    covariance. A fit fails when this derivative is undefined or the
    weights fail to converge.

    References
    ----------
    .. [1] Duchnowski, R. and Wyszkowska, P. (2024). Robust procedures in
       processing measurements in geodesy and surveying: a review.
       Measurement Science and Technology 35, 052002, §3.
       https://doi.org/10.1088/1361-6501/ad28ec

    Examples
    --------
    Four independent upward ties over 1 m with standard uncertainty 1 µGal.

    >>> import numpy as np
    >>> import pandas as pd
    >>> from gmeterpy.analysis import Huber, fit_vertical_survey
    >>> ties = pd.DataFrame(dict(runn=range(4), level_1=0, level_2=1000,
    ...                          delta_g=[-300., -300., -300., -285.]))
    >>> fit = fit_vertical_survey(ties, station="A", height_datum="mark",
    ...                           degree=1, tie_covariance=pd.DataFrame(np.eye(4)),
    ...                           huber=Huber(cutoff=1))
    >>> fit.amplitudes.nominal.magnitude.round(5).tolist()
    [-299.66667]
    """

    groups: str | Mapping | None = None
    cutoff: float | Mapping | None = None
    shared: tuple[Source, ...] = ()
    max_iterations: int = 200
    rtol: float = 1e-10

    def __post_init__(self):
        if self.groups is not None and not isinstance(self.groups, str | Mapping):
            raise TypeError("Specify setup, run or a mapping from observation IDs")
        if self.cutoff is not None and not isinstance(self.cutoff, Real | Mapping):
            raise TypeError("Supply a scalar cutoff or a mapping from group labels")
        for key in ("groups", "cutoff"):
            value = getattr(self, key)
            if isinstance(value, Mapping):
                object.__setattr__(self, key, MappingProxyType(dict(value)))
        sources = tuple(self.shared)
        if not all(isinstance(s, Source) and s.known for s in sources) or len(
            set(sources)
        ) != len(sources):
            raise ValueError("Supply distinct known uncertainty sources")
        object.__setattr__(self, "shared", sources)

    def _labels(self, table, vertical):
        if self.groups is None:
            return tuple(range(len(table)))
        if isinstance(self.groups, Mapping):
            ids = table.index if vertical else table.id
            if set(ids) != self.groups.keys():
                raise ValueError("Supply a group for each retained observation ID")
            return tuple(self.groups[key] for key in ids)
        if vertical and self.groups == "run":
            keys = table.runn
        elif (
            not vertical
            and self.groups == "setup"
            and "setup" in table
            and table.setup.notna().all()
        ):
            keys = zip(
                table.get("traverse", [None] * len(table)), table.setup, strict=True
            )
        else:
            raise ValueError("Use 'setup' for readings or 'run' for vertical ties")
        index = {}
        return tuple(index.setdefault(key, len(index)) for key in keys)


def _fit_huber(options, design, y, covariance, table, *, values=None, vertical=False):
    """Resolve physical groups and attach dimensionless diagnostics to active rows."""
    if not isinstance(options, Huber):
        raise TypeError("Specify huber as a Huber configuration")
    groups = options._labels(table, vertical)
    keys = tuple(dict.fromkeys(groups))
    cutoff = options.cutoff
    if cutoff is None:
        if len(keys) < len(groups):
            raise ValueError("Choose a cutoff for multi-row Huber groups")
        cutoff = 1.345
    elif isinstance(cutoff, Mapping):
        if set(keys) != cutoff.keys():
            raise ValueError("Specify a cutoff for each Huber group")
        cutoff = [cutoff[k] for k in keys]

    shared = None
    if options.shared:
        if values is None:
            raise ValueError("Shared sources require network covariance weighting")
        responses = values.responses
        if not set(options.shared) <= responses.keys():
            raise ValueError("Unknown shared source in the fitted observations")
        shared = np.column_stack([responses[s].toarray() for s in options.shared])

    fit = analysis.adjust_huber(
        design,
        y,
        covariance,
        groups=groups,
        cutoff=cutoff,
        shared=shared,
        max_iterations=options.max_iterations,
        rtol=options.rtol,
    )
    index = {key: i for i, key in enumerate(fit.groups)}
    rows = [index[g] for g in groups]
    table["huber_group"] = groups
    table["huber_cutoff"] = cutoff if np.isscalar(cutoff) else np.asarray(cutoff)[rows]
    table["huber_radius"] = fit.radii[rows]
    table["huber_weight"] = fit.weights[rows]
    return fit
