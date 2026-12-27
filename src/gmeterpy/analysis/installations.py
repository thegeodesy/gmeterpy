"""Repeat installations, measured returns and drift-free checks."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.linalg import qr
from thegeodesy.metrology import Quantity

from ._linear import transform
from .diagnostics import _inventory
from .loop_differences import _standard_errors
from .network import RelativeDesign


@dataclass(frozen=True, slots=True, eq=False)
class InstallationStudy:
    """Observed returns and independent closure equations for one configuration.

    Attributes
    ----------
    setups : pandas.DataFrame
        Retained setups in acquisition order, with contributing reading
        IDs, arithmetic mean indications (µGal) and UTC mean epochs.
    returns : pandas.DataFrame
        Each later installation minus the first at its point, before
        eliminating zeros, linear drift and declared steps. A return
        to the point after leaving it differs from a reinstallation
        at that point. A new traverse has its own history.
    differences, closures : Quantity or None
        Raw differences and model-eliminating checks in µGal, or None
        when unavailable. Linear independence need not imply statistical
        independence. Use ``closures.covariance(closures)`` for all checks.
    contrasts, matrix : numpy.ndarray
        Closure coefficients on ``returns`` and on the full network
        table respectively. Each row eliminates all fitted parameters.
    offsets : numpy.ndarray
        Response of the closures to unit shifts of entire installations.
        For independent shifts of common standard deviation s the added
        closure covariance is s² times ``offsets @ offsets.T``.
    variance_ugal2 : float
        Signed excess variance per installation in µGal². Missing for
        unresolved closure errors or no redundancy. A negative estimate
        indicates less scatter than predicted by the supplied sources.
    """

    setups: pd.DataFrame
    returns: pd.DataFrame
    differences: Quantity | None
    closures: Quantity | None
    contrasts: np.ndarray
    matrix: np.ndarray
    offsets: np.ndarray
    variance_ugal2: float


def _eliminate(effects):
    """Use the best separated return rows as pivots for nuisance terms."""
    n = len(effects)
    if n == 0:
        return np.empty((0, 0))
    scale = np.linalg.norm(effects, axis=0)
    normalized = effects[:, scale > 0] / scale[scale > 0]
    if not normalized.size:
        return np.eye(n)
    _, r, pivots = qr(normalized.T, pivoting=True, mode="economic")
    rank = np.count_nonzero(
        abs(np.diag(r)) > max(normalized.shape) * np.finfo(float).eps * abs(r[0, 0])
    )
    leading = pivots[:rank]
    rest = np.sort(pivots[rank:])
    basis = np.eye(n)[rest]
    basis[:, leading] = -np.linalg.solve(r[:rank, :rank], r[:rank, rank:])[
        :, np.argsort(pivots[rank:])
    ].T
    return basis


def _study(problem, data):
    groups = data.groupby("installation", sort=False)
    setups = groups.agg(
        point=("point", "first"),
        traverse=("traverse", "first"),
        setup=("setup", "first"),
        visit=("visit", "first"),
        ids=("id", tuple),
        count=("id", "size"),
        mean_ugal=("observed_ugal", "mean"),
    ).reset_index()
    averages = np.zeros((len(setups), len(problem.table)))
    links = []
    first = {}
    epochs = []
    for i, (_, part) in enumerate(groups):
        averages[i, part.index] = 1 / len(part)
        origin = part.utc.iloc[0]
        epochs.append(origin + (part.utc - origin).mean())
        j = first.setdefault(setups.point[i], i)
        if j != i:
            if setups.traverse[i] != setups.traverse[j]:
                kind = "new traverse"
            elif setups.visit[i] == setups.visit[j]:
                kind = "reinstallation"
            else:
                kind = "return"
            links.append((j, i, kind))
    setups["utc"] = epochs
    a = [j for j, _, _ in links]
    b = [i for _, i, _ in links]
    pairs = np.eye(len(setups))[b] - np.eye(len(setups))[a]
    returns = pd.DataFrame(
        dict(
            point=setups.point.iloc[b].to_list(),
            start=tuple(setups.installation[j] for j in a),
            end=tuple(setups.installation[i] for i in b),
            kind=[kind for _, _, kind in links],
            elapsed_h=[
                (epochs[i] - epochs[j]).total_seconds() / 3600 for j, i, _ in links
            ],
        )
    )
    # Means of binary columns must preserve a common zero or step exactly.
    x = problem.matrix
    means = averages @ x
    for i, (_, part) in enumerate(groups):
        block = x[part.index]
        fixed = np.ptp(block, axis=0) == 0
        means[i, fixed] = block[0, fixed]
    basis = _eliminate(pairs @ means)
    offsets = basis @ pairs
    matrix = offsets @ averages
    raw = closures = None
    variance = np.nan
    if links:
        # Centre the large indications by point before differencing.
        idx = data.index.to_numpy()
        anchors = data.assign(row=idx).groupby("point").row.transform("first")
        centred = problem.values[idx] - problem.values[anchors.to_numpy()]
        raw = transform(pairs @ averages[:, idx], centred)
        returns["delta_ugal"] = raw.nominal.magnitude
        returns["std_ugal"] = _standard_errors(raw)
    if len(basis):
        closures = transform(basis, raw)
        if not closures.uncertainty.missing:
            q = offsets @ offsets.T
            c = closures.nominal.magnitude
            known = closures.covariance(closures).magnitude
            variance = (
                c @ np.linalg.solve(q, c) - np.trace(np.linalg.solve(q, known))
            ) / len(c)
    return InstallationStudy(
        setups, returns, raw, closures, basis, matrix, offsets, float(variance)
    )


def installation_repeatability(problem):
    """Compare successive installations without fitting the gravity network.

    Parameters
    ----------
    problem : RelativeDesign
        Bound network containing individual readings. Assume comparable
        independent installations within each meter and configuration.
        Reduced ties supply no setup information.

    Returns
    -------
    dict
        ``InstallationStudy`` keyed by (physical meter, configuration).
        The raw difference at each mark is relative to its first
        nonempty installation in that group. Each setup contributes
        its arithmetic mean at the actual retained epochs.

    Raises
    ------
    TypeError, ValueError
        For an invalid design or absent raw observations.

    Notes
    -----
    Form closures c from return contrasts that annihilate the bound
    design. For the closure response B to installation errors, put
    Q = B Bᵀ. With known input contribution C, the signed estimate is
    (cᵀ Q⁻¹ c − trace(Q⁻¹ C)) divided by the number of independent checks.
    It assumes zero mean and one additional independent variance shared
    by all installations in the group. Other errors or steps can also
    produce excess scatter. No variance is adopted automatically.

    Examples
    --------
    See the Scintrex guide for ``installation_repeatability(design)``
    with a free rate and with constant meter zeros.
    """
    if not isinstance(problem, RelativeDesign):
        raise TypeError("Expected a bound relative design")
    rows = _inventory(problem)
    # Keep departures visible even when a whole installation is excluded.
    rows["visit"] = rows.point.ne(
        rows.groupby("traverse", sort=False).point.shift()
    ).cumsum()
    active = rows.loc[rows.accepted].reset_index(drop=True)
    return {
        key: _study(problem, g)
        for key, g in active.groupby(["meter", "configuration"], sort=False)
    }
