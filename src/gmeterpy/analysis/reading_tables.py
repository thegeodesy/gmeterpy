"""Robust fits and cycle closures for tabulated relative observations."""

import networkx as nx
import numpy as np
import pandas as pd
from statsmodels.robust.norms import HuberT
from statsmodels.robust.robust_linear_model import RLM

from gmeterpy.survey import Ties

from .adjustment import AdjustmentResults
from .dmatrices import _table_matrices


def fit_reading_table(
    readings,
    *,
    gravity=True,
    drift_args=None,
    sm_model=RLM,
    sm_model_args=None,
    **kwargs,
):
    """Fit the historical station and drift model used by the loop command.

    Parameters
    ----------
    readings : gmeterpy.survey.RelativeReadings
        Selected readings with station names, corrected gravity in
        ``g_result`` and Julian days in ``jd``. The clock and gravity
        units are those of the input table, usually UTC and mGal.
    gravity : bool, optional
        Include station terms by default.
    drift_args : dict, optional
        Polynomial options. Default to order one in elapsed days since
        the earliest retained reading.
    sm_model : callable, optional
        Statsmodels model class. Default to robust linear regression.
    sm_model_args : dict, optional
        Constructor arguments. Default to a Huber T norm. Supply an
        empty mapping for a model that does not take a norm.
    **kwargs
        Additional design options for ``dmatrix_relative_gravity_readings``.

    Returns
    -------
    RelativeReadingsResults
        Fitted model with observed minus fitted residuals, signed drift
        correction and end-minus-start differences in the input units.

    Raises
    ------
    KeyError, ValueError
        For missing columns or unsupported design options.

    Notes
    -----
    Updates the processing settings of the supplied table with the time
    origin and drift options. The polynomial includes a constant alongside
    the station terms. Interpret differences, since individual intercepts
    then depend on the generalized inverse. The fit uses the historical
    weighting convention and does not propagate shared error sources.

    Examples
    --------
    Fit repeated stations without a drift term in this short synthetic
    table. Each group has the same scatter and B is 2 mGal above A.

    >>> import pandas as pd
    >>> from gmeterpy.survey import RelativeReadings
    >>> from gmeterpy.analysis import fit_reading_table
    >>> data = pd.DataFrame(
    ...     {"name": list("AABBAA"), "sid": [1, 1, 2, 2, 1, 1],
    ...      "g": [99., 101., 101., 103., 99., 101.],
    ...      "meter_sn": "M", "operator": "team"},
    ...     index=pd.date_range("2020-01-01", periods=6, freq="min"))
    >>> result = fit_reading_table(RelativeReadings(data), drift=False)
    >>> result.ties().data.delta_g.round(6).tolist()
    [2.0]
    """
    if sm_model_args is None:
        sm_model_args = {"M": HuberT()}
    if drift_args is None:
        drift_args = {"drift_order": 1}

    design, _, observed = _table_matrices(
        readings, gravity=gravity, drift_args=drift_args, **kwargs
    )
    result = sm_model(
        observed.astype(float), design.astype(float), **sm_model_args
    ).fit()

    readings._proc["t0"] = readings.data.jd.min()
    readings._proc.update(drift_args)
    return RelativeReadingsResults(readings, result)


class RelativeReadingsResults(AdjustmentResults):
    """Station and polynomial coefficients of a fitted reading table.

    Use ``ties`` for oriented differences and their marginal standard
    errors. The fitted drift correction is the negative of the nonconstant
    terms, evaluated in days for the default time column.
    """

    def __init__(self, readings, results):

        super().__init__(readings, results)

        self.readings = self.model

        self.order = self.readings._proc["drift_order"]
        self.t0 = self.readings.data.jd.min()

    def drift(self):
        coefs = np.append(self.res.params[-self.order :][::-1], 0)
        return -np.poly1d(coefs, variable="t")

    def has_ties(self):
        return len(self.readings.stations()) >= 2

    def ties(self, ref=None, sort=False):
        stations = self.readings.stations()

        if not self.has_ties():
            print("Warning: You have only one station. Nothing to tie with")
            return Ties()

        adjg = pd.DataFrame(
            {"g": self.res.params[stations], "stdev": self.res.bse[stations]}
        )
        if sort:
            if isinstance(sort, bool):
                adjg = adjg.sort_index()
            elif isinstance(sort, list):
                adjg = adjg.loc[sort]

        if ref is None:
            from_st = adjg.index.values[:-1]
            to_st = adjg.index.values[1:]
            delta_g = (adjg.g.shift(-1) - adjg.g).values[:-1]
        elif isinstance(ref, str):
            if ref not in stations:
                raise Exception(f"Station {ref} does not exist.")
            else:
                from_st = ref
                to_st = adjg[adjg.index != ref].index.values
                delta_g = (adjg.loc[to_st].g - adjg.loc[from_st].g).values
        elif isinstance(ref, list):
            from_st, to_st = [p for p in zip(*ref, strict=False)]
            delta_g = [
                adjg.loc[p2].g - adjg.loc[p1].g
                for p1, p2 in zip(from_st, to_st, strict=False)
            ]

        ties = pd.DataFrame(
            {
                "from": from_st,
                "to": to_st,
                "delta_g": delta_g,
            }
        )

        ties["date"] = self.readings.data.index.date[0].strftime("%Y-%m-%d")
        ties["meter_sn"] = self.readings.data.meter_sn.unique()[0]
        ties["operator"] = self.readings.data.operator.unique()[0]

        count = self.readings.data.groupby("name").setup.unique()

        for index, row in ties.iterrows():
            name1 = row["from"]
            name2 = row["to"]

            var1 = self.res.bse[name1] ** 2
            var2 = self.res.bse[name2] ** 2
            covar = self.res.cov_params()[name1][name2]
            stdev = np.sqrt(var1 + var2 - 2 * covar)

            ties.loc[index, "stdev"] = stdev
            ties.loc[index, "n"] = min(len(count[name2]), len(count[name1]))

        return Ties(ties)

    def report(self):
        out = ""
        meter = self.readings.rgmeters()[0]
        out += "Meter: "
        out += str(meter) + "\n"
        out += "== Parameters ==\n"
        out += "Truncate@start: "
        out += str(self.readings._proc["truncate_before"])
        out += "\nTruncate@end: "
        out += str(self.readings._proc["truncate_after"]) + "\n"

        out += self.res.summary2().tables[0].to_string(index=False, header=False)

        out += "\n== Results ==\n"
        out += self.res.summary2().tables[1].iloc[:, :2].to_string()
        out += "\n== Covariance matrix ==\n"
        out += self.res.cov_params().to_string(float_format="{:.4E}".format)

        return out


def _closures(df, root=None):
    """Closures analysis in the network."""

    network = nx.from_pandas_edgelist(
        df, "from", "to", edge_attr="delta_g", create_using=nx.DiGraph()
    )

    basis = nx.cycle_basis(network.to_undirected(), root=root)
    out = []
    for closure in basis:
        closure_sum = 0
        for node1, node2 in zip(closure, closure[1:] + closure[:1], strict=False):
            if network.has_edge(node1, node2):
                dg = network[node1][node2]["delta_g"]
            else:
                dg = -network[node2][node1]["delta_g"]
            closure_sum += dg
        out.append((closure, round(closure_sum, 4)))

    return out


def tie_closures(ties, *, by=None, root=None):
    """Sum oriented mean ties around cycles in the station graph.

    Parameters
    ----------
    ties : gmeterpy.survey.Ties
        Differences in common gravity units, oriented by station name.
    by : str, optional
        Column for independent groups. By default pool the entire table.
    root : str, optional
        Starting station for the cycle basis. Default to the graph order.

    Returns
    -------
    list or dict
        Each item gives the ordered cycle and signed sum rounded to four
        decimals in the input units. With grouping, only groups with
        cycles appear in the dictionary, keyed by their string labels.

    Notes
    -----
    Repeated ties between the same two marks are averaged. A missing
    cycle cannot establish agreement between repeated visits.
    """
    if by is None:
        df = ties.data.groupby(["from", "to"])
        out = _closures(df.delta_g.mean().reset_index(drop=False), root=root)
    else:
        out = {}
        for i, group in ties.data.groupby(by):
            df = group.groupby(["from", "to"])
            cl = _closures(df.delta_g.mean().reset_index(drop=False), root=root)
            if cl:
                out[str(i)] = cl

    return out
