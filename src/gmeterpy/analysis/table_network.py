"""Joint adjustment of absolute control, readings and differences."""

from copy import deepcopy

import numpy as np
from statsmodels.regression.linear_model import OLS, WLS
from statsmodels.robust.robust_linear_model import RLM

from gmeterpy.analysis.adjustment import AdjustmentResults
from gmeterpy.analysis.dmatrices import _table_matrices, dmatrix_dummy, dmvstack
from gmeterpy.survey import GravityValues, RelativeReadings, Ties


class TableNetwork:
    """Assemble independent observation tables sharing named parameters.

    Use the same units and datum throughout. A tie observes the gravity
    at its end minus that at its start. Absolute observations enter as
    weighted rows, so their fitted values can differ from the inputs.

    Examples
    --------
    Two equally weighted observations of station A in mGal.

    >>> import pandas as pd
    >>> from gmeterpy.analysis import TableNetwork
    >>> from gmeterpy.survey import GravityValues
    >>> values = GravityValues(pd.DataFrame({"name": ["A", "A"], "g": [99., 101.]}))
    >>> fit = TableNetwork().add_data(values).adjust()
    >>> round(float(fit.params["A"]), 6)
    100.0
    """

    def __init__(self):
        self.stations = np.array([])
        self.fix_stations = np.array([])

        self.rgmeters = np.array([])
        self.fix_rgmeters = np.array([])
        self.det_rgmeters = np.array([])

        self.agmeters = np.array([])
        self.fix_agmeters = np.array([])
        self.det_agmeters = np.array([])

        self.dm = None
        self.wm = None
        self.l = None

        self._tables = set()

    def copy(self):
        return deepcopy(self)

    def add_data(self, data, **kwargs):
        """Append equations, aligning unknowns by column name.

        Parameters
        ----------
        data : RelativeReadings, Ties, GravityValues or measurement model
            At most one table of each kind. A custom model must supply
            ``dmatrices(**kwargs)`` returning the labelled design, a square
            weight block and a column of observations in the same order.
        **kwargs
            Options for the design. With a built-in table, ``w_col``
            names a column of positive relative inverse variances.
            Omit it for unit weights, even when the table lists standard
            deviations. Relative readings use Julian days for drift.
            For absolute meter offsets (``ag_shift=True``), ``fix_meters``
            lists meters with fixed zero offset. An empty list adds
            zero-offset observations with each meter's mean ``weight``,
            or unit weights with ``weighted_offset=False``.

        Returns
        -------
        TableNetwork
            This network with the new rows appended.

        Raises
        ------
        ValueError
            If the built-in table type has already been supplied.
        TypeError, KeyError
            If the data type is unsupported or required columns are missing.
        """
        kind = next(
            (
                cls
                for cls in (RelativeReadings, Ties, GravityValues)
                if isinstance(data, cls)
            ),
            None,
        )
        if kind in self._tables:
            raise ValueError("Combine tables of the same kind before adding them")

        dm, wm, l = _table_matrices(data, **kwargs)

        # Build the zero-offset constraints before modifying the network.
        # A missing weight column must leave a failed request safe to retry.
        fixed = kwargs.get("fix_meters", "all")
        if kind is GravityValues and fixed != "all" and len(fixed) == 0:
            offset = dmatrix_dummy(np.sort(data.agmeters()))
            if kwargs.get("weighted_offset", True):
                weights = data.data.groupby("meter_sn")["weight"].mean().sort_index()
            else:
                weights = np.ones(len(offset))
            dm, wm, l = dmvstack(
                dm, wm, l, offset, np.diag(weights), np.zeros((len(offset), 1))
            )

        if self.dm is not None:
            self.dm, self.wm, self.l = dmvstack(self.dm, self.wm, self.l, dm, wm, l)
        else:
            self.dm, self.wm, self.l = dm, wm, l

        if hasattr(data, "stations"):
            self.stations = np.unique(np.append(self.stations, data.stations()))
        if hasattr(data, "rgmeters"):
            self.rgmeters = np.unique(np.append(self.rgmeters, data.rgmeters()))
        if hasattr(data, "agmeters"):
            self.agmeters = np.unique(np.append(self.agmeters, data.agmeters()))

        if isinstance(data, (RelativeReadings, Ties)):
            if isinstance(data, RelativeReadings):
                self.readings = data
            elif isinstance(data, Ties):
                self.ties = data

            if fixed != "all":
                self.fix_rgmeters = np.append(self.fix_rgmeters, fixed)
                det_rgmeters = [x for x in self.rgmeters if x not in self.fix_rgmeters]
                self.det_rgmeters = np.append(self.det_rgmeters, det_rgmeters)

        elif isinstance(data, GravityValues):
            self.fix_stations = data
            if fixed != "all":
                self.fix_agmeters = np.append(self.fix_agmeters, fixed)
                det_agmeters = np.setdiff1d(self.agmeters, fixed)
                self.det_agmeters = np.append(self.det_agmeters, det_agmeters)
        self.det_rgmeters = np.unique(self.det_rgmeters)

        if kind is not None:
            self._tables.add(kind)
        return self

    def det_stations(self):
        """Return station names without absolute observations."""
        if GravityValues not in self._tables:
            return self.stations.copy()
        return np.setdiff1d(self.stations, self.fix_stations.stations())

    def adjust(self, method="WLS", **kwargs):
        """Estimate the parameters of the assembled table equations.

        Parameters
        ----------
        method : {"WLS", "OLS", "RLM"}, optional
            Weighted least squares (default) uses the diagonal of the
            assembled weight matrix. Ordinary least squares and robust
            linear modelling ignore supplied weights.
        **kwargs
            Passed to the selected statsmodels model constructor.

        Returns
        -------
        AdjustmentResults
            Labelled estimates, standard errors and fitted model.
            Residuals are observed minus fitted in the original units.
            A rank deficient design can give non-unique estimates. Check
            the datum before interpreting individual station values.

        Raises
        ------
        ValueError
            If the network is empty or the method is unknown.
        """
        if self.dm is None:
            raise ValueError("Add observations before adjustment")
        if method == "OLS":
            model = OLS(self.l, self.dm, **kwargs)
        elif method == "WLS":
            model = WLS(self.l, self.dm, weights=np.diag(self.wm), **kwargs)
        elif method == "RLM":
            model = RLM(self.l, self.dm, **kwargs)
        else:
            raise ValueError("Expected WLS, OLS or RLM")

        return AdjustmentResults(self, model.fit())
