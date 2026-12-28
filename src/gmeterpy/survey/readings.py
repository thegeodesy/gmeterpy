"""Observation tables with dependent gravity corrections."""

import copy
from contextlib import contextmanager
from graphlib import TopologicalSorter

import numpy as np
import pandas as pd
from thegeodesy import u
from thegeodesy.metrology import magnitude_in
from thegeodesy.referencing import Epoch

__all__ = ["Readings"]


class Readings:
    """Gravity observations with named, additive corrections.

    Each row represents one observation. The uncorrected value is stored
    in ``g``. The sum of that value and the active signed corrections is
    stored in ``g_result``. Rows may repeat an epoch or occur out of order.

    Parameters
    ----------
    data : pandas.DataFrame, optional
        Observations indexed by time with a numeric gravity column ``g``.
        The table is copied. Omit it to start with an empty collection.
    meta : dict, optional
        Metadata describing this collection of observations.
    units : dict, optional
        Mapping of column names to shared Pint units. Specify the unit of
        ``g`` when supplying corrections in another unit.
    corrections : dict, optional
        Map each correction name to a pair of a source and its keyword
        arguments, as accepted by `set_correction`. By default, columns
        containing ``c_`` supply signed corrections. Pass an empty mapping
        to leave them inactive.
    **kwargs
        Additional reader options. The ``proc`` mapping retains processing
        settings for the instrument.
    """

    def __init__(self, data=None, meta=None, units=None, corrections=None, **kwargs):
        self._data = pd.DataFrame() if data is None else data.copy()
        self._meta = {} if meta is None else copy.deepcopy(meta)

        if corrections is None:
            self._corrections = {
                key: (key, {}) for key in self._data.columns if "c_" in key
            }
        else:
            self._corrections = {
                name: copy.deepcopy(term) for name, term in corrections.items()
            }

        self._proc = kwargs.pop("proc", {})
        self.units = {} if units is None else units.copy()
        self._column_meta = {}

        if not self._data.empty:
            self._update_g_result()
            self._data["jd"] = self._data.index.to_julian_date()

    @property
    def data(self):
        return self._data

    @data.setter
    def data(self, d):
        self._data = d

    @property
    def meta(self):
        return self._meta

    @property
    def corrections(self):
        """Return the active source and keyword arguments for each correction.

        Positional vectors are represented by their stored column name
        after assignment. Use `set_correction` and `del_correction` to
        change the active terms and update corrected gravity together.
        """
        return self._corrections

    @property
    def columns(self):
        """Return all column labels in the data."""
        return list(self._data.columns.values)

    @property
    def index(self):
        """Return index of the data."""
        return self._data.index

    @property
    def time(self):
        """Return observation epochs in row order, preserving fractional seconds.

        Returns
        -------
        thegeodesy.referencing.Epoch
            One UTC time per row, including repetitions. A timezone-aware
            index is converted to UTC. A naive index must already represent
            UTC, with any instrument clock offset applied on import.

        Raises
        ------
        ValueError
            If the index is not a DatetimeIndex or contains missing times.

        Notes
        -----
        The conversion uses the timestamps directly. A single floating-point
        Julian date can lose precision near a day boundary. Pandas timestamps
        cannot represent a UTC leap-second instant.
        """
        index = self.index
        if not isinstance(index, pd.DatetimeIndex) or index.hasnans:
            raise ValueError("Expected a DatetimeIndex without missing epochs")

        if index.tz is not None:
            index = index.tz_convert(None)

        return Epoch.from_datetime64(index.to_numpy(), scale="utc")

    def copy(self):
        return copy.deepcopy(self)

    def quantity(self, column):
        """Read a column in its registered physical unit.

        Parameters
        ----------
        column : str
            Name of an observation, auxiliary input or correction column.

        Returns
        -------
        pint.Quantity
            Independent values in the current row order. Use ``metadata``
            for the source record, or ``measurement`` for both together.

        Raises
        ------
        KeyError
            If the column is missing or has no assigned unit.
        """
        return u.Quantity(self._data[column].to_numpy(copy=True), self.units[column])

    def metadata(self, column):
        """Read the provenance of one column without evaluating its model.

        Parameters
        ----------
        column : str
            Name of the observation, input or correction.

        Returns
        -------
        dict
            Independent source information, including any recorded model
            settings and checksums. Empty when the source is unspecified.

        Raises
        ------
        KeyError
            If the column does not exist.
        """
        if column not in self._data:
            raise KeyError(column)
        return copy.deepcopy(self._column_meta.get(column) or {})

    def measurement(self, column):
        """Copy a physical column and its provenance together.

        Parameters
        ----------
        column : str
            Name of a column with a registered unit.

        Returns
        -------
        gmeterpy.models.Measurement
            Values in the current row order and their column metadata.
            Use this result to transfer a correction with its provenance.

        Raises
        ------
        KeyError
            If the column or its unit is missing.
        """
        from gmeterpy.models import Measurement

        return Measurement(self.quantity(column), self._column_meta.get(column) or {})

    def add_quantity_column(self, column, quantity):
        """Store a measured input and refresh corrections that depend on it.

        Parameters
        ----------
        column : str
            Name of the input column to add or replace. Use
            `set_correction` to replace an active correction.
        quantity : pint.Quantity or gmeterpy.models.Measurement
            Scalar to broadcast or one value per row in the current order.
            Use a Measurement to include column metadata. When replacing
            ``g``, its existing unit is retained so numeric corrections keep
            their original scale.

        Returns
        -------
        None
            The readings are updated in place after the dependent models
            have evaluated successfully.

        Raises
        ------
        ValueError
            If the column is an active correction or the result, the values
            are masked or do not fit the table, a model rejects the input
            or the observations have incompatible gravity units.
        TypeError
            If the supplied value lacks a shared physical unit.
        """
        if column == "g_result" or column in self._corrections:
            raise ValueError(f"Cannot overwrite {column} as a model input")

        unit = self.units.get("g") if column == "g" else None
        with self._correction_edit() as edited:
            edited._store_quantity(column, quantity, unit)
            if "g" in edited.data:
                edited._recalculate({column})

    def _store_quantity(self, column, quantity, unit=None):
        from gmeterpy.models import Measurement

        metadata = {}
        if isinstance(quantity, Measurement):
            metadata = quantity.metadata
            quantity = quantity.quantity
        if not isinstance(quantity, u.Quantity):
            raise TypeError("Supply a physical quantity from the shared unit registry")
        if np.ma.is_masked(quantity.magnitude):
            raise ValueError(f"Masked values in {column}")
        if unit is None:
            unit = quantity.units
        self._data[column] = magnitude_in(quantity, unit)
        self.units[column] = unit
        self._column_meta[column] = copy.deepcopy(metadata)

    def mask(self, column, minv, maxv):
        cc = self._data[column]
        c = (cc <= minv) & (cc >= maxv)
        self._data = self._data.mask(c)
        return self

    def filter(self, minv, maxv, column="g_result", groupby=None):
        cc = self._data[column]
        c = (cc >= minv) & (cc <= maxv)
        self._data = self._data[c]
        return self

    def split(self, *args, **kwargs):
        """Group rows without reinterpreting their stored correction columns.

        Parameters
        ----------
        *args, **kwargs
            Grouping arguments passed to `pandas.DataFrame.groupby`.

        Returns
        -------
        list of Readings
            Independent groups in pandas group order, each retaining the
            active correction definitions, units and source metadata.
            Grouping does not evaluate any model.
        """
        # Reconstructing a reader can reopen a file or reactivate a column
        # deliberately retained by del_correction(drop=False).
        return [
            copy.deepcopy(self, {id(self._data): group.copy()})
            for _, group in self._data.groupby(*args, **kwargs)
        ]

    def truncate(self, by=None, before=0, after=0):
        data = self._data.reset_index()
        # Keep the setup key as an observation column on every pandas version.
        parts = [
            group.iloc[before : len(group) - after] for _, group in data.groupby(by)
        ]
        data = pd.concat(parts, ignore_index=True) if parts else data.iloc[:0]
        self._data = data.set_index("time")

        self._proc["truncate_before"] = before
        self._proc["truncate_after"] = after

        return self

    @contextmanager
    def _correction_edit(self):
        """Publish the values and their definitions together after a successful edit."""
        edited = copy.copy(self)
        # Staging replaces whole columns, never mutating shared arrays in place.
        edited._data = self._data.copy(deep=False)
        edited._corrections = self._corrections.copy()
        edited.units = self.units.copy()
        edited._column_meta = self._column_meta.copy()

        yield edited

        self._data = edited._data
        self._corrections = edited._corrections
        self.units = edited.units
        self._column_meta = edited._column_meta

    def set_correction(self, name, value=0.0, **kwargs):
        """Add or replace one signed correction to the observed gravity.

        The corrected value in ``g_result`` is the original ``g`` plus each
        active correction once. A positive correction increases gravity.
        Reusing a name replaces its previous contribution. Models that use
        the changed column are evaluated again in dependency order.

        Parameters
        ----------
        name : str
            Output column, for example ``"c_tide"``. The observation and
            result columns ``g`` and ``g_result`` are reserved.
        value : scalar, array_like, Quantity, Measurement, pandas.Series, str or callable, optional
            A constant (default zero), one value per observation, a column
            name or a model returning numeric values, a quantity or a Series.
            A Series with unique sample times is interpolated at the
            observation epochs. Repeated sample times must match the
            observation index exactly. Positional vectors are assigned
            in the current row order and follow their observations through
            sorting and selection, including at repeated epochs.

            Numbers have the same unit as ``g``. Quantities are converted to
            the unit registered for ``g``, falling back to microgals when
            that unit is unspecified. Supply a ``gmeterpy.models.Measurement``
            directly or return one from a model to record provenance.
            Retrieve it with ``metadata(name)``.
        **kwargs
            Keyword arguments for a callable. A string naming a column
            supplies its quantity. The string ``"time"`` supplies the current
            UTC epochs as a ``thegeodesy.referencing.Epoch`` vector. Other values are passed
            literally, including scalar station coordinates with units.
            Bind row-dependent inputs by column name so that they follow
            the readings through reordering or filtering. Literal model
            arguments remain fixed when the model is refreshed.

        Returns
        -------
        None
            Updates the readings in place. A failure leaves the previous
            correction definitions, values and metadata intact.

        Raises
        ------
        KeyError
            If an input column or its required unit is missing.
        ValueError
            If the output name is reserved, a quantity is masked, the
            shape is incompatible with the observations, a time series
            has ambiguous samples, the model dependencies form a cycle
            or the quantity has incompatible gravity units.

        Examples
        --------
        Replace a correction while keeping the original observations.

        >>> import pandas as pd
        >>> from thegeodesy import u
        >>> from gmeterpy.survey import Readings
        >>> index = pd.date_range("2020-01-01", periods=2, freq="min")
        >>> rows = Readings(pd.DataFrame({"g": [10., 20.]}, index=index))
        >>> rows.set_correction("c_bias", 2.0)
        >>> rows.set_correction("c_bias", [-10, 30] * u.nm / u.s**2)
        >>> rows.data.g_result.round(6).tolist()
        [9.0, 23.0]

        Bind a time-dependent model to the UTC observation index.

        >>> def drift(time):
        ...     return (time - time[0]).seconds / 60 * u.uGal
        >>> rows.set_correction("c_drift", drift, time="time")
        >>> rows.data.g_result.round(6).tolist()
        [9.0, 24.0]
        """
        with self._correction_edit() as edited:
            if callable(value):
                edited._corrections[name] = (value, copy.deepcopy(kwargs))
            else:
                edited._corrections[name] = copy.deepcopy((value, kwargs))
            edited._recalculate({name})

    def del_correction(self, name, drop=True):
        """Remove a correction from the sum and optionally delete its values.

        Parameters
        ----------
        name : str
            Active correction to remove.
        drop : bool, optional
            Delete the column, unit and metadata by default. Set to False
            to retain the last values for comparison or as a model input.

        Returns
        -------
        None
            Rebuilds ``g_result`` from ``g`` and the remaining signed terms.

        Raises
        ------
        KeyError
            If the name is not registered.
        ValueError
            If deleting the column would remove a required input of
            another correction.
        """
        with self._correction_edit() as edited:
            del edited._corrections[name]
            if drop:
                if any(name in edited._inputs(key) for key in edited.corrections):
                    raise ValueError(f"Another correction depends on {name}")

                del edited.data[name]
                edited.units.pop(name, None)
                edited._column_meta.pop(name, None)

            edited._sum_corrections()

    def refresh_corrections(self, *names):
        """Re-evaluate selected models and rebuild corrected gravity.

        Use this after editing input columns directly or updating an
        external data source. Calling `set_correction` or `add_quantity_column`
        already refreshes affected models. A precomputed vector stays
        attached to its rows and is never replayed by position.

        Parameters
        ----------
        *names : str
            Active correction names. With no names, refresh all corrections.
            Models that read a refreshed column are also updated.

        Returns
        -------
        None
            The readings change only if the complete update succeeds.

        Raises
        ------
        KeyError
            If a selected name or required input is missing.
        ValueError
            If a model returns an incompatible shape or dependencies
            form a cycle.
        """
        for name in names:
            if name not in self._corrections:
                raise KeyError(name)

        with self._correction_edit() as edited:
            edited._recalculate(set(names or self._corrections))

    def _inputs(self, name):
        """Return the column names read by a correction, excluding stored values."""
        source, kwargs = self._corrections[name]
        if isinstance(source, str) and source != name:
            return {source}
        if callable(source):
            return {arg for arg in kwargs.values() if isinstance(arg, str)}
        return set()

    def _recalculate(self, changed):
        inputs = {name: self._inputs(name) for name in self._corrections}
        for name, columns in inputs.items():
            if name in ("g", "g_result"):
                raise ValueError(f"Cannot replace {name} with a correction")
            if "g_result" in columns:
                raise ValueError("Using g_result as an input creates a cycle")

        dependencies = {
            name: columns.intersection(self._corrections)
            for name, columns in inputs.items()
        }
        for name in TopologicalSorter(dependencies).static_order():
            if name in changed or inputs[name] & changed:
                self._update_correction(name)
                changed.add(name)

        self._sum_corrections()

    def _argument(self, value):
        if isinstance(value, str):
            if value == "time":
                return self.time
            if value in self._data.columns:
                return self.quantity(value)
        return copy.deepcopy(value)

    def _evaluate_model(self, name, source, kwargs):
        """Evaluate a model on the staged rows before storing its gravity term."""
        return source(**{key: self._argument(arg) for key, arg in kwargs.items()})

    def _update_correction(self, name):
        from gmeterpy.models import Measurement

        source, kwargs = self._corrections[name]
        value = source
        if callable(source):
            value = self._evaluate_model(name, source, kwargs)
            if isinstance(value, str) or value is None:
                raise TypeError("A correction model must return numeric values")
        elif isinstance(value, str):
            value = (
                self.measurement(value)
                if value in self.units
                else self._data[value].to_numpy()
            )

        sampled = False
        if isinstance(value, pd.Series):
            if isinstance(value.index, pd.DatetimeIndex):
                if value.index.is_unique:
                    sampled = True
                    value = self.interpolate_from_ts(value)
                elif not value.index.equals(self.index):
                    raise ValueError(
                        "Repeated sample epochs must match the observation rows"
                    )
            value = value.to_numpy()

        numeric = value.quantity if isinstance(value, Measurement) else value
        values = numeric.magnitude if isinstance(numeric, u.Quantity) else numeric
        if np.ndim(values) > 0 and np.shape(values) != (len(self._data),):
            raise ValueError(f"Expected one {name} value per observation")
        if np.ma.is_masked(values):
            raise ValueError(f"Masked values in {name}")

        if isinstance(numeric, u.Quantity):
            unit = self.units.get("g", u.uGal)
            self._store_quantity(name, value, unit)
        else:
            self._data[name] = value
            self._column_meta.pop(name, None)
            self.units.pop(name, None)
            if "g" in self.units:
                self.units[name] = self.units["g"]

        # Only a time series has its own coordinates for re-interpolation.
        # Store positional values once, using the same mechanism as file columns.
        if (
            not callable(source)
            and not isinstance(source, str)
            and not sampled
            and np.ndim(values)
        ):
            self._corrections[name] = (name, {})

    def _sum_corrections(self):
        # Keep the summation order independent of the model evaluation order.
        total = self._data["g"].copy()
        for name in self._corrections:
            total = total + self._data[name]
        self._data["g_result"] = total
        if "g" in self.units:
            self.units["g_result"] = self.units["g"]

    def _update_g_result(self):
        self.refresh_corrections()

    def interpolate_from_ts(self, ts):
        idx = pd.Series(index=self._data.index, dtype=np.float64)
        x = pd.concat([ts, idx])
        val = (
            x.groupby([x.index])
            .first()
            .sort_index()
            .interpolate(method="time")[idx.index]
        )
        return pd.Series(val)

    def merge(self, to_merge):
        data = self._data.reset_index(drop=False)
        data = pd.merge(data, to_merge, left_index=True, right_index=True, how="left")
        self._data = data.set_index("time").sort_index()
        return self

    def to_file(self, fname, before=None, after=None, **kwargs):
        # TODO: New method __str__
        if after is None:
            after = []
        if before is None:
            before = []
        columns = before
        columns.extend(["date", "time", "g"])
        columns.extend(self.corrections.keys())
        columns.extend(["g_result"])
        columns.extend(after)
        data = self.data.copy()
        data["date"] = data.index.date
        data["time"] = data.index.time
        data = data.sort_index().reset_index(drop=True)
        data = data.drop("jd", axis=1)
        columns.extend(data.drop(columns, axis=1).columns)
        # pd.options.display.float_format = '{:.3f}'.format
        # data['g_result'] = data.g_result.map('{:.4f}'.format)
        # data['line'] = data.line.astype(str)
        data = data.to_string(index=False, columns=columns)
        with open(fname, "w") as f:
            f.write(data + "\n")
