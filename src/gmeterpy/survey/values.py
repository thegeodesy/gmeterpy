"""Tabulated station gravity and directed differences."""

from copy import deepcopy

import numpy as np
import pandas as pd


class GravityValues:
    """Absolute station gravity in the units of the supplied table."""

    def __init__(self, data=None, meta=None):
        self._data = data
        self._meta = meta

    @property
    def data(self):
        return self._data

    @property
    def meta(self):
        return self._meta

    @classmethod
    def from_file(cls, fname, **kwargs):
        df = pd.read_csv(fname, **kwargs)
        return GravityValues(df)

    def to_file(self, fname, **kwargs):
        with open(fname, "w") as f:
            kwargs.setdefault("float_format", "{:.4f}".format)
            f.write(self.__str__(**kwargs) + "\n")

    def __str__(self, **kwargs):
        return self.data.to_string(**kwargs)

    def stations(self):
        return self.data.name.unique()

    def agmeters(self):
        if hasattr(self.data, "meter_sn"):
            return self.data.meter_sn.unique()
        else:
            return np.array([])


class Ties:
    """End-minus-start differences oriented in ascending station order.

    The historical text format stores marginal standard deviations in
    the same units as the differences. It carries no cross-covariance.
    """

    def __init__(self, df=None):

        self.print_cols = [
            "from",
            "to",
            "date",
            "meter_sn",
            "operator",
            "delta_g",
            "stdev",
        ]

        if df is not None:
            self._data = df.copy()
        else:
            self._data = pd.DataFrame(columns=self.print_cols)

        # sort from and to
        from_to = self._data[["from", "to"]].values
        data = self._data[(from_to != np.sort(from_to))[:, 0]]

        self._data.drop(data.index, inplace=True)
        data = data.rename(index=str, columns={"from": "to", "to": "from"})
        data["delta_g"] = -data.delta_g
        self._data = pd.concat([self._data, data], sort=True)[
            self.print_cols
        ].sort_values(["from", "to"])

    def copy(self):
        return deepcopy(self)

    @property
    def data(self):
        return self._data

    @classmethod
    def from_file(cls, fname):
        df = pd.read_csv(fname, sep=r"\s+", parse_dates=[2])
        return cls(df=df)

    def to_file(self, fname="ties.txt"):
        with open(fname, "w") as f:
            f.write(self.__str__() + "\n")

    @classmethod
    def load_from_path(cls, path, pattern="ties*txt"):
        """Collect exported ties from matching files in a directory tree.

        Parameters
        ----------
        path : path-like
            Directory to search recursively.
        pattern : str, optional
            Filename pattern, default ``ties*txt``.

        Returns
        -------
        Ties
            Ordered differences in the supplied units. Repeated pairs
            remain separate. No matches give an empty table.

        Raises
        ------
        OSError, ValueError
            For unreadable files or malformed records.
        """
        import fnmatch
        import os

        frames = []
        for root, _, files in os.walk(path):
            for f in files:
                if fnmatch.fnmatch(f, pattern):
                    tie = cls.from_file(os.path.join(root, f))
                    frames.append(tie.data)

        return cls(pd.concat(frames, ignore_index=True)) if frames else cls()

    def __str__(self):
        return self._data.reset_index()[self.print_cols].to_string(
            index=False, float_format="{:.4f}".format
        )

    def stations(self):
        return np.unique(np.append(self.data["from"].values, self.data["to"].values))

    def rgmeters(self):
        return self.data.meter_sn.unique()
