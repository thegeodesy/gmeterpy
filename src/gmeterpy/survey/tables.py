"""Relative reading tables for the Scintrex text workflow."""

from copy import copy

import numpy as np
import pandas as pd
from scipy.cluster.vq import kmeans, vq, whiten

from .readings import Readings


class RelativeReadings(Readings):
    """Mutable readings with consecutive setup numbers for the text workflow.

    Use ``from_file`` to read a table from ``scx2``. The instrument readers
    also expose the original acquisition through their ``native`` property.
    """

    def __init__(self, *args, **kwargs):

        auto_sid = kwargs.pop("auto_sid", False)
        self.auto_setup_id = kwargs.pop("auto_setup_id", False)
        nos = kwargs.pop("number_of_stations", None)

        super().__init__(*args, **kwargs)

        if auto_sid and nos is not None:
            self.auto_sid(nos)

        self.setup_id()

        # TODO: auto_loop
        if "loop" not in self._data.columns:
            self._data["loop"] = 1

    def stations(self):
        return self.data.name.unique()

    def rgmeters(self):
        return self.data.meter_sn.unique()

    def auto_sid(self, number_of_stations):
        """Replace working station codes with legacy gravity cluster labels.

        Parameters
        ----------
        number_of_stations : int
            Number of gravity groups requested from SciPy k-means.

        Returns
        -------
        RelativeReadings
            This object, with updated ``sid`` and consecutive setups.
            The first set of codes remains in ``sid_original``. For
            reproducible suggestions before changing any assignments use
            ``RelativeObservations.cluster`` on a native import.
        """
        whitened = whiten(np.asarray(self.data["g_result"]))
        codebook, _ = kmeans(whitened, number_of_stations, iter=100)
        code, _ = vq(whitened, np.sort(codebook[::-1]))
        if "sid_original" not in self._data and "sid" in self._data:
            self._data["sid_original"] = self._data["sid"]
            self._saved_codes = True
        self._data["sid"] = code
        self.setup_id()

        return self

    def setup_id(self):
        # TODO: by loop
        idx = np.concatenate(
            (
                [0],
                np.where(self.data["sid"][:-1].values != self.data["sid"][1:].values)[0]
                + 1,
                [len(self.data)],
            )
        )

        rng = [(a, b) for a, b in zip(idx, idx[1:], strict=False)]
        setup = []
        for i in range(len(rng)):
            l, r = rng[i]
            app = np.ones(r - l) * i
            setup = np.append(setup, app)

        self._data["setup"] = setup.astype("int") + 1

        return self

    def auto_loop(self):
        raise NotImplementedError

    @classmethod
    def from_file(self, fname, **kwargs):
        """Read a legacy whitespace table written by ``scx2``.

        Parameters
        ----------
        fname : path-like or file-like
            Converted readings with separate date and time columns.
        **kwargs
            Accepted for compatibility. The table supplies the active
            correction columns.

        Returns
        -------
        RelativeReadings
            Working readings indexed by the exported clock labels.
            The legacy format does not specify time scale or units.

        Raises
        ------
        KeyError, ValueError
            For missing columns or invalid clock labels.
        """
        df = pd.read_csv(fname, sep=r"\s+")
        df.index = pd.to_datetime(
            df.pop("date") + " " + df.pop("time"), format="%Y-%m-%d %H:%M:%S"
        )
        df.index.name = "time"

        return RelativeReadings(data=df)

    def to_file(self, *args, **kwargs):
        kwargs["before"] = ["sid", "meter_sn"]
        kwargs["after"] = ["stdev"]
        # The historical text format carries only the active assignment.
        export = self
        if getattr(self, "_saved_codes", False):
            export = copy(self)
            export._data = self.data.drop(columns="sid_original", errors="ignore")
        Readings.to_file(export, *args, **kwargs)

    def get_repeated_mask(self):
        # TODO: return not only mask, but RelativeReadings
        # TODO: by loop
        data = self._data.copy()
        rep = data.groupby("name").setup.unique().apply(len) > 1
        rep = rep.reset_index()
        rep.columns = ["name", "in_repeated"]
        data = data.reset_index().merge(rep).set_index("time").sort_index()
        mask = data.in_repeated.values
        return mask
