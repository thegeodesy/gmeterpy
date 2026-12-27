"""Polynomial fits to vertical gravity observations."""

from string import ascii_lowercase
from typing import NamedTuple

import numpy as np
import pandas as pd
from statsmodels.regression.linear_model import WLS, RegressionResultsWrapper


class FloatingGravityFit(NamedTuple):
    """Expanded run observations and their polynomial gravity fit."""

    observations: pd.DataFrame
    results: RegressionResultsWrapper

    @property
    def polynomial(self):
        """Return gravity in µGal as a polynomial in metres with zero intercept."""
        terms = self.results.params.iloc[self.observations.ci.nunique() :]
        return np.poly1d(np.append(terms.to_numpy()[::-1], 0.0), variable="h")

    def plot(self, station="", *, h_ref=0.710, ax=None):
        """Draw the fitted profile and observed runs after removing a linear slope.

        Parameters
        ----------
        station : str, optional
            Station label, empty by default.
        h_ref : float, optional
            Reference height in metres for the standard uncertainty of
            gravity differences. Defaults to 0.710 m.
        ax : matplotlib.axes.Axes, optional
            Destination axes. By default create a separate figure.

        Returns
        -------
        matplotlib.axes.Axes
            Observations without run offsets and a fitted curve in µGal
            against height in metres. Dashed lines show one standard
            uncertainty of the fitted difference from ``h_ref``, treating
            heights as exact. This is the fixed 0–1.4 m display used by
            ``vgfit``. Only interpret predictions within the measured range.

        Notes
        -----
        The removed slope joins the lowest observation to 1 m on the
        fitted curve. If these heights coincide, use its derivative there.
        """
        from ._vgrad_plot import plot_profile

        return plot_profile(self, station, h_ref, ax)


def fit_floating_gravity(data, deg=2, **kwargs):
    """Fit one vertical profile with a separate gravity offset for each run.

    Parameters
    ----------
    data : pandas.DataFrame
        One row per tie. Supply heights ``level_1`` and ``level_2`` in mm,
        ``delta_g`` at the second height minus the first in µGal, and a
        run identifier ``runn``. Each run must have one reference height.
    deg : int, optional
        Highest power of height to fit, from 1 to 26. Default is 2.
    **kwargs
        Passed to statsmodels WLS. Weights, if supplied, must follow the
        expanded, deduplicated and sorted observations returned below.

    Returns
    -------
    FloatingGravityFit
        ``observations`` contains relative gravity ``g`` in µGal, height
        ``h`` in metres and run identifier ``ci``. Each run includes a
        nominal zero at the reference height. Rows sort by run, then
        decreasing gravity. The fitted ``results`` give run offsets
        followed by increasing powers of height in metres.

    Examples
    --------
    >>> from gmeterpy.analysis import fit_floating_gravity
    >>> import pandas as pd
    >>> data = pd.DataFrame({"level_1": [0, 0], "level_2": [500, 1000],
    ...                      "delta_g": [-150., -300.], "runn": [1, 1]})
    >>> fit = fit_floating_gravity(data, deg=1)
    >>> round(float(fit.polynomial(0.5)), 6)
    -150.0
    >>> fit.plot("A").get_ylabel()
    'Height (m)'
    """

    # transform data
    df = pd.DataFrame(
        {
            "g": np.concatenate((np.zeros_like(data.delta_g), data.delta_g)),
            "h": np.concatenate((data["level_1"], data["level_2"])) / 1000,
            "ci": np.tile(data.runn, 2),
        }
    )

    df = df.drop_duplicates(["ci", "h", "g"])
    df = df.sort_values(["ci", "g"], ascending=[True, False])
    df = df.reset_index(drop=True)

    # observations
    endog = np.asarray(df.g)

    # design matrix
    exog_1 = np.vander(df.h.values, N=deg + 1, increasing=True)[:, 1:]
    exog_2 = pd.get_dummies(df.ci.values)
    exog = np.hstack((exog_2, exog_1))

    # rename unknowns
    h_level_1 = data.drop_duplicates(["level_1", "runn"]).level_1
    h0 = [f"h({hi / 1000:,.3f})" for hi in np.asarray(h_level_1)]
    poly_cnames = [x for x in ascii_lowercase[:deg]]
    cnames = np.append(h0, poly_cnames)
    exog = pd.DataFrame(exog, columns=cnames)

    # fit
    results = WLS(endog, exog, **kwargs).fit()

    return FloatingGravityFit(df, results)


def fit_gravity(data, deg=2, **kwargs):
    """Fit relative gravity as a polynomial constrained to zero at height zero.

    Parameters
    ----------
    data : pandas.DataFrame
        One row per observation with height ``level`` and relative gravity
        ``g``. Supply gravity relative to the value at the height origin.
        Both columns retain their input units.
    deg : int, optional
        Highest power of height to fit, from 1 to 26. Default is 2.
    **kwargs
        Passed to statsmodels WLS, including optional observation weights.

    Returns
    -------
    statsmodels.regression.linear_model.RegressionResultsWrapper
        Fitted coefficients in increasing powers of height, starting at
        one. With metres and µGal as inputs, ``params["a"]`` gives the
        gradient at the origin in µGal/m.

    Examples
    --------
    >>> import pandas as pd
    >>> from gmeterpy.analysis import fit_gravity
    >>> rows = pd.DataFrame({"level": [0., 0.5, 1.], "g": [0., -150., -300.]})
    >>> round(float(fit_gravity(rows, deg=1).params["a"]), 2)
    -300.0
    """

    # endog
    endog = np.asarray(data.g)

    # design_matrix
    exog = np.vander(data.level.values, N=deg + 1, increasing=True)[:, 1:]

    # rename unknowns
    poly_cnames = [x for x in ascii_lowercase[:deg]]
    exog = pd.DataFrame(exog, columns=poly_cnames)

    # fit
    results = WLS(endog, exog, **kwargs).fit()

    return results
