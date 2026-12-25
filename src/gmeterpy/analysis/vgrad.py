"""Polynomial fits to vertical gravity observations."""

from string import ascii_lowercase

import numpy as np
import pandas as pd
from statsmodels.api import WLS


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
    observations : pandas.DataFrame
        Each run starts from a nominal zero at its reference height.
        Columns are relative gravity ``g`` in µGal, height ``h`` in metres
        and run identifier ``ci``. Rows sort by run, then decreasing gravity.
    results : statsmodels.regression.linear_model.RegressionResultsWrapper
        Run offsets followed by the coefficients of increasing powers
        of height in metres. Use only the last ``deg`` coefficients to
        predict a gravity difference within the profile.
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

    return df, results


def fit_gravity_differences(data, deg=2, **kwargs):
    """Estimate a vertical profile from directed gravity differences.

    Parameters
    ----------
    data : pandas.DataFrame
        One row per tie with ``level_1``, ``level_2`` and ``delta_g`` equal
        to gravity at the second level minus gravity at the first. Use a
        common height reference and consistent units throughout.
    deg : int, optional
        Highest power of height to fit, from 1 to 26. Default is 2.
    **kwargs
        Passed to statsmodels WLS, including optional weights per tie.

    Returns
    -------
    statsmodels.regression.linear_model.RegressionResultsWrapper
        Coefficients in increasing order, starting with the linear term.
        The constant cancels in the difference. Heights retain their input
        units, so heights in metres and differences in µGal give a linear
        coefficient in µGal/m.
    """

    # endog
    endog = np.asarray(data.delta_g)

    # design_matrix
    exog_1 = np.vander(data.level_1.values, N=deg + 1, increasing=True)[:, 1:]
    exog_2 = np.vander(data.level_2.values, N=deg + 1, increasing=True)[:, 1:]
    exog = exog_2 - exog_1

    # rename unknowns
    poly_cnames = [x for x in ascii_lowercase[:deg]]
    exog = pd.DataFrame(exog, columns=poly_cnames)

    # fit
    results = WLS(endog, exog, **kwargs).fit()

    return results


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
