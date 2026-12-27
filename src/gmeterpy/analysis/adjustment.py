#!/usr/bin/env python

import numpy as np
from scipy.stats import chi2


class AdjustmentResults:
    def __init__(self, model, results):

        self.model = model
        self.res = results

        self._s0 = np.sqrt(self.res.scale)

    @property
    def number_of_observations(self):
        return self.res.nobs

    @property
    def number_of_unknowns(self):
        return self.res.df_model

    @property
    def degrees_of_freedom(self):
        return self.res.df_resid

    @property
    def params(self):
        return self.res.params

    def _params_contains(self, *args, **kwargs):
        return self.params.index.str.contains(*args, **kwargs)

    def _params_startswith(self, *args, **kwargs):
        return self.params.index.str.startswith(*args, **kwargs)

    def _params_endswith(self, *args, **kwargs):
        return self.params.index.str.endswith(*args, **kwargs)

    def has_params(self, name):
        return np.any(self._params_contains(name))

    @property
    def sigma(self):
        return self.res.bse

    @property
    def s0(self):
        return self._s0

    def chi2(self, alpha=0.95, scale=1.0):
        """Compare the fitted variance of unit weight with its reference value.

        Parameters
        ----------
        alpha : float, optional
            Central confidence level between 0 and 1. The default of 0.95
            leaves 2.5 percent in each tail.
        scale : float, optional
            Positive a priori standard deviation of unit weight, in the
            same units as `s0`. The default is 1.

        Returns
        -------
        chisq : float
            Residual degrees of freedom times the squared ratio of the
            fitted to the a priori standard deviation. The reference
            chi-square distribution assumes normally distributed errors
            and correctly specified relative weights.
        lower, upper : float
            Dimensionless critical values for the residual degrees of
            freedom. A statistic outside this interval rejects the
            reference variance at the chosen confidence level.

        Examples
        --------
        >>> import numpy as np
        >>> import statsmodels.api as sm
        >>> from gmeterpy.analysis import AdjustmentResults
        >>> model = sm.OLS([1., 2., 3.], np.ones((3, 1)))
        >>> result = AdjustmentResults(model, model.fit())
        >>> statistic, lower, upper = result.chi2()
        >>> bool(lower < statistic < upper)
        True
        """
        dof = self.degrees_of_freedom
        lower, upper = chi2.interval(alpha, df=dof)
        chisq = self.s0**2 / scale**2 * dof

        return chisq, lower, upper

    def qqplot(self, ax=None, **kwargs):
        """Q-Q plot of the residuals."""
        from statsmodels.graphics.gofplots import qqplot

        if ax is None:
            import matplotlib.pylab as plt

            _fig, ax = plt.subplots(figsize=(4, 3))

        qqplot(self.res.resid, fit=True, line="s", ax=ax, **kwargs)
        ax.set_title("Normal Q-Q plot")
        return ax
