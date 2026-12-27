#!/usr/bin/env python

from numbers import Integral

import numpy as np
import statsmodels.api as sm
from thegeodesy import u

from gmeterpy.meters.freefall._robust import fit_robust
from gmeterpy.meters.freefall.effective_height import (
    free_fall_effective_measurement_height,
)

DROP_MODELS = ("OLS", "RLM")


class FreeFallDrop:
    def __init__(self, time, distance, **kwargs):
        self._time = time
        self._distance = distance
        self._meta = kwargs.pop("meta", None)

    @classmethod
    def from_random(cls):
        pass

    @property
    def time(self):
        """Return time intervals."""
        return self._time

    @property
    def distance(self):
        """Return distance intervals."""
        return self._distance

    def _sample_bounds(self, before, after):
        """Return the start and exclusive stop in the original trajectory."""
        for name, count in (("before", before), ("after", after)):
            if isinstance(count, bool) or not isinstance(count, Integral) or count < 0:
                raise ValueError(f"{name} must be a nonnegative integer sample count")
        return int(before), len(self.time) - int(after)

    def _check_fit(self, model, before=0, after=0):
        """Validate the model and window without modifying the drop."""
        if model not in DROP_MODELS:
            raise ValueError(
                f"Unknown drop model {model!r}. Choose one of {DROP_MODELS}."
            )

        start, stop = self._sample_bounds(before, after)
        if stop - start < 4:
            raise ValueError(
                f"A drop fit requires at least 4 samples. Cannot discard "
                f"{before} initial and {after} final samples from {len(self.time)}."
            )

    def truncate(self, before=0, after=0):
        """Trim paired time and distance samples in place.

        Parameters
        ----------
        before, after : int, optional
            Nonnegative numbers of samples to discard from the start
            and end of the current trajectory. Both default to zero.

        Returns
        -------
        FreeFallDrop
            This drop with the retained times in seconds and distances
            in metres. The first retained crossing takes the original
            starting time (zero for GABL). Distances keep their original
            reference and the recorded observation epoch is unchanged.

        Raises
        ------
        ValueError
            If either count is invalid or no samples would remain.
            A subsequent `fit` requires at least four samples.

        Examples
        --------
        >>> import numpy as np
        >>> from gmeterpy.meters.freefall import FreeFallDrop
        >>> drop = FreeFallDrop(np.array([0., .5, .75, 1.]), np.arange(4.))
        >>> drop.truncate(before=2).time.tolist()
        [0.0, 0.25]
        >>> drop.distance.tolist()
        [2.0, 3.0]
        """
        start, stop = self._sample_bounds(before, after)
        if start >= stop:
            raise ValueError("Truncation must retain at least one sample")

        # Crossing times are unequally spaced. Measure the offset on the
        # original trajectory before removing the leading samples.
        offset = self.time[start] - self.time[0]
        self._time = self.time[start:stop] - offset
        self._distance = self.distance[start:stop]

        return self

    def fit(self, model="OLS", gradient=0.0, **kwargs):
        """Fit downward position, velocity and gravity to a free-fall trajectory.

        Parameters
        ----------
        model : {"OLS", "RLM"}, optional
            Ordinary least squares (default) or robust linear regression.
            Model names are case-sensitive.
        gradient : float, optional
            Change in downward gravity per metre downwards, in s⁻².
            The default zero fits constant acceleration.
        **kwargs
            Options for the statsmodels OLS constructor. For RLM, ``M``
            selects the statsmodels robust norm and defaults to Andrews'
            wave with tuning constant 1.339.

        Returns
        -------
        FreeFallDropResults
            The fit and its input drop. The ``results`` dictionary gives
            position ``z0`` (m), velocity ``v0`` (m/s), gravity ``g0`` and
            standard error ``err`` (µGal), ``drop_duration`` (s) and
            effective distance ``h1`` (m). Position and velocity refer
            to time zero. For RLM, ``stats_results.fit_history`` records
            the iteration count, the number of damped updates (``damped``)
            and the maximum proposed displacement in residual scale
            units at each iteration (``relative_step``).

        Raises
        ------
        ValueError
            If the model is unsupported or fewer than four samples remain.
            Three coefficients are fitted, leaving at least one residual
            degree of freedom for the standard error. Robust fitting also
            requires finite samples, valid weights, independent weighted
            columns and a resolvable residual scale for nonexact fits.
        RuntimeError
            If the robust fit does not converge within 500 iterations.

        Notes
        -----
        Use paired elapsed times in seconds and downward distances in
        metres. The design matrix includes terms up to first order in
        the constant vertical gradient. The time samples must allow
        independent estimation of all three coefficients.

        RLM starts at ordinary least squares and updates weights using
        the normal-consistent median absolute residual about zero.
        A reversing update takes a half step. Convergence requires the
        largest position change in the full proposed update to be at
        most 1e-8 times the current residual scale. Exact trajectories
        within roundoff have zero fitted scatter. The reported RLM error
        uses statsmodels' H1 covariance. Neither fit includes a light-time
        correction or the uncertainty of the supplied gradient.

        Examples
        --------
        >>> import numpy as np
        >>> from gmeterpy.meters.freefall import FreeFallDrop
        >>> t = np.linspace(0, 0.2, 11)
        >>> drop = FreeFallDrop(t, 0.45 * t + 0.5 * 9.81 * t**2)
        >>> round(drop.fit().results["g0"])
        981000000
        >>> noise = 1e-9 * np.array([0, -1, 3, -5, -2, 2, 4])
        >>> t = np.linspace(0, 0.2, len(noise))
        >>> robust = FreeFallDrop(t, 0.45*t + 9.81*t**2/2 + noise).fit(model="RLM")
        >>> round(robust.results["g0"])
        981000117
        """
        self._check_fit(model)

        time = self.time
        time_sq = time**2

        # derivatives
        z0 = 1 + 0.5 * gradient * time_sq
        v0 = time * (1 + 1 / 6 * gradient * time_sq)
        g0 = 0.5 * time_sq * (1 + 1 / 12 * gradient * time_sq)

        # design matrix
        X = np.column_stack((v0, g0, z0))

        if model == "OLS":
            res = sm.OLS(self.distance, X, **kwargs).fit()
        else:
            M = kwargs.pop("M", sm.robust.norms.AndrewWave())
            res = fit_robust(self.distance, X, M)

        return FreeFallDropResults(self, res)


class FreeFallDropResults:
    def __init__(self, model, stats_results):

        self._model = model
        self._stats_results = stats_results

        self._results = {}

        self._results["g0"] = stats_results.params[1] * 1e8
        self._results["err"] = stats_results.bse[1] * 1e8
        self._results["v0"] = stats_results.params[0]
        self._results["z0"] = stats_results.params[2]
        self._results["drop_duration"] = self._model.time[-1]

        h_eff = free_fall_effective_measurement_height(
            self.results["v0"] * u.m / u.s, self.results["drop_duration"] * u.s
        )
        # effective height - legacy
        self._results["h1"] = float(h_eff.m_as(u.m))

    @property
    def results(self):
        return self._results

    @property
    def model(self):
        return self._model

    @property
    def stats_results(self):
        return self._stats_results

    def plot_residuals(self, ax=None):
        """Plot the distance residuals of one free fall against elapsed time.

        Each residual is the observed minus the fitted downward distance,
        in nanometres. A positive value means the reflector was farther
        down than predicted. Times are the seconds used in the fit. For
        a trimmed GABL drop, zero is the first retained crossing.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            Axes on which to add the residual curve. By default, create
            a new figure with one set of axes.

        Returns
        -------
        matplotlib.axes.Axes
            The axes containing the curve. The caller controls display,
            saving and closing the figure.

        Raises
        ------
        ValueError
            If the number of crossing times no longer matches the fit.

        Notes
        -----
        Uses the stored OLS or RLM residuals without refitting or applying
        weights. Crossings with zero robust weight remain visible. Samples
        omitted by OLS with ``missing="drop"`` appear as gaps. Plotting a
        screened-out drop does not change its acceptance status.

        Examples
        --------
        >>> import numpy as np
        >>> from matplotlib.figure import Figure
        >>> from gmeterpy.meters.freefall import FreeFallDrop
        >>> t = np.linspace(0, 0.2, 7)
        >>> noise = 1e-9 * np.array([0, -1, 3, -5, -2, 2, 4])
        >>> fit = FreeFallDrop(t, 0.45*t + 9.81*t**2/2 + noise).fit()
        >>> ax = fit.plot_residuals(ax=Figure().subplots())
        >>> len(ax.lines[0].get_ydata())
        7
        """
        time = self.model.time
        residuals_nm = np.asarray(self.stats_results.resid) * 1e9
        missing = getattr(self.stats_results.model.data, "missing_row_idx", ())
        if len(time) != len(residuals_nm) + len(missing):
            raise ValueError("The drop times no longer match the fitted crossings")

        # OLS can omit rows while the input trajectory keeps all crossings.
        if len(missing):
            retained = np.ones(len(time), dtype=bool)
            retained[missing] = False
            aligned = np.full(len(time), np.nan)
            aligned[retained] = residuals_nm
            residuals_nm = aligned

        if ax is None:
            from matplotlib import pyplot as plt

            _, ax = plt.subplots()

        ax.plot(time, residuals_nm, linewidth=1)
        ax.set(xlabel="Elapsed time (s)", ylabel="Distance residual (nm)")
        return ax
