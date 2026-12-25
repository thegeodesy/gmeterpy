#!/usr/bin/env python

import numpy as np
import pandas as pd
from tqdm import tqdm

import gmeterpy.units as u
from gmeterpy.analysis import sigma_clip_mask
from gmeterpy.core.readings import Readings
from gmeterpy.corrections import atmospheric_pressure_correction
from gmeterpy.meters.freefall.fsol import finite_speed_of_light_correction
from gmeterpy.meters.gabl import processing
from gmeterpy.meters.gabl.parser import load_from_path
from gmeterpy.models.polar_motion import polar_motion_correction
from gmeterpy.plotting.absolute import plot_residuals

_formatters = {
    "doy": "{:.0f}".format,
    "year": "{:.0f}".format,
    "time": "{:%H:%M:%S}".format,
    "temp": "{:.1f}".format,
    "h_eff": "{:.3f}".format,
    "v0": "{:.3f}".format,
    "xp": "{:.4f}".format,
    "yp": "{:.4f}".format,
    "drops": "{:.0f}".format,
    "series": "{:.0f}".format,
    "set": "{:.0f}".format,
    "accepted": "{:.0f}".format,
    "rejected": "{:.0f}".format,
    "date": "{:%d.%m.%Y}".format,
}

_units = {
    "g": u.uGal,
    "g_result": u.uGal,
    "err": u.uGal,
    "v0": u.m / u.s,
    "z0": u.m,
    "drop_duration": u.s,
    "meter_height": u.m,
    "aero_coeff": u.uGal / (u.cds.mmHg * 10e-6),
    "vac": u.cds.mmHg * 10e-6,
    "xp": u.arcsec,
    "yp": u.arcsec,
    "lat": u.deg,
    "lon": u.deg,
    "height": u.m,
    "pres": u.cds.mmHg,
    "temp": u.deg_C,
    "baro_factor": u.uGal / u.cds.mmHg,
    "wavelength": u.m,
}

_corrections = {
    "c_polar": (
        polar_motion_correction,
        {"xp": "xp", "yp": "yp", "lat": "lat", "lon": "lon"},
    ),
    "c_vac": (lambda x, y: x * y, {"x": "aero_coeff", "y": "vac"}),
    "c_atm": (
        atmospheric_pressure_correction,
        {"height": "height", "pressure": "pres", "barometric_factor": "baro_factor"},
    ),
    "c_dop": (
        finite_speed_of_light_correction,
        {"gravity": "g", "initial_velocity": "v0", "drop_duration": "drop_duration"},
    ),
}


# Preserve the original helper imports from gmeterpy.meters.gabl.core.
t_statistics = processing.t_statistics
mean_time = processing.mean_time
group_wmean = processing.group_wmean


class GABLProject(Readings):
    def __init__(self, drops=None, *args, **kwargs):

        if drops is None:
            drops = []
        if "units" not in kwargs:
            kwargs["units"] = _units

        # Raw drops need the instrument models when fitted. For an existing
        # table, let Readings retain its supplied or inferred corrections.
        if not args and kwargs.get("data") is None:
            kwargs.setdefault("corrections", _corrections)

        super().__init__(*args, **kwargs)

        self._drops = drops
        self._set = None

        self._path = None

    @classmethod
    def load(cls, path, **kwargs):
        return GABLProject(load_from_path(path, **kwargs))

    def get_drops(self, azimuth=None, seance=None, series=None, accepted=True):
        data = self._drops.copy()
        if azimuth is not None:
            data = list(filter(lambda x: x._model._meta["azimuth"] == azimuth, data))
        if seance is not None:
            data = list(filter(lambda x: x._model._meta["seance"] == seance, data))
        if series is not None:
            data = list(filter(lambda x: x._model._meta["series"] == series, data))
        if accepted:
            data = list(filter(lambda x: x._model._meta["accepted"], data))
        return data

    def proc_drops(self, before=0, after=0, **kwargs):
        data = []
        for nn, drop in tqdm(enumerate(self._drops), total=len(self._drops)):
            drop.truncate(before, after)
            drop = drop.fit(**kwargs)
            # data = data.append(pd.Series({**drop.results, **drop._model._meta}),
            #                   ignore_index=True)
            # data = pd.concat([data, pd.Series({**drop.results, **drop._model._meta})],
            #                   axis=1)
            data.append(pd.Series({**drop.results, **drop._model._meta}))
            self._drops[nn] = drop

        data = pd.DataFrame(data)
        data["accepted"] = data["accepted"].astype(bool)
        if (
            np.any(
                [
                    data.lat.unique().size,
                    data.lon.unique().size,
                    data.height.unique().size,
                ]
            )
            > 1
        ):
            raise ValueError("Station coordinates are not the same for drops")
        data["jd"] = data.set_index("time").index.to_julian_date()
        data.rename(columns={"g0": "g"}, inplace=True)
        self._data = data.sort_values(["time"]).set_index("time")
        self._update_g_result()
        self.h_eff()

        self._data["time"] = self._data.index
        self._data["doy"] = self._data.index.dayofyear
        self._data["year"] = self._data.index.year
        self._data["series"] = self._data["series"].astype(int)
        self._data["nn"] = self._data["nn"].astype(int)

    def filter(self, by=None, sigma=3.0):
        # filter drops in series by sigma-rule
        if by is None:
            by = ["azimuth", "seance", "series"]
        _data = pd.DataFrame()
        data = self._data.copy()
        data["time"] = data.index
        for _, group in data.reset_index(drop=True).groupby(by):
            group = group.copy()
            # Prior rejections contribute to the limits but stay rejected.
            within_limits = sigma_clip_mask(group.g_result.values, sigma=sigma)
            group.loc[~within_limits, "accepted"] = False
            _data = pd.concat([_data, group], ignore_index=True)
        self._data = _data.set_index("time", drop=False).sort_index()

        accepted = self._data["accepted"].values
        rejected_idx = np.where(~accepted)[0]
        for idx, drop in enumerate(self._drops):
            if idx in rejected_idx:
                drop._model._meta["accepted"] = False
            else:
                drop._model._meta["accepted"] = True

        return self

    def mean(self, by=None, corrections=True):
        corrs = self.corrections if corrections else ()
        self._set = GABLSet(processing.aggregate_drops(self._data, by, corrs))
        return self

    def get_residuals(self, by=None):
        if by is None:
            by = ["azimuth", "seance", "series"]
        out = []
        for idx, _group in self._data.groupby(by):
            drops = self.get_drops(*idx)
            residuals = []
            for drop in drops:
                residuals.append(drop.stats_results.resid.tolist())
            out.append((idx, residuals))
        return out

    def plot_residuals(self, by=None):
        if by is None:
            by = ["azimuth", "seance", "series"]
        plots = []
        for name, residuals in self.get_residuals(by=by):
            resid_mean = np.mean(np.array(residuals).T, axis=1) * 10e9
            fig = plot_residuals(resid_mean).figure
            fig_name = "_".join(str(x) for x in name)
            plots.append((fig_name, fig))
        return plots

    def h_eff(self, by=None):
        if by is None:
            by = ["seance", "series"]
        data = pd.DataFrame()
        for _, group in self._data.reset_index(drop=False).groupby(by):
            group = group.copy()
            h0 = 0.5 * group.v0.mean() ** 2 / (group.g.mean() * 10**-8)
            h_eff = group.meter_height.mean() - h0 - group.h1.mean()
            group["h0"] = h0
            group["h_eff"] = h_eff
            data = pd.concat([data, group], ignore_index=True)
        self._data = data.set_index("time")

    def report(self):
        data = self._data.copy().reset_index(drop=True)
        corrs = sorted(self.corrections.keys())

        cols = [
            "seance",
            "azimuth",
            "series",
            "nn",
            "time",
            "doy",
            "year",
            "g",
            "err",
            *corrs,
            "g_result",
            "xp",
            "yp",
            "pres",
            "temp",
            "h_eff",
            "v0",
            "accepted",
        ]

        pd.options.display.float_format = "{:.2f}".format
        with open("drops.txt", "w") as f:
            f.write(
                data[cols]
                .sort_values("time")
                .set_index(["azimuth", "seance", "series", "nn"])
                .to_string(formatters=_formatters, sparsify=False)
            )

        with open("set.txt", "w") as f:
            f.write(self._set._data.to_string(formatters=_formatters))

        if self._set._seances is not None:
            cols = [
                "date",
                "time",
                "g_result",
                "err",
                "stdev",
                "xp",
                "yp",
                "pres",
                "temp",
                "h_eff",
                "v0",
                "set",
                "accepted",
                "rejected",
            ]

            with open("seances.txt", "w") as f:
                f.write(
                    self._set._seances[cols]
                    .sort_values("time")
                    .to_string(formatters=_formatters)
                )

        cols = [
            "azimuth",
            "date",
            "time",
            "g_result",
            "err",
            "stdev",
            "xp",
            "yp",
            "pres",
            "temp",
            "h_eff",
            "v0",
            "set",
            "accepted",
            "rejected",
        ]

        with open("azimuths.txt", "w") as f:
            f.write(
                self._set._azimuths[cols]
                .sort_values("time")
                .set_index("azimuth")
                .to_string(formatters=_formatters)
            )
            f.write("\n\n")
            cols.remove("stdev")
            f.write(
                self._set._directions[cols]
                .sort_values("time")
                .set_index("azimuth")
                .to_string(formatters=_formatters)
            )
            f.write("\n\n")
            if len(self._set._directions) > 1:
                t_exp, pval, t_crit, _dof, passed = self._set._t_test
                f.write("Welch's t-test\n")
                f.write(f"t = {t_exp:.3f}, p-value = {pval:.3f}\n")
                f.write(f"t_critical = {t_crit:.3f}, alpha = {0.05}\n")
                if not passed:
                    f.write("NOT Passed! (p-value < alpha and |t| > t_critical)\n")
                    f.write("The mean values are significantly different!")
                else:
                    f.write("Passed! (p-value > alpha and |t| < t_critical)")
                f.write("\n\n")
            f.write(self._set._final[cols[1:]].to_string(formatters=_formatters))

        with open("final.txt", "w") as f:
            f.write(self._set._final[cols[1:]].to_string(formatters=_formatters))


class GABLSet:
    def __init__(self, data):
        # self._date = datetime.datetime.utcnow()
        self._data = data
        self._seances = None
        self._azimuths = None
        self._directions = None
        self._t_test = None
        self._final = None

    def proc(self):
        result = processing.process_occupation(self._data)
        self._seances = result.seances
        self._azimuths = result.azimuths
        self._directions = result.directions
        self._t_test = result.t_test
        self._final = result.final
