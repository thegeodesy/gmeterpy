"""Correction choices must be local to one gravimeter data set."""

import pandas as pd
import pytest
from astropy import units as u

from gmeterpy.core.readings import Readings
from gmeterpy.meters.gabl.core import GABLProject
from gmeterpy.meters.gphone import gphone
from gmeterpy.meters.scintrex import ScintrexCG5, ScintrexCG6


def test_readings_own_their_input_table_units_and_definitions():
    frame = pd.DataFrame({"g": [10.0]}, index=pd.to_datetime(["2020-01-01"]))
    units = {"g": u.uGal}

    def bias(offset):
        return offset

    terms = {"c_bias": (bias, {"offset": 2.0})}
    first = Readings(frame, units=units, corrections=terms)
    second = Readings(frame, units=units, corrections=terms)

    first.corrections["c_bias"][1]["offset"] = 3.0
    first.add_quantity_column("pressure", [900] * u.hPa)
    first.set_correction("c_extra", 1.0)

    assert list(frame.columns) == ["g"]
    assert first.data is not second.data
    assert second.corrections == terms == {"c_bias": (bias, {"offset": 2.0})}
    assert units == {"g": u.uGal}
    assert "pressure" not in second.units
    assert second.data.g_result.item() == 12.0


def test_gabl_projects_own_their_default_corrections():
    first = GABLProject()
    first.corrections["c_polar"][1]["lat"] = "geocentric_latitude"
    first.units["height"] = u.cm
    first.corrections.pop("c_atm")

    second = GABLProject()

    assert second.corrections["c_polar"][1]["lat"] == "lat"
    assert second.units["height"] == u.m
    assert "c_atm" in second.corrections
    assert GABLProject(corrections={}).corrections == {}


def test_gphone_replacement_does_not_change_next_file(monkeypatch):
    index = pd.to_datetime(["2020-01-01"])
    raw = pd.DataFrame([range(1, 19)], columns=gphone._GPHONE_TSF_COLUMNS, index=index)
    monkeypatch.setattr(gphone, "read_tsf", lambda *args, **kwargs: raw.copy())

    first = gphone.gPhone("a.tsf")
    first.set_correction("c_tide", 0)
    second = gphone.gPhone("b.tsf")

    assert first.data.g_result.item() == 105
    assert second.data.g_result.item() == 108
    assert second.data.c_tide.item() == 3
    assert "c_drift" not in second.corrections


@pytest.mark.parametrize(
    ("meter", "sample", "base"),
    [
        (
            ScintrexCG5,
            "/ Drift: 0.5\n/ DriftTime Start: 00:00:00\n"
            "/ DriftDate Start: 2020-01-01\n/ Tide Correction: YES\n"
            "1 101 20 100 0.1 0 0 25 2 60 0 00:00:00 0 0 2020-01-02\n",
            98.5,
        ),
        (
            ScintrexCG6,
            "/ Drift Rate: 0.5\n/ Drift Zero Time: 2020-01-01\n"
            "101 2020-01-02 00:00:00 100 1 0.1 0.01 90 0 0 25 "
            "2 3 4 0 60 1 45 12 100 45 12 100 all\n",
            97.0,
        ),
    ],
)
def test_scintrex_tide_and_drift_choices_are_independent(tmp_path, meter, sample, base):
    path = tmp_path / "survey.txt"
    path.write_text(sample, encoding="ascii")
    defaults = meter._default_corrections.copy()

    for drift, tide in [(True, True), (False, True), (True, False), (False, False)]:
        readings = meter(path, use_drift=drift, use_tide=tide)

        assert ("c_drift" in readings.corrections) == drift
        assert ("c_tide" in readings.corrections) == tide
        assert readings.data.g_result.item() == base + 2 * tide - 0.5 * drift
        assert meter._default_corrections == defaults

    custom = {"c_tide": ("c_tide", {})}
    meter(path, corrections=custom, use_tide=False)
    assert custom == {"c_tide": ("c_tide", {})}
