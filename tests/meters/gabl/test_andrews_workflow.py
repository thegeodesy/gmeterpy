"""Compare the GABL occupation command with the in-memory reduction."""

import json
from datetime import datetime, timedelta
from hashlib import sha256

import numpy as np
import pandas as pd
import pytest

from gmeterpy.cli import gabl
from gmeterpy.meters.freefall import FreeFallDrop
from gmeterpy.meters.gabl import GABLProject, process_project


@pytest.mark.parametrize(
    "options",
    [
        {"andrews_sessions": True},
        {"sigma": 2.8},
        {"mean_by": "seance"},
        {"reject_by": "azimuth"},
    ],
)
def test_incompatible_reductions_before_loading(tmp_path, options):
    with pytest.raises(ValueError, match=r"andrews_sessions|Andrews"):
        process_project(tmp_path, andrews_occupation=True, **options)


def test_invalid_mode_before_loading(tmp_path):
    with pytest.raises(ValueError, match="andrews_occupation"):
        process_project(tmp_path, andrews_occupation="false")


def test_command_precedence_and_conflicts(tmp_path):
    config = tmp_path / "gabl.ini"
    config.write_text("[ProjectParams]\nandrews-occupation = yes\n")
    args = [str(tmp_path), "-c", str(config)]
    assert gabl._parse_args(args)[1].andrews_occupation
    with pytest.raises(SystemExit, match="2"):
        gabl.main([*args, "--andrews-sessions"])
    with pytest.raises(SystemExit, match="2"):
        gabl.main([*args, "--plot-residuals"])

    _, override = gabl._parse_args(
        [*args, "--no-andrews-occupation", "--andrews-sessions"]
    )
    assert not override.andrews_occupation
    assert override.andrews_sessions


def _load(path, **kwargs):
    """Supply deterministic raw trajectories in metres and seconds."""
    rng = np.random.default_rng(703)
    t = np.linspace(0.0, 0.2, 81)
    drops = []
    for session, azimuth in enumerate("nswen"):
        for i in range(12):
            gravity = 9.81 + (session * 10 + (1000 if i == 11 else i)) * 1e-8
            distance = 0.4 * t + 0.5 * gravity * t**2 + rng.normal(0, 1e-10, t.size)
            meta = dict(
                time=datetime(2025, 1, 1) + timedelta(seconds=12 * session + i),
                station="Synthetic",
                seance=f"S{session}",
                azimuth=azimuth,
                series=1,
                nn=i + 1,
                accepted=True,
                meter_height=0.9,
                lat=48,
                lon=15,
                height=250,
                xp=0.0,
                yp=0.0,
                pres=750.0,
                temp=20.0,
                vac=0.001,
                aero_coeff=5.0,
                **kwargs["add_to_meta"],
            )
            drops.append(FreeFallDrop(t, distance, meta=meta))
    return GABLProject(drops)


def test_occupation_command_reports(tmp_path, monkeypatch):
    monkeypatch.setattr(GABLProject, "load", staticmethod(_load))
    tide = tmp_path / "tide.dat"
    tide.write_text("20250101 000000 120 100 20\n20250101 000100 138 112 26\n")
    options = dict(tide=tide, prolet_ocean="embedded")
    project = process_project(tmp_path, **options)
    result = process_project(tmp_path, **options, andrews_occupation=True)
    pd.testing.assert_frame_equal(
        result.final, project.andrews_occupation().final, check_exact=True
    )

    gabl.main(
        [
            str(tmp_path),
            "--tide",
            str(tide),
            "--prolet-ocean",
            "embedded",
            "--andrews-occupation",
        ]
    )

    report = json.loads(
        (tmp_path / "andrews_occupation_ocean_loading.json").read_text()
    )
    assert report["body_tide"]["ocean_loading"] == "embedded"
    assert report["drop_count"] == 60
    tables = dict(
        sessions=result.summary,
        drops=result.drops,
        azimuths=result.azimuths,
        directions=result.directions,
        final=result.final,
    )
    assert {"known_std", "missing", "stderr", "reference_height_m"} <= set(result.final)
    assert {"occupation_weight", "sensitivity"} <= set(result.drops)
    assert "occupation_weight" in result.summary
    assert not (tmp_path / "final.txt").exists()
    assert not (tmp_path / "andrews_sessions.csv").exists()
    for key, table in tables.items():
        path = tmp_path / f"andrews_occupation_{key}.csv"
        assert (
            report["reports_sha256"][path.name] == sha256(path.read_bytes()).hexdigest()
        )
        expected = table.reset_index() if table.index.name is not None else table
        # Parse each binary64 value directly to check lossless CSV round trips.
        converters = {name: float for name in expected.select_dtypes("float")}
        actual = pd.read_csv(path, converters=converters)
        if "time" in expected:
            actual["time"] = pd.to_datetime(actual.time)
        pd.testing.assert_frame_equal(
            actual, expected, check_exact=True, check_dtype=False
        )
