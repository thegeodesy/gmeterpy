"""Small fitted occupations for tests of scientific revisions."""

from datetime import datetime, timedelta

import numpy as np
import pytest

from gmeterpy.meters.freefall import FreeFallDrop
from gmeterpy.meters.gabl import GABLProject


@pytest.fixture
def fitted_project():
    """Two sessions with repeated UTC epochs, a prior exclusion and two outliers."""
    rng = np.random.default_rng(139)
    drops = []
    t = np.linspace(0, 0.2, 81)
    for i in range(24):
        session, k = divmod(i, 12)
        # Velocity in m/s and acceleration in m/s², both downwards.
        gravity = 9.81 + (1000 if k == 11 else k) * 1e-8
        distance = 0.4 * t + 0.5 * gravity * t**2 + rng.normal(0, 1e-10, len(t))
        meta = dict(
            time=datetime(2025, 1, 1) + timedelta(seconds=i // 2),
            station="A",
            seance=("first", "second")[session],
            azimuth="n",
            series=1,
            nn=k + 1,
            accepted=i != 0,
            meter_height=0.9 + 0.1 * session,
            lat=48,
            lon=15,
            height=250,
            xp=0.0,
            yp=0.0,
            pres=750.0,
            baro_factor=0.3,
            temp=20.0,
            vac=0.001,
            aero_coeff=5.0,
        )
        drops.append(FreeFallDrop(t, distance, meta=meta))

    project = GABLProject(drops)
    project.proc_drops(progress=False, light_sampling="est")
    return project.reprocess()


@pytest.fixture
def layered_revision():
    return _layered_revision(1)


def _layered_revision(day, zero=None):
    """Four sessions across midnight with repeated bearings and series IDs."""
    from thegeodesy import u
    from thegeodesy.metrology import Quantity

    from gmeterpy.meters.gabl import UncertaintyInputs
    from gmeterpy.models import VerticalGravityProfile

    rng = np.random.default_rng(430 + day)
    start = datetime(2025, 1, day, 23, 50)
    t = np.linspace(0, 0.2, 81)
    drops = []
    for session, bearing in enumerate("nsns"):
        for series in range(3):
            for i in range(4 + series):
                g = 9.81 + (day - 1 + session + series * 2 + i) * 1e-7
                z = 0.4 * t + 0.5 * g * t**2 + rng.normal(0, 1e-10, len(t))
                meta = dict(
                    time=start
                    + timedelta(seconds=1200 * session + 150 * series + 10 * i),
                    station="A",
                    seance=f"S{session}",
                    azimuth=bearing,
                    series=series,
                    nn=i + 1,
                    meter_height=1.0,
                    accepted=i != 1,
                    lat=48,
                    lon=15,
                    height=250,
                    xp=0.0,
                    yp=0.0,
                    pres=750.0,
                    baro_factor=0.3,
                    temp=20.0,
                    vac=0.001,
                    aero_coeff=5,
                )
                drops.append(FreeFallDrop(t, z, meta=meta))

    project = GABLProject(drops)
    project.proc_drops(progress=False, light_sampling="est")
    profile = VerticalGravityProfile(
        [0, -300], station="A", height_datum="mark", height_range=(0.0, 1.4)
    )
    reduced = project.reprocess().transfer(
        height=1.3 * u.m, profile=profile, height_datum="mark"
    )
    inputs = UncertaintyInputs(
        laser_scale=1,
        clock_scale=1,
        barometer=0 * u.mmHg,
        baro_factor=0 * u.uGal / u.mmHg,
        setup_errors=0 * u.m,
        profile_errors=[0] * u.uGal,
        corrections={
            "c_polar": Quantity(0 * u.uGal, uncertainty=2, name="zero")
            if zero is None
            else zero,
            "c_vac": 0 * u.uGal,
        },
    )
    return reduced.snapshot(inputs)


@pytest.fixture
def layered_visits(layered_revision):
    """A collection at a declared height, with a complete synthetic budget."""
    from gmeterpy.analysis import AbsoluteOccupation, Occupations

    visit = AbsoluteOccupation.from_gabl(
        layered_revision,
        point="bolt",
        instrument="G1",
        tide_system="zero-tide",
        correction_basis="test",
    )
    return Occupations({"A": visit})


@pytest.fixture
def repeated_campaign():
    """Three independent visits with a single explicitly shared reference."""
    from thegeodesy import u
    from thegeodesy.metrology import Quantity

    from gmeterpy.analysis import AbsoluteOccupation, Occupations

    zero = Quantity(0 * u.uGal, uncertainty=2, name="reference")
    return Occupations(
        {
            name: AbsoluteOccupation.from_gabl(
                _layered_revision(day, zero),
                point="bolt",
                instrument="G1",
                tide_system="zero-tide",
                correction_basis="test",
            )
            for day, name in enumerate("ABC", 1)
        }
    )
