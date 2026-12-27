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
