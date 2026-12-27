"""Replay two related recipes in reverse order with one fresh source basis."""

import json
import sys
from pathlib import Path

from thegeodesy import u

from gmeterpy.analysis import LoopRevision
from gmeterpy.meters.scintrex import ScintrexCG5, ScintrexCG6

meter = ScintrexCG5 if sys.argv[1] == "5" else ScintrexCG6
raw = meter("readings.dat", use_drift=False).native.observations(
    loop="west", utc_offset=0 * u.h, uncertainty=0.002 * u.mGal
)
after = LoopRevision.replay(raw, Path("after").read_text(encoding="utf8"))
before = LoopRevision.replay(raw, Path("before").read_text(encoding="utf8"))
change = after.compare(before)
print(
    json.dumps(
        dict(
            delta=change.gravity.nominal.magnitude.tolist(),
            cov=change.covariance().magnitude.tolist(),
            records=[r.reason for r in after.history],
            layout=[a.reason for a in after.fit.observations.assignments],
            decisions=after.fit.observations.table.decisions.iloc[0],
        )
    )
)
