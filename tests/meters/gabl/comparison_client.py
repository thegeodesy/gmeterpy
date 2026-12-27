"""Use only independently saved visits in a new interpreter."""

import json
import sys
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
from astropy.utils import data, iers
from replay_client import forbidden, offline

from gmeterpy.analysis import AbsoluteOccupation, Occupations
from gmeterpy.meters.freefall import FreeFallDrop
from gmeterpy.meters.gabl import GABLProject, parser


def run(paths):
    sys.addaudithook(offline)
    data.conf.allow_internet = False
    iers.conf.auto_download = False
    pairs = [("A", "B"), ("A", "C"), ("B", "C")]

    with ExitStack() as session:
        for obj, method in (
            (GABLProject, "load"),
            (parser, "read_binary_drop"),
            (parser, "read_seanceini"),
            (GABLProject, "proc_drops"),
            (GABLProject, "_evaluate_model"),
            (FreeFallDrop, "fit"),
        ):
            session.enter_context(patch.object(obj, method, forbidden))

        with (
            patch.object(GABLProject, "estimate", forbidden),
            patch.object(GABLProject, "reprocess", forbidden),
        ):
            visits = Occupations.from_files({p.name: p for p in paths})
            result = visits.differences(pairs)
            for a, b in pairs:
                sources = visits.source_table(a, b).set_index("source")
                assert sources.loc["reference", "cancels"]

        original = visits["B"].revision
        assert original.replay().matches
        key = original.estimate().drop_ids[0]
        trial = original.revise_screening(reject=key, reason="Check first drop")
        revised = visits.with_revision("B", trial)
        assert revised["A"] is visits["A"] and revised["C"] is visits["C"]
        assert visits["B"].revision is original and trial.parent is original

        delta = revised.changes_from(visits, pairs)
        shift = revised["B"].gravity - visits["B"].gravity
        dx = shift.nominal.magnitude
        std = shift.uncertainty.std.magnitude
        assert dx != 0 and std > 0
        np.testing.assert_array_equal(delta.nominal.magnitude, [dx, 0, -dx])
        np.testing.assert_array_equal(delta.uncertainty.std.magnitude, [std, 0, std])

        path = paths[0].with_suffix(".trial")
        revised["B"].save(path)
        loaded = AbsoluteOccupation.load(path).revision
        assert loaded.history == trial.history
        back = loaded.revise_screening(reinstate=key, reason="End test")
        restored = revised.with_revision("B", back).changes_from(visits)
        np.testing.assert_array_equal(restored.nominal.magnitude, 0)
        np.testing.assert_array_equal(restored.uncertainty.std.magnitude, 0)

    return {
        "order": list(visits),
        "gravity": result.gravity.nominal.magnitude.tolist(),
        "covariance": result.covariance().magnitude.tolist(),
        "changes": delta.nominal.magnitude.tolist(),
        "change_covariance": delta.covariance(delta).magnitude.tolist(),
    }


if __name__ == "__main__":
    print(json.dumps(run(list(map(Path, sys.argv[1:])))))
