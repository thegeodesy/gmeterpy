"""Reproduce empirical scenarios and review a visit in a fresh interpreter."""

import json
import sys
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
from astropy.utils import data, iers
from replay_client import forbidden, offline

from gmeterpy.analysis import Occupations
from gmeterpy.meters.freefall import FreeFallDrop
from gmeterpy.meters.gabl import GABLProject, parser, series_repeatability


def assess(visits):
    study = series_repeatability(visits)
    drop_only = both = visits
    for label, visit in visits.items():
        rev = visit.revision
        drop_only = drop_only.with_revision(
            label, rev.with_repeatability(study.drops[label], reason="Drop noise")
        )
        both = both.with_revision(
            label, rev.with_repeatability(study, reason="Two components")
        )
    return drop_only, both


def run(paths):
    sys.addaudithook(offline)
    data.conf.allow_internet = False
    iers.conf.auto_download = False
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
            saved = Occupations.from_files({p.name: p for p in paths})
            original = saved.consistency()
            for visit in saved.values():
                effects = visit.revision.diagnostics().session_effects()
                assert effects.trend_status == "estimated"

        physical = saved
        for label, visit in saved.items():
            physical = physical.with_revision(label, visit.revision.parent)
        drop_only, both = assess(physical)
        shared = both.changes_from(saved)
        np.testing.assert_array_equal(shared.nominal.magnitude, 0)
        np.testing.assert_array_equal(shared.uncertainty.std.magnitude, 0)
        assert original.chi_square == both.consistency().chi_square
        assert (
            saved.source_table("A", "C").set_index("source").loc["reference", "cancels"]
        )

        # Re-estimate the pooled scale on the changed physical selection.
        b = physical["B"].revision
        key = b.estimate().drop_ids[0]
        revised = physical.with_revision(
            "B", b.revise_screening(reject=key, reason="Check first drop")
        )
        _, trial = assess(revised)
        delta = trial.changes_from(saved, [("A", "B"), ("A", "C"), ("B", "C")])
        assert delta.nominal.magnitude[0] != 0 and delta.nominal.magnitude[1] == 0
        assert delta.nominal.magnitude[0] == -delta.nominal.magnitude[2]
        assert trial["B"].revision.replay().matches

        return [v.consistency().chi_square for v in (physical, drop_only, both, trial)]


if __name__ == "__main__":
    print(json.dumps(run(list(map(Path, sys.argv[1:])))))
