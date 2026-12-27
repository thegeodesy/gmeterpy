"""Reopen two revision files in a process with no live acquisition or sources."""

import json
import sys
from contextlib import ExitStack
from unittest.mock import patch

from astropy.utils import data, iers
from thegeodesy import u
from thegeodesy.metrology import Quantity, SourceRegistry

from gmeterpy.meters.freefall import FreeFallDrop
from gmeterpy.meters.gabl import GABLProject, GABLRevision, PressureSeries, parser


def offline(event, args):
    if event in {"socket.connect", "socket.getaddrinfo"}:
        raise AssertionError(f"Unexpected network access: {event}")


def forbidden(*args, **kwargs):
    raise AssertionError("Unexpected provider, file access or reduction")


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
            (FreeFallDrop, "fit"),
        ):
            session.enter_context(patch.object(obj, method, forbidden))

        with patch.object(GABLProject, "_evaluate_model", forbidden):
            with (
                patch.object(GABLProject, "estimate", forbidden),
                patch.object(GABLProject, "reprocess", forbidden),
                patch.object(PressureSeries, "_align", forbidden),
            ):
                sources = SourceRegistry()
                revisions = [GABLRevision.load(path, sources=sources) for path in paths]
                old, new = sorted(revisions, key=lambda r: len(r.history))
                assert new.parent.parent.record == old.record
                saved = new.estimate().compare(old.estimate())

            baseline, trial = old.replay(), new.replay()
            assert baseline.matches, baseline.differences
            assert trial.matches, trial.differences
            delta = trial.estimate.compare(baseline.estimate)
            assert delta.drop_changes.equals(saved.drop_changes)
            assert delta.uncertainty_budget.table().equals(
                saved.uncertainty_budget.table()
            )

        back = new.revise_screening(reinstate=new.record.removed, reason="End test")
        assert back.gravity == old.gravity
        assert (
            back.estimate()
            .compare(new.parent.estimate())
            .uncertainty_budget.std.magnitude
            == 0
        )
        pressure = back.estimate().pressure + Quantity(0 * u.mmHg, uncertainty=0.2)
        child = back.revise_pressure(pressure, reason="Additional common error")
        assert child.gravity == back.gravity
        assert child.parent is back and back.parent is new
        change = child.estimate().compare(back.estimate())

    return {
        "history": [str(record.id) for record in new.history],
        "gravity": [
            float(r.gravity.nominal.magnitude)
            for r in (delta.before, delta.after, delta)
        ],
        "budgets": [
            r.uncertainty_budget.table().to_json(double_precision=15)
            for r in (delta.before, delta.after, delta)
        ],
        "cross": float(delta.after.gravity.covariance(delta.before.gravity).magnitude),
        "std": float(delta.uncertainty_budget.std.magnitude),
        "pressure_std": float(change.uncertainty_budget.std.magnitude),
    }


if __name__ == "__main__":
    print(json.dumps(run(sys.argv[1:])))
