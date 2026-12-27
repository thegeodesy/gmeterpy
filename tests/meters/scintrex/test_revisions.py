"""Paired changes, signed uncertainty and replay of a confirmed traverse."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from thegeodesy import u

from gmeterpy.analysis import LoopRevision
from gmeterpy.meters.scintrex import ScintrexCG5
from gmeterpy.models import VerticalGravityProfile


def test_shared_reading_errors_and_restored_decision(traverse):
    observations = traverse("ABBA", noise=[0, 0, 2, 0])
    base = LoopRevision.start(observations, reason="All four", drift="none")
    trial = base.revise(reason="Test final reading", reject=observations.ids[-1])
    delta = trial.compare(base)

    assert trial.parent is base
    assert trial.history == (base, trial)
    assert delta.removed == (observations.ids[-1],)
    assert delta.added == ()
    assert delta.drift_rate is None
    assert delta.pairs == (("A", "B"),)
    # Change = half the difference of two A readings. Both B
    # readings cancel, giving variance 2 instead of 4 + 6.
    assert_allclose(delta.gravity.nominal.magnitude, [3], rtol=0, atol=2e-9)
    assert_allclose(delta.covariance().magnitude, [[2]], rtol=1e-13)
    assert_allclose(delta.table.std_ugal, np.sqrt(2), rtol=1e-13)
    assert_allclose(base.compare(trial).table.change_ugal, [-3], rtol=0, atol=2e-9)

    back = trial.revise(reason="Reinstate", accept=observations.ids[-1])
    assert_array_equal(back.compare(base).covariance().magnitude, [[0.0]])
    assert_array_equal(back.compare(base).gravity.nominal.magnitude, [0.0])
    assert back.compare(trial).added == delta.removed
    assert base.fit.observations.table.decisions.tolist() == [()] * 4


def test_windows_use_immutable_sample_numbers_and_respect_existing_flags(traverse):
    obs = traverse("AAABBBAAA")
    base = LoopRevision.start(
        obs.reject(obs.ids[4], reason="tilt"), reason="setup", drift="linear"
    )
    early = base.window(1, 2, reason="early")
    late = base.window(2, 3, reason="late")
    change = late.compare(early)
    assert change.added == obs.ids[2::3]
    assert change.removed == obs.ids[::3]
    assert obs.ids[4] not in late.fit.observations.accepted
    assert change.drift_rate.uncertainty.std.magnitude > 0
    assert late.fit.observations.origin == base.fit.observations.origin
    alternative = base.revise(
        reason="equal trial", weighting="equal", reference="B", drift="none"
    )
    assert alternative.fit.drift_rate is None
    assert alternative.fit.reference == "B"
    assert len(alternative.compare(base).table) == 1
    with pytest.raises(ValueError, match="inclusive"):
        base.window(0, 2, reason="invalid")
    with pytest.raises(ValueError, match="same reading"):
        base.revise(reason="contradiction", reject=obs.ids[0], accept=obs.ids[0])
    with pytest.raises(ValueError, match="complete"):
        LoopRevision.start(obs.take(obs.ids[:-1]), reason="fragment", drift="none")
    with pytest.raises(ValueError, match="same readings"):
        base.compare(
            LoopRevision.start(
                traverse("AAABBBAAA"), reason="independent", drift="linear"
            )
        )


def test_two_recipe_files_in_a_fresh_interpreter(export_file, tmp_path):
    rows = [
        (p, i, 100 + int(p) * 0.01 + 0.001 * i + 0.003 * (i % 2))
        for i, p in enumerate("111222111")
    ]
    meter = export_file(rows, use_drift=False)
    raw = meter.native.observations(
        loop="west", utc_offset=0 * u.h, uncertainty=0.002 * u.mGal
    )
    first = raw.assign(reason="codes")
    names = {
        i: ("A" if p == "1" else "B")
        for i, p in zip(raw.ids, raw.table.sid, strict=True)
    }
    reviewed = first.assign(names, reason="survey log").reject(
        raw.ids[0], reason="settling"
    )
    reviewed = reviewed.accept(raw.ids[0], reason="checked").reject(
        raw.ids[4], reason="tilt"
    )
    profile = {
        p: VerticalGravityProfile(
            (0.0, -300.0), station=p, height_datum="floor", height_range=(0.0, 1.0)
        )
        for p in "AB"
    }
    base = LoopRevision.start(
        reviewed,
        reason="all",
        drift="linear",
        heights={1: 20 * u.cm, 2: 0.25 * u.m, 3: 0.23 * u.m},
        height_datum="floor",
        profiles=profile,
        height=0.3 * u.m,
    )
    before = base.window(1, 2, reason="early")
    after = base.window(2, 3, reason="late")
    expected = after.compare(before)
    for name, revision in (("before", before), ("after", after)):
        (tmp_path / name).write_text(revision.recipe(), encoding="utf8")

    client = Path(__file__).with_name("replay_client.py")
    model = "5" if isinstance(meter, ScintrexCG5) else "6"
    out = subprocess.run(
        [sys.executable, str(client), model],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=True,
    )
    result = json.loads(out.stdout)
    assert_allclose(
        result["delta"], expected.gravity.nominal.magnitude, rtol=0, atol=2e-9
    )
    assert_allclose(result["cov"], expected.covariance().magnitude, rtol=0, atol=1e-12)
    assert result["records"] == ["all", "late"]
    assert result["layout"] == ["codes", "survey log"]
    assert result["decisions"] == [
        [False, "settling"],
        [True, "checked"],
        [False, "late"],
    ]


def test_replay_verifies_the_original_inputs_and_layout(export_file):
    native = export_file(
        [("A", 0, 1), ("B", 1, 2), ("A", 2, 1)], use_drift=False
    ).native

    def prepare(**kw):
        return native.observations(
            **(dict(loop="L", utc_offset=0 * u.h, uncertainty=1 * u.uGal) | kw)
        )

    inputs = prepare()
    confirmed = inputs.assign(reason="codes")
    root = LoopRevision.start(confirmed, reason="first", drift="none")
    text = root.recipe()

    for change in [
        dict(utc_offset=1 * u.h),
        dict(first=2),
        dict(loop="M"),
        dict(uncertainty=None),
        dict(uncertainty=2 * u.uGal),
    ]:
        with pytest.raises(ValueError, match="inputs"):
            LoopRevision.replay(prepare(**change), text)
    with pytest.raises(ValueError, match="unreviewed"):
        LoopRevision.replay(confirmed, text)
    for key, value in (("format", "future"), ("steps", []), ("unexpected", "field")):
        with pytest.raises(ValueError):
            LoopRevision.replay(inputs, json.dumps(json.loads(text) | {key: value}))
    payload = json.loads(text)
    payload["stations"][0]["layout"][0][-1] = 42
    with pytest.raises(ValueError, match="layout"):
        LoopRevision.replay(inputs, json.dumps(payload))
    reordered = LoopRevision.replay(inputs.take(reversed(inputs.ids)), text)
    assert reordered.recipe() == text
    assert_array_equal(reordered.compare(root).covariance().magnitude, [[0.0]])


def test_unknown_errors_cancel_after_replaying_explicit_edits(export_file):
    native = export_file(
        [("A", 0, 1), ("B", 1, 2), ("A", 2, 1)], use_drift=False
    ).native
    raw = native.observations(loop="L", utc_offset=0 * u.h)
    base = LoopRevision.start(
        raw.assign(reason="codes"), reason="all", drift="none", weighting="equal"
    )
    trial = base.revise(reject=raw.ids[0], reason="settling")
    back = trial.revise(accept=raw.ids[0], reason="restored")
    replay = LoopRevision.replay(raw.take(reversed(raw.ids)), back.recipe())
    assert replay.parent.compare(base).gravity.uncertainty.missing
    assert_array_equal(replay.compare(base).covariance().magnitude, [[0.0]])
    assert [r.reason for r in replay.history] == ["all", "settling", "restored"]


def test_exact_inputs_still_require_a_common_clock(export_file):
    native = export_file(
        [("A", 0, 1), ("B", 1, 2), ("A", 2, 1)], use_drift=False
    ).native

    def root(hours):
        raw = native.observations(
            loop="L", utc_offset=hours * u.h, uncertainty=0 * u.uGal
        )
        return LoopRevision.start(
            raw.assign(reason="codes"), reason="all", drift="none", weighting="equal"
        )

    with pytest.raises(ValueError, match="same readings"):
        root(0).compare(root(1))
