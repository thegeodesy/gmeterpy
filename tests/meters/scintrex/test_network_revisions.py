"""Correlated network inputs, retained information and data-only replay."""

import json
from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from thegeodesy import u
from thegeodesy.metrology import Quantity

from gmeterpy.analysis import (
    InstrumentShift,
    NetworkRankError,
    NetworkRevision,
    RelativeGravityModel,
    RelativeTieBlock,
    fit_calibrated_traverse,
)
from gmeterpy.io._units import read_unit
from gmeterpy.meters.scintrex import ScintrexCG5, ScintrexCG6

MODEL = RelativeGravityModel(reference="A", drift="linear", weighting="covariance")


def block(name, pairs, gravity):
    return RelativeTieBlock(
        name=name,
        pairs=pairs,
        gravity=gravity,
        epoch="day",
        state=("external", "1", name),
        height=20 * u.cm,
        height_datum="mark",
        tide_system="zero tide",
        contributors=[f"report/{name}"],
        reference="independent field reduction",
    )


def external():
    return block("direct", [("A", "C")], Quantity([-20] * u.uGal, uncertainty=2))


def adjacent(cross=-2):
    return block(
        "adjacent",
        [("A", "B"), ("B", "C")],
        Quantity([17, -40] * u.uGal, covariance=[[4, cross], [cross, 4]]),
    )


def test_external_correlated_weighting():
    a = adjacent()
    b = external()
    fit = MODEL.adjust(ties=[b, a], epoch="day")
    # Two independent A-C observations have equal variance 4 µGal².
    assert fit.problem.survey is None
    assert fit.problem.points == ("A", "B", "C")
    assert_allclose(fit.gravity.nominal.magnitude, [0, 17.75, -21.5], atol=1e-11)
    assert_allclose(
        fit.ties(a.pairs).covariance().magnitude, [[3.5, -2.5], [-2.5, 3.5]], atol=1e-11
    )
    assert_allclose(fit.table.residual_ugal, [-0.75, -0.75, 1.5])
    assert fit.chi_square == pytest.approx(9 / 8)
    assert fit.dof == 1

    diagonal = MODEL.adjust(ties=[adjacent(0), b], epoch="day")
    assert diagonal.gravity.nominal.magnitude[2] == pytest.approx(-21.0)
    reversed_block = replace(
        a, pairs=[("B", "A"), ("B", "C")], gravity=a.gravity * np.array([-1.0, 1.0])
    )
    switched = MODEL.adjust(ties=[reversed_block, b], epoch="day")
    pairs = [("A", "B"), ("B", "C")]
    assert_allclose(
        switched.ties(pairs).gravity.nominal.m_as(u.uGal),
        fit.ties(pairs).gravity.nominal.m_as(u.uGal),
    )
    assert_allclose(
        switched.ties(pairs).covariance().m_as(u.uGal**2),
        fit.ties(pairs).covariance().m_as(u.uGal**2),
    )


def test_mixed_readings_and_differences(prepared):
    raw = prepared("ABCCBA", [100, 119, 81, 83, 125, 110], error=2 * u.uGal)
    loop = fit_calibrated_traverse(raw, drift="linear")
    ties = RelativeTieBlock.from_loop(loop.ties(), name="loop", epoch="day")
    assert_allclose(ties.table.delta_ugal, [17, -40], rtol=0, atol=1e-9)
    assert_allclose(ties.covariance().magnitude, [[4, -2], [-2, 4]])
    root = NetworkRevision.start(
        [raw], model=MODEL, ties=[external()], epoch="day", reason="readings"
    )
    child = root.revise(reduced=[raw.traverse.key], reason="use ties")
    assert root.fit.problem.rank == 4 and child.fit.problem.rank == 2
    assert_allclose(
        root.fit.gravity.nominal.magnitude, [0, 17.75, -21.5], rtol=0, atol=1e-9
    )
    assert_allclose(child.compare(root).table.change_ugal, 0, atol=1e-9)
    assert_allclose(child.compare(root).covariance().magnitude, 0, atol=1e-24)
    returned = child.revise(reduced=[], reason="restore")
    assert_array_equal(
        returned.fit.parameters.nominal.m_as(u.uGal),
        root.fit.parameters.nominal.m_as(u.uGal),
    )
    assert returned.parent is child and child.parent is root
    # A local datum may be present only in a reduced observation.
    extended = replace(external(), pairs=[("D", "C")])
    d = replace(MODEL, reference="D").adjust([raw], ties=[extended], epoch="day")
    assert d.parameter("gravity", "A").nominal.magnitude == pytest.approx(3)
    for items, blocks in [
        ([raw], [ties]),
        ([raw], [replace(ties, contributors=["renumbered"])]),
        ([], [ties, replace(ties, name="again")]),
    ]:
        with pytest.raises(ValueError, match="Repeated evidence"):
            MODEL.adjust(items, ties=blocks, epoch="day")


def test_shared_zero_cannot_be_reconstructed(prepared):
    a = prepared("ABA", [0, 12, 0])
    b = prepared("BCB", [10, 20, 10], loop="late", start=4)
    root = NetworkRevision.start(
        [a, b], model=replace(MODEL, drift="none"), epoch="day", reason="continuous"
    )
    assert root.fit.gravity.nominal.magnitude[2] == pytest.approx(20)
    for keys in [[a.traverse.key], [a.traverse.key, b.traverse.key]]:
        with pytest.raises(ValueError, match="shared meter zero"):
            root.revise(reduced=keys, reason="trial")
    shift = InstrumentShift(a.traverse.meter, "2020-01-01T01:00Z")
    with pytest.raises(ValueError, match="explicit shift"):
        root.revise(
            reduced=[a.traverse.key],
            model=replace(MODEL, shifts=[shift]),
            reason="trial",
        )


def test_block_inputs_and_consistency():
    a, b = adjacent(), external()
    with pytest.raises(ValueError, match="weighting"):
        replace(MODEL, weighting="equal").adjust(ties=[a], epoch="day")
    with pytest.raises(ValueError, match="distinct named"):
        MODEL.adjust(ties=[a, a], epoch="day")
    with pytest.raises(ValueError, match="Calibration"):
        MODEL.adjust(ties=[a, replace(b, calibration_ids=a.contributors)], epoch="day")
    with pytest.raises(NetworkRankError):
        MODEL.adjust(ties=[a, replace(b, pairs=[("D", "E")])], epoch="day")
    with pytest.raises(ValueError, match="positive definite"):
        MODEL.adjust(ties=[adjacent(-4)], epoch="day")
    for key, value in [
        ("epoch", "yesterday"),
        ("height_datum", "floor"),
        ("height", 1 * u.m),
        ("tide_system", "mean"),
    ]:
        with pytest.raises(ValueError, match="datum"):
            MODEL.adjust(ties=[a, replace(b, **{key: value})], epoch="day")
    for key, value in [
        ("state", "abc"),
        ("contributors", []),
        ("source_rows", [("file", 0)]),
        ("pairs", [("A", "A")]),
        ("pairs", ["AB"]),
        ("gravity", Quantity.exact(2 * u.uGal)),
    ]:
        with pytest.raises(ValueError):
            replace(b, **{key: value})


def test_external_block_replay():
    blocks = [adjacent(), external()]
    root = NetworkRevision.start(
        ties=blocks, epoch="day", reason="external", model=MODEL
    )
    child = root.revise(omit=["direct"], reason="sensitivity")
    restored = NetworkRevision.replay([], child.recipe(), ties=blocks[::-1])
    assert_allclose(restored.fit.gravity.nominal.magnitude, [0, 17, -23])
    assert restored.parent.fit.dof == 1
    assert_allclose(
        restored.compare(root).table.change_ugal, [-0.75, -1.5, -0.75], atol=1e-12
    )
    assert_allclose(
        restored.revise(omit=[], reason="restore").fit.covariance().m_as(u.uGal**2),
        root.fit.covariance().m_as(u.uGal**2),
    )
    with pytest.raises(ValueError, match="inputs"):
        NetworkRevision.replay([], child.recipe(), ties=[adjacent(0), blocks[1]])


def test_independent_replay_and_selection(prepared):
    def original(reverse=False, shared=True):
        factor = Quantity(1.0, uncertainty=0.00001)
        second = factor if shared else Quantity(1.0, uncertainty=0.00001)
        return [
            prepared("AABBA", [0, 1, 13, 14, 3], scale=factor, reverse=reverse),
            prepared(
                "ABBA",
                [10, 20, 20, 9],
                scale=second,
                meter=ScintrexCG6,
                reverse=reverse,
            ),
        ]

    inputs = original()
    root = NetworkRevision.start(inputs, epoch="day", model=MODEL, reason="full")
    first = inputs[0].traverse.readings.ids[0]
    edited = root.revise(reject=first, reason="settling")
    sibling = root.revise(
        model=replace(MODEL, reference="B", drift="none"), reason="zero rate"
    )
    ref = edited.compare(sibling)
    assert ref.table.std_ugal.iloc[0] > 0
    assert (
        edited.fit.problem.traverses[0].traverse.readings.origin
        == inputs[0].traverse.readings.origin
    )
    assert root.fit.problem.traverses[0].traverse.readings.accepted[0] == first
    restored = edited.revise(accept=first, reason="stable")
    assert_array_equal(restored.compare(root).covariance().magnitude, [[0.0]])
    fresh = original(reverse=True)[::-1]
    second = NetworkRevision.replay(fresh, sibling.recipe())
    trial = NetworkRevision.replay(fresh, edited.recipe())
    assert_array_equal(
        trial.compare(second).gravity.nominal.m_as(u.uGal),
        ref.gravity.nominal.m_as(u.uGal),
    )
    assert_array_equal(
        trial.compare(second).covariance().m_as(u.uGal**2),
        ref.covariance().m_as(u.uGal**2),
    )
    assert trial.parent.reason == "full" and trial.reason == "settling"
    with pytest.raises(ValueError, match="shared error"):
        trial.compare(edited)
    with pytest.raises(ValueError, match="shared sources"):
        NetworkRevision.replay(original(shared=False), edited.recipe())
    with pytest.raises(ValueError, match="only once"):
        root.revise(accept=first, reject=first, reason="mistake")
    with pytest.raises(ValueError, match="Unknown"):
        root.revise(reject="absent", reason="mistake")
    bad = json.loads(root.recipe())
    bad["steps"][0]["drift"] = "none"
    bad["steps"][0]["not_a_setting"] = True
    for text in ("{}", json.dumps(bad), '{"format":"wrong"}'):
        with pytest.raises(ValueError):
            NetworkRevision.replay(inputs, text)


def test_common_endpoint_subset_and_effect_order():
    a = Quantity([10] * u.uGal, uncertainty=2, name="field")
    b = Quantity([1] * u.uGal, uncertainty=1, name="external")

    def pair(y):
        return [
            block("ab", [("A", "B")], y),
            block("bc", [("B", "C")], Quantity.exact([7] * u.uGal) + a),
        ]

    root = NetworkRevision.start(
        ties=pair(a + b), epoch="day", model=MODEL, reason="start"
    )
    trial = root.revise(omit=["bc"], reason="remove C")
    replayed = NetworkRevision.replay([], trial.recipe(), ties=pair(b + a))
    assert replayed.compare(root).pairs == (("A", "B"),)
    assert_allclose(replayed.compare(root).covariance().magnitude, 0, atol=1e-24)


def test_reduce_an_independent_state_after_shift(prepared):
    a = prepared("AABBA", [0, 1, 20, 21, 12])
    b = prepared("ABA", [0, 10, 0], state="after", start=7, loop="later")
    jump = InstrumentShift(a.traverse.meter, "2020-01-01T02:00Z")
    root = NetworkRevision.start(
        [a, b], model=replace(MODEL, shifts=[jump]), epoch="day", reason="start"
    )
    trial = root.revise(reduced=[b.traverse.key], reason="independent")
    replayed = NetworkRevision.replay([a, b], trial.recipe())
    assert_allclose(replayed.compare(root).table.change_ugal, 0, atol=1e-9)
    assert_allclose(
        replayed.fit.parameter("shift", jump).nominal.magnitude, 8, atol=1e-9
    )


def test_version_one_recipe_keeps_the_original_unit_tokens():
    # Independent 2 µGal errors give the same signed diagonal basis on
    # every platform. The input digest uses the original v1 spelling.
    adjacent_block = replace(
        adjacent(), gravity=Quantity([17, -40] * u.uGal, uncertainty=2.0)
    )
    saved = (
        '{"epoch":"day","format":"gmeterpy.relative-network/1",'
        '"inputs":"cd3c0f27c35a8f48831fd995ee03139d8d93e210eadde5bd607657d18ac78a41",'
        '"steps":[{"accept":[],"drift":"linear","omit":[],"reason":"external",'
        '"reduced":[],"reference":"A","reject":[],"shifts":[],"weighting":"covariance"}]}'
    )

    replay = NetworkRevision.replay([], saved, ties=[external(), adjacent_block])

    assert json.loads(replay.recipe()) == {
        **json.loads(saved),
        "format": "gmeterpy.relative-network/2",
    }


@pytest.mark.parametrize(
    ("meter", "legacy_digest", "current_digest"),
    [
        (
            ScintrexCG5,
            "0dd314358ce64028cddc03ebb74bf626993a6ad64c1aa46e4c367a3effd373a0",
            "909dcec1a7e0b9e7837c908e331492c6d0dd5521a3b30888ec04b90468a12fb1",
        ),
        (
            ScintrexCG6,
            "3665d9295bdede5fa4df9ef364ea042f804506fa2dd5e7bb1862d7cda4d30e6e",
            "04af40e9b98f38bc49d64038acccd3f0080b1c545524fb48929337685a650289",
        ),
    ],
)
def test_previous_recipe_with_scaled_unit_uses_its_original_digest(
    prepared, meter, legacy_digest, current_digest
):
    raw = prepared("AABBA", [0, 1, 13, 14, 3], meter=meter)
    scaled = replace(
        raw.levels,
        height=raw.levels.height.to(read_unit({"scale": 100.0, "powers": [["cm", 1]]})),
    )
    inputs = [replace(raw, levels=scaled)]
    root = NetworkRevision.start(inputs, model=MODEL, epoch="day", reason="full")
    current = json.loads(root.recipe())

    # Captured from the original v1 and v2 writers for these synthetic
    # observations. A paired writer and reader change must not hide drift.
    assert current["inputs"] == current_digest
    old = {**current, "format": "gmeterpy.relative-network/1", "inputs": legacy_digest}

    replay = NetworkRevision.replay(inputs, json.dumps(old))

    assert json.loads(replay.recipe()) == current
    assert_array_equal(
        replay.fit.covariance().m_as(u.uGal**2), root.fit.covariance().m_as(u.uGal**2)
    )
    with pytest.raises(ValueError, match="shared sources"):
        NetworkRevision.replay(inputs, json.dumps({**current, "inputs": old["inputs"]}))
    with pytest.raises(ValueError, match="Inconsistent"):
        NetworkRevision.replay(inputs, json.dumps({**old, "unknown": 42}))
