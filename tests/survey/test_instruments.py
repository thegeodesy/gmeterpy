"""Physical identity through changes in the instrument log."""

from dataclasses import replace

import pytest
from thegeodesy.data.records import load_record, save_record

from gmeterpy.survey import InstrumentConfiguration, InstrumentHistory

FIRST = InstrumentConfiguration(
    name="field",
    valid_from="2025-01-01",
    valid_until="2025-02-01",
    label="north",
    event="deployment",
    location="camp",
    reference="log A",
    continuity="1",
    calibrations=(("scale", "007", "field", "bench", "1"),),
)
MOVED = replace(
    FIRST,
    event="relocation",
    location="ship",
    valid_from=FIRST.valid_until,
    valid_until="2025-02-02",
)
REPAIRED = replace(
    MOVED,
    event="repair",
    continuity="2",
    valid_from=MOVED.valid_until,
    valid_until="2025-03-01",
    calibrations=(),
)
RENAMED = replace(
    REPAIRED,
    label="south",
    event="rename",
    valid_from=REPAIRED.valid_until,
    valid_until="2025-03-02",
)


def history(*rows):
    return InstrumentHistory("meter-1", "ScintrexCG-5", "007", rows)


def test_restore_log_across_moves_repair_and_renaming(tmp_path):
    meter = history(RENAMED, FIRST, REPAIRED, MOVED)
    record = meter.record()
    save_record(tmp_path / "instrument", record)
    restored = InstrumentHistory.from_record(load_record(tmp_path / "instrument"))

    assert restored == meter
    assert restored.serial == "007"
    assert restored.at("2025-02-01T00:59:59.999999999+01:00") == FIRST
    assert restored.at("2025-02-01T01:00:00+01:00") == MOVED
    assert restored.at("2025-02-02").calibrations == ()
    assert restored.at("2025-03-01").label == "south"
    record["configurations"][0]["name"] = "other"
    assert meter.at("2025-01-01").name == "field"


def test_breaks_and_invalid_intervals():
    for rows in [
        (FIRST, FIRST),
        (FIRST, replace(REPAIRED, continuity="1")),
        (FIRST, REPAIRED, replace(RENAMED, continuity="1")),
        (FIRST, replace(MOVED, location="camp")),
        (REPAIRED, replace(RENAMED, label="north")),
    ]:
        with pytest.raises(ValueError):
            history(*rows)
    meter = history(FIRST, REPAIRED)
    for start, end in [
        ("2025-02-01", None),
        ("2025-01-01", "2025-02-01"),
        ("2025-01-01", "2025-02-03"),
        ("2025-01-02", "2025-01-01"),
        ("2025-03-01", None),
        ("today", None),
    ]:
        with pytest.raises(ValueError):
            meter.at(start, end)
    with pytest.raises(ValueError, match="increasing"):
        replace(FIRST, valid_until=FIRST.valid_from)
    with pytest.raises(ValueError, match="Duplicate"):
        replace(FIRST, calibrations=FIRST.calibrations * 2)
    with pytest.raises(ValueError, match="record"):
        InstrumentHistory.from_record(meter.record() | {"schema": "unknown"})


@pytest.mark.parametrize("bad", [None, {}, "", ["invalid"]])
def test_invalid_approvals_cannot_be_lost(bad):
    log = history(FIRST).record()
    row = log["configurations"][0]
    if bad is None:
        del row["calibrations"]
    else:
        row["calibrations"] = bad
    with pytest.raises(ValueError):
        InstrumentHistory.from_record(log)
