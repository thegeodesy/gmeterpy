"""PROLET sample times, component selection and gravity convention."""

import pandas as pd
import pytest

from gmeterpy.io import read_prolet


def test_prolet_components_cross_midnight(tmp_path):
    path = tmp_path / "example.dat"
    path.write_text(
        "Body+Ocean     BODY      Ocean\n"
        "77777777     0.000\n"
        "  20250101   235900    111  120   -10\n"
        "20250102 000000 -17 -30 13\n"
        "20250102 100 90 50 40\n"
        "99999999\n88888888\n"
    )
    times = pd.date_range("2025-01-01 23:59", periods=3, freq="min", name="time")

    combined = read_prolet(path)
    body = read_prolet(path, "solid")
    ocean = read_prolet(path, "ocean")

    assert combined.index.equals(times)
    assert combined.tolist() == [-11.1, 1.7, -9.0]
    assert body.tolist() == [-12.0, 3.0, -5.0]
    assert ocean.tolist() == [1.0, -1.3, -4.0]
    assert body.attrs["prolet"]["ocean_loading"] == "unknown"

    declared = read_prolet(path, "solid", ocean_loading="embedded")
    pd.testing.assert_series_equal(declared, body)
    assert declared.attrs["prolet"]["ocean_loading"] == "embedded"


@pytest.mark.parametrize(
    ("component", "policy"),
    [("both", "separate"), ("ocean", "embedded"), ("solid", "guess")],
)
def test_invalid_loading_declaration(tmp_path, component, policy):
    with pytest.raises(ValueError, match="ocean_loading"):
        read_prolet(tmp_path / "tide.dat", component, ocean_loading=policy)


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("Header only", "No PROLET samples"),
        ("20250101 000000 20 30", "Missing PROLET ocean"),
        ("20250101 000000 20 30 nan", "Nonfinite PROLET ocean"),
        ("20250101 000000 20 30 10\n" * 2, "Repeated PROLET"),
        ("20250101 1:30 20 30 10", "Invalid PROLET time"),
        ("20250101 235960 20 30 10", "Invalid PROLET time"),
    ],
)
def test_prolet_rejects_unusable_samples(tmp_path, content, message):
    path = tmp_path / "example.dat"
    path.write_text(content)

    with pytest.raises(ValueError, match=message):
        read_prolet(path, "ocean")
