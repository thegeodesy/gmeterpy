"""Station arguments and gravity BLQ output shared by ocean tide models."""

import pytest

from gmeterpy.cli import otl
from gmeterpy.io import read_blq
from gmeterpy.models.ocean_loading import OceanLoadingHarmonics

STATION = ["--station", "Test", "--lat", "70", "--lon", "-12", "--height", "125"]


def test_selected_model_controls_coverage_constituents_and_provenance(
    tmp_path, monkeypatch
):
    source = tmp_path / "atlas"
    output = tmp_path / "site.blq"

    def harmonics(path, **station):
        assert path == source
        assert station["mass_policy"] == "wet"
        return OceanLoadingHarmonics(
            **station,
            model="Synthetic",
            method="Example",
            constituents=("SSA",),
            coefficients_uGal=(1 - 2j,),
        )

    example = otl._Model(harmonics, "Synthetic example", ("Example source",))
    monkeypatch.setitem(otl._MODELS, "example", example)

    otl.main(
        [
            "--model",
            "EXAMPLE",
            str(source),
            str(output),
            *STATION,
            "--mass-policy",
            "wet",
        ]
    )
    table = read_blq(output)
    site = table.gravity_harmonics("Test")

    assert (site.latitude_deg, site.longitude_deg, site.height_above_sea_m) == (
        70,
        -12,
        125,
    )
    assert site.model == "Synthetic"
    assert site.constituents == ("SSA",)
    assert site.coefficients_uGal == pytest.approx((1 - 2j,))
    assert "Example source" in table.comments
    assert table.comments.count("Water mass policy: wet") == 1
    assert site.mass_policy == "wet"
    assert not any(
        "Water density" in line or "10.17882/79489" in line for line in table.comments
    )


def test_invalid_mass_policy_leaves_no_blq(tmp_path, capsys):
    output = tmp_path / "site.blq"
    args = ["--model", "eot20", "absent.zip", str(output), *STATION]

    with pytest.raises(SystemExit) as exc:
        otl.main([*args, "--mass-policy", "unknown"])

    assert exc.value.code == 2
    assert "--mass-policy" in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize("selection", [[], ["--model", "unknown"]])
def test_require_a_supported_model(tmp_path, capsys, selection):
    output = tmp_path / "site.blq"

    with pytest.raises(SystemExit) as exc:
        otl.main([*selection, "absent.zip", str(output), *STATION])

    assert exc.value.code == 2
    assert "--model" in capsys.readouterr().err
    assert not output.exists()


def test_protect_existing_blq(tmp_path, capsys):
    output = tmp_path / "site.blq"
    output.write_text("original")

    with pytest.raises(SystemExit) as exc:
        otl.main(["--model", "eot20", "absent.zip", str(output), *STATION])

    assert exc.value.code == 2
    assert "already exists" in capsys.readouterr().err
    assert output.read_text() == "original"


@pytest.mark.parametrize("case", ["existing", "alias", "missing", "invalid atlas"])
def test_diagnostics_require_two_new_outputs(tmp_path, capsys, case):
    output = tmp_path / "site.blq"
    report = tmp_path / "terms.csv"
    if case == "existing":
        report.write_text("original")
    elif case == "alias":
        subdir = tmp_path / "subdir"
        subdir.mkdir()
        report = subdir / ".." / output.name
    elif case == "missing":
        report = tmp_path / "absent" / report.name

    args = ["--model", "eot20", "absent.zip", str(output), *STATION]
    with pytest.raises(SystemExit) as exc:
        otl.main([*args, "--diagnostics", str(report)])

    assert exc.value.code == 2
    assert not output.exists()
    error = capsys.readouterr().err
    if case == "existing":
        assert "already exists" in error
        assert report.read_text() == "original"
    else:
        assert not report.exists()
        if case == "alias":
            assert "different paths" in error
        elif case == "missing":
            assert "Missing output directory" in error


@pytest.mark.parametrize(
    ("option", "error"),
    [
        ("--coastline", "--coastline is unavailable"),
        ("--local-shoreline", "Local attraction is unavailable"),
    ],
)
def test_coastline_requires_support_from_selected_model(
    tmp_path, capsys, monkeypatch, option, error
):
    model = otl._Model(lambda *_: pytest.fail("unsupported option"), "Example")
    monkeypatch.setitem(otl._MODELS, "example", model)
    output = tmp_path / "site.blq"

    with pytest.raises(SystemExit) as exc:
        otl.main(
            [
                "--model",
                "example",
                "atlas",
                str(output),
                option,
                "mask",
                *STATION,
            ]
        )

    assert exc.value.code == 2
    assert error in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize(
    "missing", ["--coastline", "--local-shoreline", "--tide-gauge", "--local-radius"]
)
def test_partial_local_inputs_leave_no_output(tmp_path, capsys, missing):
    options = {
        "--coastline": "gshhg.zip",
        "--local-shoreline": "island.geojson",
        "--tide-gauge": "harbour.csv",
        "--local-radius": "2000",
    }
    del options[missing]
    flags = [arg for pair in options.items() for arg in pair]
    output = tmp_path / "site.blq"

    with pytest.raises(SystemExit) as exc:
        otl.main(["--model", "eot20", "atlas", str(output), *STATION, *flags])

    assert exc.value.code == 2
    assert missing in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize("mode", ["full", "height", "unknown"])
def test_explicit_local_mode_requires_survey(tmp_path, capsys, mode):
    output = tmp_path / "site.blq"
    report = tmp_path / "site.csv"
    args = [
        "--model",
        "eot20",
        "atlas",
        str(output),
        *STATION,
        "--diagnostics",
        str(report),
    ]

    with pytest.raises(SystemExit) as exc:
        otl.main([*args, "--local-integration", mode])

    assert exc.value.code == 2
    message = capsys.readouterr().err
    assert ("invalid choice" if mode == "unknown" else "--local-shoreline") in message
    assert not output.exists()
    assert not report.exists()
