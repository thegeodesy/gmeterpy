"""BLQ exchange and independent controls on gravity sign, units and phase."""

from dataclasses import replace
from hashlib import sha256

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.referencing import Epoch

from gmeterpy.io import BLQStation, BLQTable, read_blq, write_blq
from gmeterpy.models.ocean_loading import OceanLoadingHarmonics, ocean_loading

# Synthetic values in the row layouts used by the Onsala loading service.
COLUMNS = "M2 S2 N2 K2 K1 O1 P1 Q1 Mf Mm Ssa"
GRAVITY = f"""$$ Ocean loading gravity
$$ COLUMN ORDER: {COLUMNS}
$$ AMPLITUDES (nm/s2)
$$ PHASES (degrees)
$$ END HEADER
$$
  Site A
$$ Complete Atlas ID: 2020
$$ Site A, GRAV lon/lat: 315 48 150
  10 20 30 40 50 60 70 80 90 100 110
   0 90 -90 180 45 60 10 30 90 0 -90
$$ END TABLE
"""
COMBINED = f"""$$ Ocean loading gravity+tilt
$$ COLUMN ORDER: {COLUMNS}
$$ ROW ORDER:
$$ AMPLITUDES (um/s**2 / 0.1 urad / 0.1 urad )
$$   RADIAL
$$   TILT E
$$   TILT N
$$ PHASES (degrees)
$$   RADIAL
$$   TILT E
$$   TILT N
$$ Gravity is defined positive upwards.
$$ The phase lag is relative to Greenwich and lags positive.
$$ Ocean tide model: Ocean A, Ssa from Ocean B
$$ END HEADER
$$
  A
$$ OceanA_PP ID: 2020 SCF=1.0E+01
$$ A, GRAV TILT lon/lat: 310 -64 8.00
 .01000 0 0 0 0 0 0 0 0 0 .00200
  2 0 0 0 0 0 0 0 0 0 3
  4 0 0 0 0 0 0 0 0 0 5
  90 0 0 0 0 0 0 0 0 0 -90
  12 0 0 0 0 0 0 0 0 0 24
  36 0 0 0 0 0 0 0 0 0 48
$$
  B
$$ B, GRAV TILT lon/lat: -50 -62 9
  1D-2 0 0 0 0 0 0 0 0 0 0
  2 0 0 0 0 0 0 0 0 0 3
  4 0 0 0 0 0 0 0 0 0 5
  0 0 0 0 0 0 0 0 0 0 720
  1 0 0 0 0 0 0 0 0 0 2
  3 0 0 0 0 0 0 0 0 0 4
$$ END TABLE
"""


def read_text(tmp_path, text):
    path = tmp_path / "test.blq"
    path.write_bytes(text.encode("utf-8"))
    return read_blq(path)


def test_gravity_direction_lags_order_and_provenance(tmp_path):
    table = read_text(tmp_path, GRAVITY)
    site = table.gravity_harmonics(recorded_elevation_m=150.3)

    assert table.components == ("gravity_up",)
    assert site.point == "Site A" and site.model == "Atlas"
    assert site.mass_policy == "unspecified"
    assert site.longitude_deg == -45 and site.latitude_deg == 48
    assert site.height_above_sea_m == 150 and site.recorded_elevation_m == 150.3
    assert site.constituents == tuple(COLUMNS.upper().split())
    np.testing.assert_allclose(site.coefficients_uGal[:4], [-1, 2j, -3j, 4], atol=1e-14)
    np.testing.assert_allclose(site.coefficients_uGal[-3:], [9j, -10, -11j], atol=1e-14)

    result = ocean_loading(Epoch.from_iso("2020-02-01", scale="utc"), site)
    assert result.metadata["source_sha256"] == {
        "blq": sha256(GRAVITY.encode()).hexdigest()
    }
    assert result.metadata["constituents"][-1] == "SSA"


@pytest.mark.parametrize("region", ["regional", "regional and local"])
def test_gravity_preparation_metadata_is_scoped_to_selected_station(tmp_path, region):
    digest = "a" * 64
    notes = (
        f"$$ SHA256 iers_b {digest}\n"
        f"$$ SHA256 /private/location/file {digest}\n"
        f"$$ Maximum {region} extrapolation 0.000000 km\n"
    )
    table = read_text(tmp_path, COMBINED.replace("$$ A, GRAV", notes + "$$ A, GRAV"))

    site = table.gravity_harmonics("A")
    assert site.max_extrapolation_km == 0
    assert dict(site.declared_sha256) == {"iers_b": digest}
    assert dict(site.source_sha256) == {"blq": table.source_sha256}
    other = table.gravity_harmonics("B")
    assert other.max_extrapolation_km is None and not other.declared_sha256

    conflict = replace(table, comments=(f"SHA256 iers_b {'b' * 64}",))
    with pytest.raises(ValueError, match="Conflicting BLQ input digests"):
        conflict.gravity_harmonics("A")


@pytest.mark.parametrize(
    ("unit", "expected"),
    [
        ("nm/s^2", -1),
        ("nm/s²", -1),
        ("µm/s²", -1000),
        ("um/s**2", -1000),
        ("0.1 mGal = 1 um/s^2", -1000),
        ("mGal", -10000),
        ("µGal", -10),
    ],
)
def test_gravity_units(tmp_path, unit, expected):
    table = read_text(tmp_path, GRAVITY.replace("nm/s2", unit))

    assert table.gravity_harmonics().coefficients_uGal[0] == expected


def test_legacy_gravity_position_and_missing_waves(tmp_path):
    text = GRAVITY.replace("315 48 150", "315 48").replace("$$ END HEADER", "")
    text = text.replace("90 100 110", "0 0 0").replace("90 0 -90", "720 720 720")
    table = read_text(tmp_path, text)

    with pytest.raises(ValueError, match="height_above_sea_m"):
        table.gravity_harmonics()
    site = table.gravity_harmonics(height_above_sea_m=0)

    assert site.height_above_sea_m == 0
    assert len(site.constituents) == 8
    assert table.stations[0].phases_deg[0][-1] == 720


def test_mass_policy_uses_only_the_selected_station_and_header(tmp_path):
    text = COMBINED.replace("$$ A, GRAV", "$$ Water mass policy: wet\n$$ A, GRAV")
    text = text.replace("$$ B, GRAV", "$$ Water mass policy: native\n$$ B, GRAV")
    table = read_text(tmp_path, text)

    assert table.gravity_harmonics("A").mass_policy == "wet"
    assert table.gravity_harmonics("B").mass_policy == "native"

    shared = replace(table, comments=(*table.comments, "Water mass policy: wet"))
    assert shared.gravity_harmonics("A").mass_policy == "wet"
    with pytest.raises(ValueError, match="conflicting BLQ water mass policy"):
        shared.gravity_harmonics("B")


def test_empty_mass_policy_cannot_describe_the_solution(tmp_path):
    text = GRAVITY.replace("$$ END HEADER", "$$ Water mass policy:\n$$ END HEADER")
    table = read_text(tmp_path, text)

    with pytest.raises(ValueError, match="water mass policy"):
        table.gravity_harmonics()


def test_two_sites_keep_tilts_and_select_only_gravity(tmp_path):
    table = read_text(tmp_path, COMBINED)
    path = tmp_path / "copy.blq"
    write_blq(path, table)
    saved = read_blq(path)

    assert saved == replace(table, source_sha256=saved.source_sha256)
    assert saved.components == ("gravity_up", "tilt_east", "tilt_north")
    assert saved.units == ("um/s**2", "0.1 urad", "0.1 urad")
    assert saved.stations[0].amplitudes[1][-1] == 3
    assert saved.stations[0].phases_deg[2][-1] == 48

    with pytest.raises(ValueError, match="Select"):
        saved.gravity_harmonics()
    with pytest.raises(ValueError, match="Unknown"):
        saved.gravity_harmonics("C")
    with pytest.raises(ValueError, match="height"):
        saved.gravity_harmonics("A", height_above_sea_m=9)
    first = saved.gravity_harmonics("A")
    second = saved.gravity_harmonics("B")

    assert first.model == "Ocean A, Ssa from Ocean B"
    assert first.longitude_deg == -50
    assert first.coefficients_uGal[0] == pytest.approx(1j)
    assert first.coefficients_uGal[-1] == pytest.approx(-0.2j)
    assert second.coefficients_uGal[0] == -1
    assert "SSA" not in second.constituents


@pytest.mark.parametrize("prefix", ["", "$$"])
def test_onsala_gravity_and_tilt_reply(tmp_path, prefix):
    # The service has scaled mGal to nm/s² and both tilt rows to nrad.
    body = COMBINED.replace("um/s**2 / 0.1 urad / 0.1 urad", "nm/s2 / nrad / nrad")
    body = body.replace("SCF=1.0E+01", "SCF=1.0E+04,1.0E+03,1.0E+03")
    body = body.replace(".01000", "10.000")
    reply = (
        f"{prefix}To: reader@example.org\n"
        f"{prefix}Subject: Ocean loading values results\n"
        f"{prefix}From: sender@example.org\n"
        f"{prefix}Content-type: text/plain\n{prefix}\n"
        f"{body}Token: request-id\nErrors:\nWarnings:\nDone: complete\n"
    )

    table = read_text(tmp_path, reply)
    solution = table.gravity_harmonics("A")
    path = tmp_path / "export.blq"
    write_blq(path, table)
    saved = read_blq(path)

    assert table.source_sha256 == sha256(reply.encode()).hexdigest()
    assert solution.coefficients_uGal[0] == pytest.approx(1j)
    assert table.stations[0].amplitudes[1][0] == 2
    assert table.stations[0].amplitudes[2][0] == 4
    assert saved == replace(table, source_sha256=saved.source_sha256)
    exported = path.read_text(encoding="utf-8")
    assert "SCF=1.0E+04,1.0E+03,1.0E+03" in exported
    assert "example.org" not in exported and "request-id" not in exported


@pytest.mark.parametrize("field", ["Errors", "Warnings"])
def test_onsala_diagnostics_are_not_discarded(tmp_path, field):
    reply = GRAVITY + "Token: test\nErrors:\nWarnings:\nDone: complete\n"
    with pytest.raises(ValueError, match="Onsala"):
        read_text(tmp_path, reply.replace(f"{field}:", f"{field}: check station"))


def test_scale_factors_follow_component_order(tmp_path):
    text = COMBINED.replace("0.1 urad / 0.1 urad", "µrad / nrad")
    table = read_text(tmp_path, text.replace("SCF=1.0E+01", "SCF=10, 1, 1D3"))

    assert table.gravity_harmonics("A").coefficients_uGal[0] == pytest.approx(1j)


@pytest.mark.parametrize(
    "scales",
    [
        "10,10",
        "10,10,10,10",
        "1,10,10",
        "10,1,10",
        "10,10,0",
        "10,,10",
        "10,10,1e999",
        "10,10,invalid",
    ],
)
def test_invalid_component_scales(tmp_path, scales):
    with pytest.raises(ValueError):
        read_text(tmp_path, COMBINED.replace("SCF=1.0E+01", f"SCF={scales}"))


@pytest.mark.parametrize(
    ("quantity", "unit", "labels", "marker", "components"),
    [
        (
            "displacement",
            "m",
            ("RADIAL", "TANGENTL EW", "TANGENTL NS"),
            "RADI TANG",
            ("up", "west", "south"),
        ),
        (
            "strain",
            "u-strain",
            ("Enn", "Eee", "Ene"),
            "STRA",
            ("strain_nn", "strain_ee", "strain_ne"),
        ),
    ],
)
def test_three_component_tables(tmp_path, quantity, unit, labels, marker, components):
    # A zero amplitude can carry a nonzero phase. Preserve both values.
    header = "\n".join(f"$$ {label}" for label in labels)
    text = f"""$$ Ocean loading {quantity}
$$ COLUMN ORDER: {COLUMNS}
$$ AMPLITUDES ({unit})
{header}
$$ PHASES (degrees)
{header}
$$ Ocean tide model: X
$$ CMC frequ : M2   Test    1.2E-04
$$ Ocean tide model: X
$$ END HEADER
  A         12345
$$ A 12345, {marker} lon/lat: 10 45
  .00000 1 1 1 1 1 1 1 1 1 1
  2 2 2 2 2 2 2 2 2 2 2
  3 3 3 3 3 3 3 3 3 3 3
  -90 0 0 0 0 0 0 0 0 0 0
  45 0 0 0 0 0 0 0 0 0 0
  0 0 0 0 0 0 0 0 0 0 90
$$ END TABLE
"""
    table = read_text(tmp_path, "\ufeff" + text.replace("\n", "\r\n"))
    path = tmp_path / "copy.blq"

    write_blq(path, table)
    reread = read_blq(path)

    assert reread == replace(table, source_sha256=reread.source_sha256)
    assert reread.components == components
    assert reread.units == (unit,) * 3
    assert reread.comments == ("CMC frequ : M2   Test    1.2E-04",)
    (site,) = reread.stations
    assert site.name == "A         12345" and site.height_m is None
    assert [row[0] for row in site.amplitudes] == [0, 2, 3]
    assert [row[0] for row in site.phases_deg] == [-90, 45, 0]
    with pytest.raises(ValueError, match="no gravity"):
        reread.gravity_harmonics()


def test_ssa_in_reordered_gravity_table(tmp_path):
    # The only nonzero effect is 10 nm/s² upward with a 90° Ssa lag.
    text = GRAVITY.replace(COLUMNS, "Ssa S2 N2 K2 K1 O1 P1 Q1 Mf Mm M2")
    text = text.replace("10 20 30 40 50 60 70 80 90 100 110", "10 0 0 0 0 0 0 0 0 0 0")
    text = text.replace("0 90 -90", "90 0 0")
    solution = read_text(tmp_path, text).gravity_harmonics()

    result = ocean_loading(
        Epoch.from_iso("2000-01-01T11:58:55.816", scale="utc"), solution
    )

    assert solution.constituents[0] == "SSA"
    expected = np.sin(np.deg2rad(2 * 280.4662556))
    assert result.quantity.m_as(u.uGal) == pytest.approx(expected, abs=1e-10)


@pytest.mark.parametrize(
    "method",
    [
        "Test",
        "Gravity",
        "Ocean loading by direct integration",
        "Gravity downward response",
    ],
)
@pytest.mark.parametrize("policy", ["native", "wet", "provider convention"])
def test_export_and_recover_a_gravity_solution(tmp_path, method, policy):
    solution = OceanLoadingHarmonics(
        point="X",
        latitude_deg=45,
        longitude_deg=17.25,
        height_above_sea_m=120.5,
        model="Synthetic",
        method=method,
        mass_policy=policy,
        constituents=("SSA", "M2", "S2"),
        coefficients_uGal=(0.123 - 0.456j, -2, 0),
    )
    path = tmp_path / "gravity.blq"

    write_blq(path, BLQTable.from_gravity(solution))
    table = read_blq(path)
    restored = table.gravity_harmonics()

    assert table.comments == (
        f"Integration method: {method}",
        f"Water mass policy: {policy}",
    )
    assert restored.mass_policy == policy
    assert restored.method == method
    with pytest.raises(FileExistsError):
        write_blq(path, BLQTable.from_gravity(solution))

    assert restored.constituents == ("M2", "S2", "SSA")
    np.testing.assert_allclose(
        restored.coefficients_uGal, [-2, 0, 0.123 - 0.456j], atol=1e-14, rtol=0
    )
    time = Epoch.from_iso(["2016-12-31T23:59:60", "2020-01-01"], scale="utc")
    np.testing.assert_allclose(
        ocean_loading(time, restored).quantity.magnitude,
        ocean_loading(time, solution).quantity.magnitude,
        rtol=0,
        atol=1e-14,
    )


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("Ocean loading gravity", "Ocean loading unknown"),
        ("nm/s2", "mm"),
        ("(degrees)", "(radians)"),
        ("Mf Mm Ssa", "Mf Mf Ssa"),
        ("Mf Mm Ssa", "Mf Mm Sa"),
        ("315 48 150", "315 91 150"),
        ("GRAV lon/lat", "RADI TANG lon/lat"),
        ("GRAV lon/lat", "GRAV position"),
        ("10 20", "-1 20"),
        ("10 20", "nan 20"),
        ("10 20", "***** 20"),
        ("10 20", "20"),
        ("0 90 -90", "720 90 -90"),
        ("0 90 -90", "0 inf -90"),
        ("$$ END HEADER", "$$ Gravity is positive downwards."),
        ("$$ END HEADER", "$$ Phase lag is local."),
        ("$$ END HEADER", "$$ SCALE: 0.1"),
        ("ID: 2020", "ID: 2020 SCF=10"),
        ("ID: 2020", "ID: 2020 SCF=10000,1000,1000"),
        ("$$ END TABLE", "Another site"),
    ],
)
def test_reject_invalid_blq(tmp_path, old, new):
    with pytest.raises(ValueError):
        read_text(tmp_path, GRAVITY.replace(old, new))


def test_reject_duplicate_sites_and_reversed_rows(tmp_path):
    duplicate = COMBINED.replace("  B\n", "  A\n").replace("B, GRAV", "A, GRAV")
    with pytest.raises(ValueError, match="uniquely"):
        read_text(tmp_path, duplicate)
    with pytest.raises(ValueError, match="row order"):
        read_text(tmp_path, COMBINED.replace("TILT E", "TILT N", 1))


def test_reject_invalid_tables_before_export():
    site = BLQStation(
        name="A",
        latitude_deg=45,
        longitude_deg=17,
        amplitudes=((0,) * 11,),
        phases_deg=((0,) * 11,),
    )
    with pytest.raises(ValueError, match="rows"):
        BLQTable(quantity="strain", units=("u-strain",) * 3, stations=(site,))
    with pytest.raises(ValueError, match="single-line"):
        replace(site, comments=("First\n$$ END TABLE",))
    with pytest.raises(ValueError, match="station"):
        replace(site, name="$$ END TABLE")


def test_position_line_cannot_silently_change_station(tmp_path):
    with pytest.raises(ValueError, match="different station"):
        read_text(tmp_path, GRAVITY.replace("Site A, GRAV", "Site B, GRAV"))


def test_native_rows_are_independent_of_input_arrays(tmp_path):
    original = np.arange(33.0).reshape(3, 11)
    site = BLQStation(
        name="Site",
        longitude_deg=0,
        latitude_deg=40,
        amplitudes=original,
        phases_deg=-original,
    )
    table = BLQTable(quantity="displacement", units=("m",) * 3, stations=(site,))
    original[:] = 0

    path = tmp_path / "rows.blq"
    write_blq(path, table)
    (restored,) = read_blq(path).stations

    assert restored == site
    assert restored.amplitudes[1][-1] == 21
    assert restored.phases_deg[2][-1] == -32


def test_legacy_fixed_width_fields(tmp_path):
    # Two adjacent fields that take up all seven columns have no separator.
    row = "  " + "123.456" * 11
    text = GRAVITY.replace("  10 20 30 40 50 60 70 80 90 100 110", row)

    table = read_text(tmp_path, text)

    assert table.stations[0].amplitudes == ((123.456,) * 11,)


def test_no_download_or_unknown_height_when_using_gabl(tmp_path, monkeypatch):

    from gmeterpy.meters.gabl.corrections import ocean_loading as gabl_ocean

    monkeypatch.setattr(
        "socket.create_connection", lambda *a, **kw: pytest.fail("network lookup")
    )
    solution = read_text(tmp_path, COMBINED).gravity_harmonics(
        "A", recorded_elevation_m=8.3
    )
    times = Epoch.from_iso(["2020-01-01", "2016-12-31T23:59:60"], scale="utc")

    # Zero amplitudes with defined phases are supplied waves. This
    # gravity+tilt table supports the full expansion, including Ssa.
    args = (times, -64 * u.deg, -50 * u.deg, 8.3 * u.m, solution)
    correction = gabl_ocean(*args)
    supplied = gabl_ocean(*args, admittance="off")

    np.testing.assert_array_equal(
        correction.quantity.m_as(u.uGal),
        ocean_loading(times, solution, admittance="full").quantity.m_as(u.uGal),
    )
    np.testing.assert_array_equal(
        supplied.quantity.m_as(u.uGal),
        ocean_loading(times, solution).quantity.m_as(u.uGal),
    )
    assert correction.metadata["admittance"] == "full"
    assert not correction.metadata["ssa_inferred"]
    assert correction.metadata["point"] == "A"
    with pytest.raises(ValueError, match="elevation"):
        gabl_ocean(times, -64 * u.deg, -50 * u.deg, 8 * u.m, solution)
