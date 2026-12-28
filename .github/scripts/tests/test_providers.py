"""Check source monitoring with offline responses and disposable archives."""

import io
import json
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.error import HTTPError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import providers


class Response(io.BytesIO):
    def geturl(self):
        return "https://example.invalid/catalogue"

    def __init__(self, data, status=206):
        super().__init__(data)
        self.status = status
        self.headers = {"Content-Range": "bytes 0-511/1024"}


class InstalledChecks(unittest.TestCase):
    @unittest.skipUnless(find_spec("gmeterpy"), "Needs the installed model catalogue")
    def test_installed_catalogue(self):
        from gmeterpy.io.resources import DATASETS

        entries = providers.inventory()
        self.assertEqual(
            set(entries) - {"fes2022b", "fes2022b.discovery"}, set(DATASETS)
        )
        for key, item in DATASETS.items():
            self.assertEqual(entries[key]["edition"], item.file.edition)
            self.assertEqual(entries[key]["sha256"], item.file.sha256)
            self.assertEqual(entries[key]["size_bytes"], item.file.size)


class LoadingChecks(unittest.TestCase):
    def setUp(self):
        self.catalogue = {
            key: SimpleNamespace(
                url="https://example.invalid/model",
                edition="1",
                size=1024,
                sha256="0" * 64,
                filename="archive.zip",
            )
            for key in providers._PROVIDERS
        }
        self.enterContext(
            patch.object(providers, "_datasets", return_value=self.catalogue)
        )
        self.http = self.enterContext(
            patch("thegeodesy.data.probes.build_opener")
        ).return_value
        self.http.open.return_value = Response(b"PK\x03\x04" + bytes(508))

    def test_new_release_and_excessive_budget(self):
        self.catalogue["unregistered"] = self.catalogue["dtu23"]
        with self.assertRaises(ValueError):
            providers.inventory()
        del self.catalogue["unregistered"]
        self.catalogue["dtu23"].size = 5_000_000_000
        with self.assertRaises(ValueError):
            providers.inventory()

    def test_manual_and_discovery_are_separate(self):
        self.assertEqual(providers.probe("fes2022b", "candidate")["status"], "manual")
        self.http.open.assert_not_called()
        self.http.open.return_value = Response(b"<!DOCTYPE html>", 200)
        self.assertEqual(
            providers.probe("fes2022b.discovery", "monthly")["levels"],
            {"L1": "passed", "L2": "passed"},
        )

    def test_sample_is_bounded_and_never_claims_a_digest(self):
        with patch.object(providers, "_fetch") as fetch:
            for key, signature in (
                ("gshhg", b"PK\x03\x04"),
                ("got5.5", b"\x1f\x8b"),
                ("re14", bytes(257) + b"ustar"),
            ):
                response = Response(signature.ljust(1024, b"0"), 200)
                self.http.open.return_value = response
                report = providers.probe(key, "weekly")
                self.assertEqual(report["levels"], {"L1": "passed", "L2": "passed"})
                self.assertEqual(report["metrics"]["sample_bytes"], 512)
                self.assertTrue(response.closed)
                request = self.http.open.call_args.args[0]
                self.assertEqual(request.get_header("Range"), "bytes=0-511")
            fetch.assert_not_called()

    def test_wrong_size_login_and_truncation(self):
        self.http.open.return_value.headers["Content-Range"] = "bytes 0-511/1000"
        with self.assertRaises(ValueError):
            providers.probe("dtu23", "monthly")
        self.http.open.return_value = Response(b"<html>Login</html>".ljust(512), 200)
        with self.assertRaises(RuntimeError):
            providers.probe("dtu23", "daily")
        self.http.open.return_value = Response(b"PK")
        with self.assertRaises(OSError):
            providers.probe("scar-7.12", "daily")

    def test_rate_limit_and_access_change(self):
        for code in (403, 429):
            self.http.open.side_effect = HTTPError(
                "https://example.invalid",
                code,
                "private",
                {"Retry-After": "120"},
                io.BytesIO(),
            )
            with self.assertRaises(OSError) as error:
                providers.probe("dtu23", "daily")
            if code == 429:
                self.assertEqual(error.exception.headers["Retry-After"], "120")
            else:
                self.assertIsInstance(error.exception, PermissionError)

    def test_fresh_cache_is_discarded(self):
        def run(command, **kwargs):
            self.assertEqual(command[-2], "dtu23")
            self.assertEqual(kwargs["timeout"], 900)
            root = Path(command[-1])
            self.assertFalse(list(root.iterdir()))
            (root / "archive.zip").write_bytes(bytes(1024))
            return SimpleNamespace(returncode=0)

        with (
            patch.object(providers.subprocess, "run", side_effect=run),
            patch.object(
                providers, "_read", return_value={"constituents": 8}
            ) as reader,
        ):
            result = providers.probe("dtu23", "candidate")
        self.assertEqual(set(result["levels"]), {"L1", "L2", "L3", "L4"})
        self.assertFalse(reader.call_args.args[1].parent.exists())

    def test_reject_digest_change_without_printing_provider_output(self):
        failure = SimpleNamespace(returncode=20, stderr=b"403 private-data")
        with (
            patch.object(providers.subprocess, "run", return_value=failure),
            patch.object(providers, "_read") as reader,
        ):
            result = providers.probe("dtu23", "monthly")
            self.assertNotIn("private-data", str(result))
            self.assertEqual(result["status"], "content")
            self.assertEqual(
                result["levels"], {"L1": "passed", "L2": "passed", "L3": "failed"}
            )
            reader.assert_not_called()

    def eot_responses(self, size=1024):
        record = {
            "@type": "Dataset",
            "identifier": "https://doi.org/10.17882/79489",
            "distribution": [
                {"contentUrl": self.catalogue["eot20"].url, "fileSize": size}
            ],
        }
        index = Response(
            b'<script type="application/ld+json">'
            + json.dumps(record).encode()
            + b"</script>",
            200,
        )
        attachment = Response(b"", 200)
        attachment.headers = {
            "Content-Length": "1024",
            "Content-Disposition": "attachment;filename=85762.zip",
        }
        return [index, attachment]

    def test_eot_metadata_only(self):
        self.http.open.side_effect = self.eot_responses()
        result = providers.probe("eot20", "daily")
        self.assertEqual(self.http.open.call_args.args[0].get_method(), "HEAD")
        self.assertEqual(result["levels"], {"L1": "passed", "L2": "unverified"})
        self.assertNotIn("sample_bytes", result["metrics"])
        self.http.open.side_effect = [*self.eot_responses(), TimeoutError()]
        result = providers.probe("eot20", "weekly")
        self.assertTrue(result["metrics"]["range_timeout"])
        self.assertEqual(result["status"], "unavailable")
        self.assertEqual(result["levels"]["L2"], "unverified")
        self.http.open.side_effect = [
            *self.eot_responses(),
            Response(b"PK\x03\x04" + bytes(508)),
        ]
        self.assertEqual(providers.probe("eot20", "weekly")["levels"]["L2"], "passed")

    def test_eot_changed_registration(self):
        self.http.open.side_effect = self.eot_responses(1025)
        with self.assertRaises(ValueError):
            providers.probe("eot20", "daily")
        responses = self.eot_responses()
        responses[1].headers["Content-Disposition"] = "attachment;filename=another.zip"
        self.http.open.side_effect = responses
        with self.assertRaises(ValueError):
            providers.probe("eot20", "daily")

    def test_reader_failure_retains_integrity_result(self):
        self.http.open.side_effect = self.eot_responses()
        with (
            patch.object(providers, "_fetch"),
            patch.object(providers, "_read", side_effect=ValueError),
        ):
            result = providers.probe("eot20", "candidate")
        self.assertEqual(result["status"], "format")
        self.assertEqual(result["levels"]["L3"], "passed")
        self.assertEqual(result["levels"]["L4"], "failed")

    def test_large_failed_transfer_is_not_repeated(self):
        with patch.object(providers, "_fetch", side_effect=OSError) as fetch:
            result = providers.probe("scar-7.13", "monthly")
        self.assertEqual(result["status"], "unavailable")
        self.assertNotIn("L3", result["levels"])
        fetch.assert_called_once()

    def test_station_mask_and_mass_controls(self):
        waves = ("MM", "MF", "SSA")
        rows = [
            SimpleNamespace(
                constituent=w,
                wet_fraction=0.7,
                mass_residual_cm=0,
                gravity_uGal=0.1 + 0.3j,
            )
            for w in waves
        ]
        result = SimpleNamespace(
            constituents=waves, coefficients_uGal=(0.1 + 0.3j,) * 3, diagnostics=rows
        )
        self.assertEqual(providers._controls("re14", result)["constituents"], 3)
        for field, value in (
            ("wet_fraction", 1),
            ("mass_residual_cm", 0.1),
            ("gravity_uGal", 0.1 - 0.3j),
        ):
            with patch.object(rows[0], field, value), self.assertRaises(ValueError):
                providers._controls("re14", result)


def test_signed_prediction_control():
    from gmeterpy.models.ocean_loading import OceanLoadingHarmonics

    for key, wave in (("re14", "SSA"), ("dtu23", "S2")):
        station = OceanLoadingHarmonics(
            point="test",
            latitude_deg=23,
            longitude_deg=12,
            height_above_sea_m=250,
            model="Synthetic",
            method="Test",
            mass_policy="native",
            constituents=(wave,),
            coefficients_uGal=(2 - 3j,),
        )
        assert providers._prediction(key, station)["prediction_error_uGal"] < 1e-9


def test_station_reference_is_independent():
    import pytest

    result = SimpleNamespace(constituents=("S2",), coefficients_uGal=(2 - 3j,))
    record = dict(
        source="fixture",
        archive_sha256=providers._datasets()["eot20"].sha256,
        coefficients={"S2": [2, -3]},
        absolute_uGal=1e-8,
    )
    assert providers._reference("eot20", result, record)["max_error_uGal"] == 0
    result.coefficients_uGal = (2 + 3j,)
    with pytest.raises(providers.PredictionFailure):
        providers._reference("eot20", result, record)
