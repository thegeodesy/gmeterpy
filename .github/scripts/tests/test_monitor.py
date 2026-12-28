"""Exercise scheduling, escalation, redaction and recovery without a network."""

import importlib.util
import json
import sys
import unittest
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch
from urllib.error import HTTPError


def load(name):
    path = Path(__file__).resolve().parents[1] / (name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


monitor = load("monitor")
heartbeat = load("heartbeat")
SOURCE = dict(provider="archive", edition="2026", access="public")
GOOD = {"levels": {"L1": "passed", "L2": "passed"}}


class MonitorTests(unittest.TestCase):
    def test_manual_and_unknown_access(self):
        manual = dict(SOURCE, access="manual", reason="Agreement required")
        monitor.validate({"atlas": manual})
        probe = Mock()
        row = monitor.observe("atlas", manual, "daily", probe, {})
        self.assertEqual(row["status"], "manual")
        probe.assert_not_called()
        with self.assertRaises(ValueError):
            monitor.validate({"https://unknown": SOURCE})
        with self.assertRaises(ValueError):
            monitor.validate({"atlas": dict(SOURCE, access="manual")})

    def test_incident_history(self):
        probe = Mock(return_value=GOOD)

        def observe(previous):
            return monitor.observe("atlas", SOURCE, "daily", probe, previous)

        first = observe({})
        self.assertEqual(set(first["last_success"]), {"L1", "L2"})
        probe.side_effect = HTTPError(
            "url", 429, "secret", {"Retry-After": "600"}, None
        )
        one = observe(first)
        self.assertEqual(one["attempts"], 1)
        self.assertIsNone(one["event"])
        two = observe(one)
        self.assertEqual(two["event"], "opened")
        three = observe(two)
        self.assertIsNone(three["event"])
        self.assertEqual(first["last_success"], three["last_success"])
        self.assertNotIn("secret", json.dumps(three))
        probe.side_effect = None
        self.assertEqual(observe(three)["event"], "recovered")
        changed = monitor.observe(
            "atlas", dict(SOURCE, edition="2027"), "daily", probe, three
        )
        self.assertEqual(len(changed["history"]), 1)

    def test_retry_and_failure_classes(self):
        with patch.object(monitor.time, "sleep") as sleep:
            probe = Mock(
                side_effect=[
                    HTTPError("url", 503, "", {"Retry-After": "7"}, None),
                    GOOD,
                ]
            )
            self.assertEqual(
                monitor.inspect_source("a", "daily", probe)["status"], "degraded"
            )
            sleep.assert_called_once_with(7)
        for error, status in [
            (PermissionError, "access"),
            (ValueError, "content"),
            (RuntimeError, "format"),
            (KeyError, "unknown"),
        ]:
            probe = Mock(side_effect=error("sensitive"))
            row = monitor.observe("atlas", SOURCE, "weekly", probe, {})
            self.assertEqual(row["status"], status)
            self.assertEqual(row["event"], "opened")
            self.assertNotIn("sensitive", json.dumps(row))
            self.assertEqual(probe.call_count, 1)

    def test_incomplete_levels(self):
        result = monitor.sanitise(
            dict(GOOD, freshness="stale", metrics={"url": "https://x"})
        )
        self.assertEqual(result["status"], "stale")
        self.assertFalse(result["metrics"])
        self.assertEqual(result["levels"]["L3"], "untested")
        for evidence, status in [("unverified", "partial"), ("failed", "failed")]:
            row = monitor.sanitise({"levels": {"L1": "passed", "L3": evidence}})
            self.assertEqual(row["status"], status)

    def test_scheduled_heartbeat(self):
        now = datetime.now(UTC)
        run = dict(
            id=1,
            display_title="Sources daily",
            event="schedule",
            run_attempt=1,
            status="completed",
            conclusion="failure",
            created_at=now.isoformat(),
        )
        self.assertEqual(heartbeat.latest("daily", [run], now), 1)
        for changes in [
            dict(event="workflow_dispatch"),
            dict(run_attempt=2),
            dict(conclusion="cancelled"),
            dict(display_title="Sources weekly"),
            dict(created_at=(now - timedelta(days=3)).isoformat()),
            dict(
                status="in_progress", created_at=(now - timedelta(hours=4)).isoformat()
            ),
        ]:
            with self.assertRaises(ValueError):
                heartbeat.latest("daily", [dict(run, **changes)], now)
        responses = [{"state": "active"}, {"workflow_runs": [run]}, {"artifacts": []}]
        with (
            patch.object(
                heartbeat, "gh", side_effect=map(json.dumps, responses)
            ) as api,
            self.assertRaises(ValueError),
        ):
            heartbeat.find_report("daily")

        self.assertEqual(
            api.call_args.args[1], "repos/{owner}/{repo}/actions/runs/1/artifacts"
        )

    def test_partial_coverage_only_resolves_observed_failures(self):
        probe = Mock(side_effect=PermissionError)
        initial = monitor.observe("eop", SOURCE, "daily", probe, {})
        probe.side_effect = ValueError
        changed = monitor.observe("eop", SOURCE, "daily", probe, initial)
        probe.side_effect = None
        probe.return_value = {
            "levels": {"L1": "passed", "L2": "passed", "L3": "unverified"}
        }
        partial = monitor.observe("eop", SOURCE, "daily", probe, changed)
        self.assertEqual(partial["event"], "recovered")
        self.assertEqual(partial["incidents"], ["content"])
        probe.return_value = dict(GOOD, status="degraded")
        restored = monitor.observe("eop", SOURCE, "daily", probe, partial)
        self.assertEqual(restored["incidents"], [])

    def test_missed_schedule(self):
        stamp = date(2027, 1, 1)
        self.assertEqual(heartbeat.due_date("daily", stamp), stamp)
        self.assertEqual(heartbeat.due_date("weekly", stamp), date(2026, 12, 29))
        self.assertEqual(heartbeat.due_date("monthly", stamp), date(2026, 12, 8))

    def test_report_survives_resource_failure(self):
        providers = SimpleNamespace(
            PROJECT="fixture",
            inventory=lambda: {"first": SOURCE, "second": SOURCE},
            probe=Mock(side_effect=[ValueError("private"), GOOD]),
        )
        with (
            TemporaryDirectory() as folder,
            patch.dict(sys.modules, providers=providers),
        ):
            path = Path(folder) / "report.json"
            with (
                patch.object(sys, "argv", ["monitor", "daily", "--output", str(path)]),
                patch.dict(
                    monitor.os.environ, GITHUB_STEP_SUMMARY=str(path.with_suffix(".md"))
                ),
                patch("builtins.print"),
                self.assertRaises(SystemExit),
            ):
                monitor.main()
            self.assertNotIn("private", path.read_text())
            rows = json.loads(path.read_text())["resources"]
            self.assertEqual(rows["first"]["status"], "content")
            self.assertEqual(rows["second"]["status"], "healthy")
