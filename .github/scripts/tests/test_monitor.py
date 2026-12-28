"""Check the installed monitor boundary without contacting providers."""

import ast
from pathlib import Path
from unittest.mock import Mock

from thegeodesy.data import monitoring


def test_provider_contract():
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import providers

    inventory = providers.inventory()
    monitoring.validate(inventory)
    for key, item in inventory.items():
        probe = Mock(return_value={"levels": {"L1": "passed"}})
        row = monitoring.observe(key, item, "daily", probe)
        if item["access"] == "manual":
            probe.assert_not_called()
            assert row["status"] == "manual"
        else:
            probe.assert_called_once_with(key, "daily")
            assert row["status"] == "healthy"


def test_transport_ownership():
    scripts = Path(__file__).resolve().parents[1]
    forbidden = {"pooch", "requests", "httpx", "urllib.request", "http.client"}
    for path in [*scripts.glob("*.py"), *(scripts.parents[1] / "src").rglob("*.py")]:
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
                names.extend(f"{node.module}.{alias.name}" for alias in node.names)
            else:
                continue
            assert not any(
                name == lib or name.startswith(lib + ".")
                for name in names
                for lib in forbidden
            ), path


def test_installed_entry_points(monkeypatch):
    """The monitor delegates to the installed foundation in this checkout."""
    import runpy
    import sys
    from unittest.mock import Mock

    from thegeodesy.data import monitoring

    scripts = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(scripts))
    runner = Mock()
    monkeypatch.setattr(monitoring, "run", runner)

    runpy.run_path(str(scripts / "monitor.py"), run_name="__main__")
    runner.assert_called_once_with(
        sys.modules["providers"], scripts.parent / "workflows"
    )


def test_release_requires_qualified_distributions():
    workflows = Path(__file__).resolve().parents[2] / "workflows"
    release = (workflows / "release.yml").read_text()
    assert "needs: [checks, qualify]" in release
    assert "needs: [publish, qualify]" in release
    assert "heartbeat" not in release and "--previous" not in release
    assert "monitor.py candidate --distributions dist" in release
    assert release.count("needs.qualify.outputs.manifest") == 2
    assert "environment: source-review" in release
    assert "SOURCE_RECEIPTS" in release and "SOURCE_REVIEWS" in release
    assert "continue-on-error" not in release
    assert not (workflows / "data-watchdog.yml").exists()
    assert (
        "Report overdue source checks" in (workflows / "data-sources.yml").read_text()
    )
    for job in ("data-sources", "data-integrity"):
        workflow = (workflows / (job + ".yml")).read_text()
        assert "schedule:" in workflow and "--previous" not in workflow
        assert 'monitor.py "$MODE"' in workflow
