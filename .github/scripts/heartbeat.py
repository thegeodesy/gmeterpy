"""Read scheduled GitHub Actions evidence without granting providers a token."""

import argparse
import json
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path

DAYS = {"daily": 2, "weekly": 8, "monthly": 35}


def gh(*args):
    return subprocess.check_output(["gh", *args], text=True, timeout=60)


def latest(mode, runs, now):
    """Exclude manual dispatches and reruns from scheduler evidence."""
    for run in runs:
        if (
            run["display_title"] != f"Sources {mode}"
            or run["event"] != "schedule"
            or run["run_attempt"] != 1
        ):
            continue
        age = now - datetime.fromisoformat(run["created_at"])
        if age < timedelta() or age > timedelta(days=DAYS[mode]):
            raise ValueError("Overdue check")
        if run["status"] != "completed":
            if age > timedelta(hours=3):
                raise ValueError("Stuck check")
            continue
        if run["conclusion"] not in ("success", "failure"):
            raise ValueError("Incomplete check")
        return run["id"]
    raise ValueError("Missing check")


def due_date(mode, today):
    """Expected scheduled date at the afternoon watchdog check (UTC)."""
    if mode == "daily":
        return today
    if mode == "weekly":
        return today - timedelta(days=(today.weekday() - 1) % 7)
    if today.day < 8:
        today = today.replace(day=1) - timedelta(days=1)
    return today.replace(day=8)


def find_report(mode, *, watchdog=False):
    workflow = "data-integrity" if mode == "monthly" else "data-sources"
    url = "repos/{owner}/{repo}/actions/workflows/" + workflow + ".yml"
    if json.loads(gh("api", url))["state"] != "active":
        raise ValueError("Disabled monitor")
    runs = json.loads(gh("api", url + "/runs?event=schedule&branch=main&per_page=50"))
    current = datetime.now(UTC)
    scheduled = runs["workflow_runs"]
    run = latest(mode, scheduled, current)
    if watchdog:
        entry = next(row for row in scheduled if row["id"] == run)
        if datetime.fromisoformat(entry["created_at"]).date() != due_date(
            mode, current.date()
        ):
            raise ValueError("Missed scheduled run")
    artifacts = json.loads(
        gh("api", f"repos/{{owner}}/{{repo}}/actions/runs/{run}/artifacts")
    )
    if not any(
        a["name"] == "sources-" + mode and not a["expired"]
        for a in artifacts["artifacts"]
    ):
        raise ValueError("Missing report")
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", choices=DAYS)
    args = parser.parse_args()
    failed = False
    for mode in [args.previous] if args.previous else DAYS:
        try:
            run = find_report(mode, watchdog=not args.previous)
            if args.previous:
                gh(
                    "run",
                    "download",
                    str(run),
                    "--name",
                    "sources-" + mode,
                    "--dir",
                    "prior",
                )
                report = json.loads(Path("prior/report.json").read_text())
                if (
                    report["run"] != str(run)
                    or report["trigger"] != "schedule"
                    or report["mode"] != mode
                ):
                    raise ValueError("Wrong report")
                Path("previous.json").write_text(json.dumps(report))
            print(mode, run, "report available")
        except (subprocess.SubprocessError, OSError, ValueError, KeyError):
            failed = True
            print(mode, "scheduled evidence unavailable")
    if failed and not args.previous:
        raise SystemExit("Check scheduled source monitors")


if __name__ == "__main__":
    main()
