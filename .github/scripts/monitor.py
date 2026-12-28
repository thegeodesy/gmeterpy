"""Run one registered source check at a time and emit sanitised evidence."""

import argparse
import hashlib
import json
import math
import os
import random
import re
import time
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from urllib.error import HTTPError

MODES = ("daily", "weekly", "monthly", "candidate")
LEVELS = ("L1", "L2", "L3", "L4", "L5")
TOKEN = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.:+-]{0,100}")
FAILURES = {"unavailable", "access", "content", "format", "stale", "unknown", "failed"}


def now():
    return datetime.now(UTC).isoformat(timespec="seconds")


def validate(inventory):
    if not inventory:
        raise ValueError("No registered providers")
    for key, item in inventory.items():
        if not TOKEN.fullmatch(key) or key == "all":
            raise ValueError("Invalid resource key")
        if not item["provider"] or not item["edition"]:
            raise ValueError("Missing resource identity")
        if item["access"] not in {"public", "manual"}:
            raise ValueError("Unsupported access class")
        if item["access"] == "manual" and not item.get("reason"):
            raise ValueError("Manual access needs a reason")


def delay(error, attempt):
    """Do not retry before a provider deadline or sleep past the retry budget."""
    seconds = getattr(error, "retry_after", None)
    if isinstance(error, HTTPError):
        seconds = error.headers.get("Retry-After") if error.headers else None
    if seconds is None:
        return 2**attempt + random.random()
    try:
        seconds = float(seconds)
    except ValueError:
        try:
            seconds = (
                parsedate_to_datetime(seconds) - datetime.now(UTC)
            ).total_seconds()
        except (ValueError, TypeError, OverflowError):
            return None
    return max(0, seconds) if math.isfinite(seconds) and seconds <= 30 else None


def sanitise(result):
    levels = dict.fromkeys(LEVELS, "untested")
    for key, value in result["levels"].items():
        if key not in levels or value not in {
            "passed",
            "failed",
            "unverified",
            "untested",
            "partial",
            "manual",
            "skipped",
        }:
            raise RuntimeError("Invalid verification level")
        levels[key] = value
    status = result.get("status", "healthy")
    if status not in FAILURES | {"healthy", "partial", "manual", "degraded"}:
        raise RuntimeError("Unknown outcome")
    if "failed" in levels.values() and status not in FAILURES:
        status = "failed"
    if status == "healthy" and (
        levels["L1"] != "passed"
        or "unverified" in levels.values()
        or "partial" in levels.values()
    ):
        status = "partial"
    metrics = {}
    for key, value in result.get("metrics", {}).items():
        if TOKEN.fullmatch(key) and (
            (isinstance(value, (int, float)) and math.isfinite(value))
            or (isinstance(value, str) and TOKEN.fullmatch(value))
        ):
            metrics[key] = value
    freshness = result.get("freshness", "untested")
    if not isinstance(freshness, str) or not TOKEN.fullmatch(freshness):
        freshness = "unknown"
    if freshness == "stale":
        status = "stale"
    return dict(status=status, levels=levels, metrics=metrics, freshness=freshness)


def inspect_source(key, mode, probe):
    """Retry transient failures only. Never record exception bodies or URLs."""
    http_status = None
    for attempt in range(1, 4):
        try:
            result = sanitise(probe(key, mode))
            if attempt > 1 and result["status"] == "healthy":
                result["status"] = "degraded"
            return dict(result, attempts=attempt)
        except PermissionError:
            status = "access"
        except OSError as error:
            if isinstance(error, HTTPError):
                http_status = error.code
                error.close()
            if isinstance(error, HTTPError) and error.code in (401, 403, 407, 451):
                status = "access"
            elif (
                isinstance(error, HTTPError)
                and error.code < 500
                and error.code not in (408, 429)
            ):
                status = "content"
            else:
                status = "unavailable"
                wait = delay(error, attempt)
                if attempt < 3 and wait is not None:
                    time.sleep(wait)
                    continue
        except ValueError:
            status = "content"
        except RuntimeError:
            status = "format"
        except Exception:
            status = "unknown"
        break
    return dict(
        status=status,
        attempts=attempt,
        http_status=http_status,
        levels=dict.fromkeys(LEVELS, "untested"),
    )


def observe(key, item, mode, probe, previous):
    start = time.monotonic()
    stamp = now()
    identity = hashlib.sha256(json.dumps(item, sort_keys=True).encode()).hexdigest()
    if previous.get("identity") != identity:
        previous = {}
    if item["access"] == "manual":
        result = dict(
            status="manual", attempts=0, levels=dict.fromkeys(LEVELS, "untested")
        )
    else:
        result = inspect_source(key, mode, probe)
    status = result["status"]
    success = previous.get("last_success", {}).copy()
    for level, outcome in result["levels"].items():
        if outcome == "passed":
            success[level] = stamp
    old = previous.get("status")
    count = previous.get("consecutive", 0) + 1 if old == status else 1
    event = None
    incidents = set(previous.get("incidents", []))
    if status in FAILURES:
        if status not in incidents and count >= (2 if status == "unavailable" else 1):
            incidents.add(status)
            event = "opened"
    elif incidents:
        resolved = set()
        if status in ("healthy", "degraded"):
            resolved = incidents.copy()
        elif result["levels"]["L1"] == "passed":
            resolved.add("unavailable")
            if result["levels"]["L2"] == "passed":
                resolved.add("access")
            if result.get("freshness") == "fresh":
                resolved.add("stale")
        if incidents & resolved:
            event = "recovered"
            incidents -= resolved
    history = previous.get("history", [])[-34:]
    history.append(dict(at=stamp, status=status, event=event))
    return dict(
        result,
        identity=identity,
        incidents=sorted(incidents),
        provider=item["provider"],
        edition=item["edition"],
        access=item["access"],
        reason=item.get("reason"),
        last_attempt=stamp,
        last_success=success,
        seconds=round(time.monotonic() - start, 3),
        consecutive=count,
        event=event,
        history=history,
    )


def main():
    import providers

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=(*MODES, "inventory"))
    inventory = providers.inventory()
    validate(inventory)
    parser.add_argument("--entry", choices=["all", *inventory], default="all")
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--output", type=Path, default=Path("report.json"))
    args = parser.parse_args()
    if args.mode == "inventory":
        for name in ("data-sources", "data-integrity"):
            path = Path(__file__).resolve().parents[1] / "workflows" / (name + ".yml")
            options = re.findall(r'^ +- "([^"]+)"$', path.read_text(), re.MULTILINE)
            if sorted(options) != sorted(inventory):
                raise ValueError("Dispatch choices disagree with source inventory")
        print(*inventory, sep="\n")
        return
    previous = {}
    if args.previous and args.previous.exists():
        prior = json.loads(args.previous.read_text())
        if prior["mode"] == args.mode and prior["trigger"] == "schedule":
            previous = prior["resources"]
    try:
        installed = version(providers.PROJECT)
    except PackageNotFoundError:
        installed = "uninstalled"
    report = dict(
        project=providers.PROJECT,
        installed=installed,
        schema=1,
        mode=args.mode,
        started=now(),
        trigger=os.getenv("GITHUB_EVENT_NAME", "local"),
        revision=os.getenv("GITHUB_SHA", "local"),
        run=os.getenv("GITHUB_RUN_ID", "local"),
        resources={},
    )
    failed = False
    for key, item in inventory.items():
        if args.entry not in ("all", key):
            continue
        row = observe(key, item, args.mode, providers.probe, previous.get(key, {}))
        report["resources"][key] = row
        print(key, row["status"], row["event"] or "-", row["levels"], flush=True)
        if row["event"] and os.getenv("GITHUB_ACTIONS") == "true":
            severity = "warning" if row["event"] == "opened" else "notice"
            print(f"::{severity}::{key} {row['event']} ({row['status']})")
        failed |= row["status"] in FAILURES or bool(row["incidents"])
        if args.mode == "candidate" and row["status"] not in ("healthy", "degraded"):
            failed = True
    report["completed"] = now()
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    summary = os.getenv("GITHUB_STEP_SUMMARY")
    if summary:
        with Path(summary).open("a") as output:
            print("## Source monitoring", file=output)
            print(
                "Installed", providers.PROJECT, installed, "·", args.mode, file=output
            )
            print(
                "| Resource | Status | L1 | L2 | L3 | L4 | L5 | Freshness | Event |",
                file=output,
            )
            print(
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- |", file=output
            )
            for key, row in report["resources"].items():
                cells = [
                    key,
                    row["status"],
                    *row["levels"].values(),
                    row.get("freshness", "untested"),
                    row["event"] or "—",
                ]
                print("| " + " | ".join(cells) + " |", file=output)
    if failed:
        raise SystemExit("Review source monitoring evidence")


if __name__ == "__main__":
    main()
