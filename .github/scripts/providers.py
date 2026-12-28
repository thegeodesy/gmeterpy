"""Probe ocean loading resources without touching the user's model cache."""

import cmath
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

PROJECT = "gmeterpy"

# Restrict automation to reviewed releases. Notice newly registered archives in CI.
_PROVIDERS = {
    "eot20": "SEANOE",
    "dtu23": "DTU",
    "got5.5": "NASA-GSFC",
    "re14": "NASA-GSFC",
    "gshhg": "GSHHG",
    "scar-7.12": "BAS",
    "scar-7.13": "BAS",
}
_SEANOE = "https://www.seanoe.org/data/00683/79489/"
_FES = "https://doi.org/10.24400/527896/A01-2024.004"
_SAMPLE = 512
_BUDGET = 4_100_000_000


def _datasets():
    from gmeterpy.io.resources import DATASETS

    return DATASETS


def inventory():
    """Keep both SCAR editions and restricted FES access distinct."""
    datasets = _datasets()
    if datasets.keys() != _PROVIDERS.keys():
        raise ValueError("Update monitoring for changed model registrations")
    if sum(d.size_bytes for d in datasets.values()) > _BUDGET:
        raise ValueError("Review monthly transfer budget")
    resources = {}
    for key, item in datasets.items():
        if (
            urlsplit(item.url).scheme != "https"
            or not re.fullmatch(r"[0-9a-f]{64}", item.sha256)
            or item.size_bytes < _SAMPLE
        ):
            raise ValueError("Invalid model registration")
        resources[key] = {
            "provider": _PROVIDERS[key],
            "edition": item.filename,
            "access": "public",
            "size_bytes": item.size_bytes,
            "sha256": item.sha256,
            "endpoint_sha256": hashlib.sha256(item.url.encode()).hexdigest(),
            "capability": "loading",
        }
    resources["eot20"]["catalogue"] = _SEANOE
    resources["fes2022b.discovery"] = {
        "provider": "AVISO",
        "edition": "FES2022b",
        "access": "public",
        "capability": "discovery",
        "endpoint_sha256": hashlib.sha256(_FES.encode()).hexdigest(),
    }
    resources["fes2022b"] = {
        "provider": "AVISO",
        "edition": "FES2022b",
        "access": "manual",
        "reason": "Requires AVISO registration and separate licence review",
    }
    return resources


class _HTTPS(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urlsplit(newurl).scheme != "https":
            raise PermissionError("Unexpected redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _eot_metadata(item):
    """Match the corrected EOT20 distribution to its HTTP attachment headers.

    SEANOE may stall on byte ranges for this 2.33 GB archive. A catalogue
    and HEAD match confirms reachability only. The monthly job still uses
    the installed downloader to verify the complete SHA-256.
    """
    opener = build_opener(_HTTPS())
    headers = {
        "Accept-Encoding": "identity",
        "User-Agent": "gMeterPy source monitor/1.0 (+https://github.com/thegeodesy/gmeterpy)",
    }
    with opener.open(Request(_SEANOE, headers=headers), timeout=20) as response:
        raw = response.read(262145)
        if response.status != 200 or len(raw) > 262144:
            raise RuntimeError("Unexpected SEANOE catalogue response")
    records = re.findall(
        rb'<script[^>]*type=["\']application/ld\+json["\'][^>]*>(.*?)</script>',
        raw,
        re.I | re.S,
    )
    if not any(
        isinstance(doc, dict)
        and doc.get("@type") == "Dataset"
        and doc.get("identifier") == "https://doi.org/10.17882/79489"
        and any(
            entry.get("contentUrl") == item.url
            and entry.get("fileSize") == item.size_bytes
            for entry in doc.get("distribution", [])
        )
        for doc in map(json.loads, records)
    ):
        raise ValueError("SEANOE distribution changed")
    request = Request(item.url, headers=headers, method="HEAD")
    with opener.open(request, timeout=20) as response:
        disposition = response.headers.get("Content-Disposition", "")
        if (
            response.status != 200
            or response.headers.get("Content-Length") != str(item.size_bytes)
            or not re.fullmatch(
                r'attachment;\s*filename=(?:85762\.zip|"85762\.zip")', disposition, re.I
            )
        ):
            raise ValueError("EOT20 attachment changed")


def _sample(key, item):
    # A full 200 response is acceptable if the server ignores Range. Only
    # consume one block and close before any independent integrity transfer.
    headers = {"Accept-Encoding": "identity"}
    if item:
        headers["Range"] = f"bytes=0-{_SAMPLE - 1}"
    request = Request(item.url if item else _FES, headers=headers)
    try:
        response = build_opener(_HTTPS()).open(request, timeout=20)
    except HTTPError as error:
        error.close()
        if error.code in {401, 403, 407, 451}:
            raise PermissionError("Access changed") from None
        # The monitoring runner handles HTTP status codes and Retry-After.
        raise

    with response:
        data = response.read(_SAMPLE)
        if response.status not in {200, 206}:
            raise OSError("Expected HTTP success")
        if not item:
            if b"html" not in data.lower() or b"login" in data.lower():
                raise RuntimeError("Unexpected discovery document")
            return
        if response.status == 206:
            expected = f"bytes 0-{_SAMPLE - 1}/{item.size_bytes}"
            if response.headers.get("Content-Range") != expected:
                raise ValueError("Unexpected archive range")
        elif (
            int(response.headers.get("Content-Length", item.size_bytes))
            != item.size_bytes
        ):
            raise ValueError("Archive size changed")
        if len(data) != _SAMPLE:
            raise OSError("Incomplete sample")
        if key == "re14":
            valid = data[257:262] == b"ustar"
        else:
            valid = data.startswith(b"\x1f\x8b" if key == "got5.5" else b"PK\x03\x04")
        if not valid:
            raise RuntimeError("Unexpected archive signature")


# Bound temporary file size in the child running the installed gmeterpy-data
# entry point. Pooch independently verifies SHA-256 before publishing any file.
_FETCH = """
import resource
import sys
from gmeterpy.cli.data import main
limit = int(sys.argv.pop(1))
resource.setrlimit(resource.RLIMIT_FSIZE, (limit, limit))
main()
"""


def _fetch(key, item, directory):
    try:
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                _FETCH,
                str(item.size_bytes),
                "fetch",
                key,
                "--cache-dir",
                directory,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            timeout=900,
            check=False,
        )
    except subprocess.TimeoutExpired:
        raise OSError("Transfer timed out") from None
    if result.returncode:
        # The CLI can emit signed redirect URLs. Never forward its output.
        if b"SHA256" in result.stderr.upper() or b"File too large" in result.stderr:
            raise ValueError("Archive digest or length changed")
        if re.search(rb"\b(401|403|407|451)\b", result.stderr):
            raise PermissionError("Access changed")
        raise OSError("Retrieval failed")
    path = Path(directory) / item.filename
    if path.stat().st_size != item.size_bytes:
        raise ValueError("Archive length changed")
    return path


def _station(key, path):
    """Exercise installed decoders and signed loading at an inland test point."""
    from gmeterpy.models import ocean_loading as loading

    # Synthetic Saharan sensor, well inland on each model's own wet mask.
    # No regional coastline or user-supplied station archive is needed.
    site = dict(
        point="Synthetic",
        latitude_deg=23.0,
        longitude_deg=12.0,
        height_above_sea_m=250,
        diagnostics=True,
        mass_policy="wet",
    )
    if key == "re14":
        # Exercise long-period constituents independently of the GOT transfer.
        from gmeterpy.models.ocean_loading._atlas import integrate_station
        from gmeterpy.models.ocean_loading._got55 import re14_grid

        result = integrate_station(
            [re14_grid(path)],
            model="RE14",
            recorded_elevation_m=None,
            coastline=None,
            local_shoreline=None,
            tide_gauge=None,
            local_radius_m=None,
            **site,
        )
    else:
        reader = {
            "eot20": loading.eot20_harmonics,
            "dtu23": loading.dtu23_harmonics,
            "got5.5": loading.got55_harmonics,
        }[key]
        result = reader(path, **site)
    return _controls(key, result)


def _controls(key, result):
    major = ("Q1", "O1", "P1", "K1", "N2", "M2", "S2", "K2")
    expected = {"re14": ("MM", "MF", "SSA"), "eot20": (*major, "MM", "MF")}.get(
        key, major
    )
    if result.constituents != expected:
        raise RuntimeError("Unexpected constituent set")
    for wave, coefficient, row in zip(
        expected, result.coefficients_uGal, result.diagnostics, strict=True
    ):
        # Match the wet-mass roundoff bound used in the regional controls.
        # This internal balance is not independent scientific validation.
        if (
            row.constituent != wave
            or not 0 < row.wet_fraction < 1
            or not abs(row.mass_residual_cm) < 1e-12
            or not cmath.isfinite(coefficient)
            or not cmath.isclose(
                row.gravity_uGal, coefficient, abs_tol=1e-12, rel_tol=0
            )
        ):
            raise ValueError("Inconsistent loading diagnostics")
    return {
        "constituents": len(expected),
        "max_mass_residual_cm": max(
            abs(r.mass_residual_cm) for r in result.diagnostics
        ),
    }


def _read(key, path):
    if key == "gshhg" or key.startswith("scar-"):
        from gmeterpy.models.ocean_loading._coastline import regional_land

        # Grounded marks from the documented ME and SYK examples.
        lat, lon = (
            (60.2172, 24.3958)
            if key == "gshhg"
            else (-69.0067347222222, 39.5856919444444)
        )
        contains, product = regional_land(path, lat, lon)
        if not contains(lon, lat):
            raise ValueError("Control point outside land mask")
        return {"shoreline_members": len(product.sources)}
    return _station(key, path)


def probe(key, mode):
    """Sample online first, then qualify fresh copies in isolated storage."""
    if mode not in {"daily", "weekly", "monthly", "candidate"}:
        raise ValueError("Unknown cadence")
    resource = inventory()[key]
    if resource["access"] == "manual":
        return {"levels": {}, "status": "manual"}
    item = _datasets().get(key)
    if key == "eot20":
        _eot_metadata(item)
        metadata = {
            "levels": {"L1": "passed", "L2": "unverified"},
            "metrics": {"declared_bytes": item.size_bytes},
        }
        if mode == "daily":
            return metadata
        if mode == "weekly":
            try:
                _sample(key, item)
            except TimeoutError:
                metadata["metrics"]["range_timeout"] = True
                metadata["status"] = "unavailable"
                return metadata
    else:
        _sample(key, item)
    levels = {"L1": "passed"}
    if item is None:
        return {"levels": levels, "status": "partial"}
    if key == "eot20" and mode in ("monthly", "candidate"):
        levels["L2"] = "unverified"
        metrics = {"declared_bytes": item.size_bytes}
    else:
        levels["L2"] = "passed"
        metrics = {"sample_bytes": _SAMPLE}
    result = {"levels": levels, "metrics": metrics}
    if mode in {"monthly", "candidate"}:
        with TemporaryDirectory() as directory:
            try:
                path = _fetch(key, item, directory)
            except PermissionError:
                return {**result, "status": "access"}
            except OSError:
                # Do not repeat a multi-gigabyte transfer in the same run.
                return {**result, "status": "unavailable"}
            except ValueError:
                levels["L3"] = "failed"
                return {**result, "status": "content"}
            levels["L2"] = "passed"
            levels["L3"] = "passed"
            metrics["archive_bytes"] = item.size_bytes
            try:
                metrics.update(_read(key, path))
            except (ValueError, RuntimeError, OSError):
                levels["L4"] = "failed"
                return {**result, "status": "format"}
            levels["L4"] = "passed"
    return result
