"""Probe ocean loading resources without touching the user's model cache."""

import cmath
import json
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from thegeodesy.data import probes
from thegeodesy.data.monitoring import Resource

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

# Accept only independently reviewed complex corrections at the station
# below. Never derive expected values from this run or the tested model.
_STATION_REFERENCES = {}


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
        resources[key] = Resource(
            project=PROJECT,
            adapter="loading-2",
            provider=_PROVIDERS[key],
            edition=item.filename,
            url=item.url,
            size_bytes=item.size_bytes,
            sha256=item.sha256,
            capability="loading",
            reference=_STATION_REFERENCES.get(key),
            controls={
                "control": "grounded_mark"
                if key == "gshhg" or key.startswith("scar-")
                else "station_reference"
            },
            budget_bytes=item.size_bytes + _SAMPLE + (262145 if key == "eot20" else 0),
            catalogue=_SEANOE if key == "eot20" else None,
            full=4,
            gates=((5, 5),),
        )
    resources["fes2022b.discovery"] = Resource(
        project=PROJECT,
        adapter="aviso-2",
        provider="AVISO",
        edition="FES2022b",
        url=_FES,
        capability="discovery",
        budget_bytes=_SAMPLE,
        reason="Discovery only",
    )
    resources["fes2022b"] = Resource(
        project=PROJECT,
        adapter="aviso-2",
        provider="AVISO",
        edition="FES2022b",
        access="manual",
        capability="manual",
        budget_bytes=0,
        gates=((5, 5),),
        reason="Requires AVISO registration and separate licence review",
    )
    return resources


def _eot_metadata(item):
    """Match the corrected EOT20 distribution to its HTTP attachment headers.

    SEANOE may stall on byte ranges for this 2.33 GB archive. A catalogue
    and HEAD match confirms reachability only. The monthly job still uses
    the installed downloader to verify the complete SHA-256.
    """
    _, raw = probes.discover(
        _SEANOE, project="gMeterPy", max_bytes=262144, complete=True
    )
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
    headers = probes.metadata(item.url, project="gMeterPy")
    disposition = headers.get("Content-Disposition", "")
    if headers.get("Content-Length") != str(item.size_bytes) or not re.fullmatch(
        r'attachment;\s*filename=(?:85762\.zip|"85762\.zip")', disposition, re.I
    ):
        raise ValueError("EOT20 attachment changed")


def _sample(key, item):
    if not item:
        _, data = probes.discover(_FES, project="gMeterPy", max_bytes=_SAMPLE)
        if b"html" not in data.lower() or b"login" in data.lower():
            raise RuntimeError("Unexpected discovery document")
        return
    data = probes.sample(
        item.url, project="gMeterPy", max_bytes=_SAMPLE, size=item.size_bytes
    )
    if key == "re14":
        valid = data[257:262] == b"ustar"
    else:
        valid = data.startswith(b"\x1f\x8b" if key == "got5.5" else b"PK\x03\x04")
    if not valid:
        raise RuntimeError("Unexpected archive signature")


# Run the installed acquisition API with a process-level file-size limit.
_FETCH = """
import resource
import sys
from thegeodesy.data.monitoring import transfer_exit
from gmeterpy.io.resources import fetch
limit = int(sys.argv[1])
resource.setrlimit(resource.RLIMIT_FSIZE, (limit, limit))
sys.exit(transfer_exit(lambda: fetch(sys.argv[2],cache_dir=sys.argv[3])))
"""


def _fetch(key, item, directory):
    try:
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                _FETCH,
                str(item.size_bytes),
                key,
                directory,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=900,
            check=False,
        )
    except subprocess.TimeoutExpired:
        raise OSError("Transfer timed out") from None
    from thegeodesy.data.monitoring import check_transfer

    check_transfer(result.returncode)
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
    metrics = _controls(key, result)
    metrics.update(_prediction(key, result))
    if key in _STATION_REFERENCES:
        metrics.update(_reference(key, result, _STATION_REFERENCES[key]))
    return metrics


class PredictionFailure(ValueError):
    """A decoded harmonic fails its independent solar argument control."""


def _reference(key, result, record):
    """Compare the full complex spectrum in microgal with a reviewed control."""
    import math

    limit = record["absolute_uGal"]
    if (
        record["archive_sha256"] != _datasets()[key].sha256
        or not record["source"]
        or not math.isfinite(limit)
        or limit <= 0
        or set(record["coefficients"]) != set(result.constituents)
    ):
        raise PredictionFailure("Invalid station reference")
    errors = []
    for wave, actual in zip(result.constituents, result.coefficients_uGal, strict=True):
        real, imaginary = record["coefficients"][wave]
        error = abs(actual - complex(real, imaginary))
        if not error <= limit:
            raise PredictionFailure("Station coefficient differs")
        errors.append(error)
    return dict(
        control="station_reference", max_error_uGal=max(errors), tolerance_uGal=limit
    )


def _prediction(key, result):
    from dataclasses import replace

    import numpy as np
    from thegeodesy import u
    from thegeodesy.referencing import Epoch

    from gmeterpy.models.ocean_loading import ocean_loading

    # Solar terms have no nodal modulation. Check the correction sign and
    # epoch argument separately from the atlas convolution.
    if key == "re14":
        wave = "SSA"
        epochs = Epoch.from_iso(["2000-01-01T11:58:55.816"], scale="utc")
        phase = np.deg2rad(
            [2 * 280.4662556]
        )  # ASTRO5 mean solar longitude at TT J2000.
    else:
        wave = "S2"
        epochs = Epoch.from_iso(
            ["2020-06-01T03:00:00", "2020-06-02T00:00:00"], scale="utc"
        )
        dut1 = np.interp(
            epochs.mjd, [59001, 59002], [-0.2546473, -0.2552647]
        )  # C04 seconds
        phase = 4 * np.pi * ((epochs.mjd + dut1 / 86400) % 1)
    z = result.coefficients_uGal[result.constituents.index(wave)]
    station = replace(
        result, constituents=(wave,), coefficients_uGal=(z,), diagnostics=()
    )
    actual = ocean_loading(epochs, station).quantity.m_as(u.uGal)
    residual = float(np.max(np.abs(actual + np.real(z * np.exp(1j * phase)))))
    # Roundoff from the double-precision MJD day fraction, scaled by amplitude.
    if not abs(z) > 0 or not residual <= 2e-10 * max(1, abs(z)):
        raise PredictionFailure("Signed solar correction failed")
    return {"control": wave, "prediction_error_uGal": residual}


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
        return {
            "levels": {**levels, "L2": "passed"},
            "metrics": {"discovery_only": True},
        }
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
            metrics.update(bytes=item.size_bytes, sha256=item.sha256)
            try:
                metrics.update(_read(key, path))
            except PredictionFailure:
                levels.update(L4="passed", L5="failed")
                return {**result, "status": "failed"}
            except (ValueError, RuntimeError, OSError):
                levels["L4"] = "failed"
                return {**result, "status": "format"}
            levels["L4"] = "passed"
            if (
                "shoreline_members" in metrics
                or metrics.get("control") == "station_reference"
            ):
                levels["L5"] = "passed"
                metrics.setdefault("control", "grounded_mark")
    return result
