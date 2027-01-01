"""Persist the origin of the ocean correction used in a GABL occupation."""

import json
from hashlib import file_digest
from ntpath import basename
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd

from gmeterpy import __version__
from gmeterpy.io.prolet import _prolet_source

from . import corrections


def _input_labels(digests):
    """Keep input names without copying local directories into reports."""
    labels = {}
    for key, digest in digests.items():
        # ntpath also recognises POSIX separators. Two source directories
        # can contain different inputs under the same filename.
        name = basename(key) or "input"
        label = name
        suffix = 2
        while label in labels:
            label = f"{name} ({suffix})"
            suffix += 1
        labels[label] = digest
    return labels


def _source(project, name):
    """Identify the active correction, even when an inactive column remains."""
    if name not in project.corrections:
        return {"source": "omitted"}

    provider, _ = project.corrections[name]
    if provider is corrections.ocean_loading:
        metadata = project.metadata(name)
        origin = "blq" if "blq" in metadata["source_sha256"] else "harmonics"
        for key in ("source_sha256", "declared_sha256"):
            if key in metadata:
                metadata[key] = _input_labels(metadata[key])
        return {"source": origin, **metadata}

    if provider is corrections.solid_earth_tide:
        return {"source": "pygtide"}

    # Interpolation produces a numeric column. The registered samples
    # retain the component and the digest captured when reading PROLET.
    record = _prolet_source(provider) if isinstance(provider, pd.Series) else None
    if record is not None:
        result = {
            "source": "prolet",
            "component": record["component"],
            "source_sha256": {"prolet": record["sha256"]},
            "interpolation": "linear in time",
        }
        if record["component"] == "body":
            result["ocean_loading"] = record.get("ocean_loading", "unknown")
        return result

    return {"source": "supplied"}


def ocean_source(project):
    """Describe the current ocean loading solution and its inputs."""
    epochs = project.index
    if epochs.tz is not None:
        epochs = epochs.tz_convert(None)

    report = {
        "schema_version": 1,
        "gmeterpy_version": __version__,
        "correction": "c_ocean",
        "unit": str(project.units.get("g", "uGal")),
        "sign": "additive to downward-positive gravity",
        "time_scale": "UTC",
        "instrument_minus_utc_hours": project.meta.get("instrument_minus_utc_hours"),
        "first_drop_utc": epochs.min().isoformat() + "Z",
        "last_drop_utc": epochs.max().isoformat() + "Z",
        "drop_count": len(epochs),
        "body_tide": _source(project, "c_tide"),
        **_source(project, "c_ocean"),
    }

    if project.height_profile is not None:
        profile = project.height_profile
        report["height_transfer"] = {
            "station": profile.station,
            "height_datum": profile.height_datum,
            "reference_height_m": project._transfer.target_m,
            "profile_range_m": profile.height_range,
            "coefficients_uGal_ascending_powers_of_m": profile.coefficients,
            "allow_extrapolation": project._transfer.allow_extrapolation,
        }

    return report


def write_ocean_report(project):
    """Link the active ocean loading solution to the current text reports."""
    files = ["drops.txt", "set.txt", "azimuths.txt", "final.txt"]
    if project._set._seances is not None:
        files.append("seances.txt")
    write_source(ocean_source(project), files, "ocean_loading.json")


def write_source(report, files, filename):
    """Link the ocean source to the emitted reduction tables."""
    hashes = {}
    for name in files:
        with open(name, "rb") as stream:
            hashes[name] = file_digest(stream, "sha256").hexdigest()
    report = {**report, "reports_sha256": hashes}

    # Publish only complete JSON. On a rerun, even an omitted correction
    # must replace the preceding station solution.
    target = Path(filename)
    with NamedTemporaryFile(
        "w", dir=target.parent, encoding="utf-8", delete_on_close=False
    ) as stream:
        json.dump(report, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")
        stream.close()
        Path(stream.name).replace(target)
