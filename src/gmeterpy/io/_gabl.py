"""Versioned, data-only storage of GABL results.

Records use an explicit vocabulary. File contents never select an import,
a user callback or a path to open. The manifest preserves mapping order.
Numeric arrays are stored separately by digest, including their exact bits.
"""

import hashlib
import json
import math
import os
import tempfile
import zipfile
import zlib
from dataclasses import fields
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from uuid import UUID

import numpy as np
import pandas as pd
from thegeodesy import u
from thegeodesy.metrology import Quantity, QuantityState, SourceEffect, SourceRegistry
from thegeodesy.referencing import Epoch, epoch_record, restore_epoch

from gmeterpy import __version__
from gmeterpy.meters.gabl._height import HeightTransfer
from gmeterpy.meters.gabl._pressure import _Reading
from gmeterpy.meters.gabl._repeatability import RepeatabilityModel
from gmeterpy.meters.gabl._review import Decision
from gmeterpy.meters.gabl.calibration import CalibrationCertificate, CalibrationSchedule
from gmeterpy.meters.gabl.pressure import PressureSeries, _Alignment
from gmeterpy.meters.gabl.processing import OccupationResult
from gmeterpy.meters.gabl.revision import RevisionRecord
from gmeterpy.meters.gabl.state import FittedDrop, GABLFittedState
from gmeterpy.meters.gabl.uncertainty import GABLEstimate, UncertaintyInputs
from gmeterpy.models import Measurement, VerticalGravityProfile
from gmeterpy.models.ocean_loading import OceanLoadingDiagnostic, OceanLoadingHarmonics

from ._unit_text import legacy_record
from ._units import read_unit, unit_record

_VERSION = 6
# Fixed wire identifiers also cover the original versions 1–5.
# An internal class rename must not change the archive vocabulary.
_RECORDS = {
    "FittedDrop": FittedDrop,
    "GABLFittedState": GABLFittedState,
    "HeightTransfer": HeightTransfer,
    "VerticalGravityProfile": VerticalGravityProfile,
    "OceanLoadingHarmonics": OceanLoadingHarmonics,
    "OceanLoadingDiagnostic": OceanLoadingDiagnostic,
    "SourceEffect": SourceEffect,
    "QuantityState": QuantityState,
    "GABLEstimate": GABLEstimate,
    "UncertaintyInputs": UncertaintyInputs,
    "RepeatabilityModel": RepeatabilityModel,
    "CalibrationCertificate": CalibrationCertificate,
    "CalibrationSchedule": CalibrationSchedule,
    "Decision": Decision,
    "RevisionRecord": RevisionRecord,
    "_Reading": _Reading,
    "_Alignment": _Alignment,
}
_RECORD_NAMES = {cls: code for code, cls in _RECORDS.items()}
# Only plain numeric, Boolean and date/time buffers are stored as raw bytes.
_DTYPES = {
    np.dtype(prefix + name).str
    for prefix in ("<", ">")
    for name in (
        "?",
        "u1",
        "u2",
        "u4",
        "u8",
        "i1",
        "i2",
        "i4",
        "i8",
        "f4",
        "f8",
        "c8",
        "c16",
        "M8[s]",
        "M8[ms]",
        "M8[us]",
        "M8[ns]",
    )
}


def _digest(data):
    return hashlib.sha256(data).hexdigest()


@lru_cache(maxsize=128)
def _legacy_unit(name):
    """Interpret display strings only when opening archives from versions 1–3."""
    return read_unit(legacy_record(name))


class _Writer:
    def __init__(self, archive):
        self.archive = archive
        self.blocks = set()
        self.certificates = {}

    def _array(self, array):
        if np.any(getattr(array, "mask", False)):
            raise ValueError("Cannot discard a mask in a GABL archive")
        if array.dtype.str not in _DTYPES or array.ndim > 3:
            raise TypeError(f"Unsupported GABL array {array.dtype} {array.shape}")
        data = np.asarray(array).tobytes(order="C")
        digest = _digest(data)
        if digest not in self.blocks:
            self.archive.writestr("arrays/" + digest, data)
            self.blocks.add(digest)
        return ["array", array.dtype.str, array.shape, digest]

    def _column(self, series):
        values = series.to_numpy()
        if isinstance(series.dtype, pd.DatetimeTZDtype):
            return ["timestamps", self.pack(pd.DatetimeIndex(series))]
        if values.dtype.kind == "O":
            if str(series.dtype) not in ("object", "str", "string"):
                raise TypeError(f"Unsupported GABL column type {series.dtype}")
            return ["objects", str(series.dtype), self.pack(series.tolist())]
        return self._array(values)

    def pack(self, value):
        if value is None or isinstance(value, (str, bool, int)):
            return value
        if value is pd.NA:
            return ["na"]
        if value is pd.NaT:
            return ["nat"]
        if isinstance(value, Quantity):
            return ["uncertain", self.pack(QuantityState.capture(value))]
        if isinstance(value, PressureSeries):
            return [
                "pressure",
                epoch_record(value.time),
                self.pack(value.pressure),
                self.pack(value.sample_ids),
                value.reference,
            ]
        if isinstance(value, CalibrationCertificate):
            # Each applied certificate is also referenced once per drop.
            if value in self.certificates:
                return ["issue", self.certificates[value]]
            self.certificates[value] = len(self.certificates)
        if isinstance(value, Measurement):
            return ["measurement", self.pack(value.quantity), self.pack(value.metadata)]
        if isinstance(value, u.Quantity):
            return ["physical", unit_record(value.units), self._array(value.magnitude)]
        if isinstance(value, u.Unit):
            return ["unit", unit_record(value)]
        if isinstance(value, np.ndarray):
            return self._array(value)
        if isinstance(value, np.datetime64):
            return ["instant", self._array(np.asarray(value))]
        if isinstance(value, np.generic):
            return self.pack(value.item())
        if isinstance(value, float):
            return value if math.isfinite(value) else ["float", str(value)]
        if isinstance(value, complex):
            return ["complex", self.pack(value.real), self.pack(value.imag)]
        if isinstance(value, UUID):
            return ["uuid", value.hex]
        if isinstance(value, pd.Timestamp):
            return [
                "epoch",
                value.isoformat(),
                value.unit,
                str(value.tz) if value.tz else None,
            ]
        if isinstance(value, datetime):
            return ["timestamp", value.isoformat()]
        if isinstance(value, pd.RangeIndex):
            return ["range", value.start, value.stop, value.step, value.name]
        if isinstance(value, pd.DatetimeIndex):
            return [
                "epochs",
                self._array(value.asi8),
                value.unit,
                str(value.tz) if value.tz else None,
                value.name,
                value.freqstr,
            ]
        if isinstance(value, pd.MultiIndex):
            return [
                "levels",
                [self.pack(value.get_level_values(i)) for i in range(value.nlevels)],
            ]
        if isinstance(value, pd.Index):
            return ["index", self._column(value), value.name]
        if isinstance(value, pd.DataFrame):
            if not value.columns.is_unique or not all(
                isinstance(k, str) for k in value
            ):
                raise ValueError("Expected unique named GABL columns")
            return [
                "frame",
                self.pack(value.index),
                [[k, self._column(col)] for k, col in value.items()],
                self.pack(value.attrs),
            ]
        if isinstance(value, pd.Series):
            return [
                "series",
                self.pack(value.index),
                self._column(value),
                value.name,
                self.pack(value.attrs),
            ]
        if isinstance(value, OccupationResult):
            return ["occupation", self.pack(tuple(value))]
        if type(value) in _RECORD_NAMES:
            record = {f.name: getattr(value, f.name) for f in fields(value)}
            return ["record", _RECORD_NAMES[type(value)], self.pack(record)]
        if isinstance(value, dict):
            return ["mapping", [[self.pack(k), self.pack(v)] for k, v in value.items()]]
        if isinstance(value, (tuple, list)):
            return [
                "tuple" if isinstance(value, tuple) else "list",
                [self.pack(x) for x in value],
            ]
        raise TypeError(f"Unsupported GABL archive value {type(value).__name__}")


class _Reader:
    def __init__(self, archive, sources, version):
        self.version = version
        self.archive = archive
        self.blocks = set()
        self.sources = sources
        self.certificates = []

    def _array(self, dtype, shape, digest):
        if (
            dtype not in _DTYPES
            or len(shape) > 3
            or any(type(n) is not int or n < 0 for n in shape)
            or not isinstance(digest, str)
            or len(digest) != 64
        ):
            raise ValueError("Invalid GABL array descriptor")
        dtype = np.dtype(dtype)
        member = self.archive.getinfo("arrays/" + digest)
        if math.prod(shape) * dtype.itemsize != member.file_size:
            raise ValueError("GABL array length mismatch")
        raw = self.archive.read(member)
        if _digest(raw) != digest:
            raise ValueError("GABL array checksum mismatch")
        self.blocks.add(member.filename)
        return np.frombuffer(raw, dtype=dtype).reshape(shape).copy()

    def unpack(self, item):
        if not isinstance(item, list):
            if item is None or isinstance(item, (bool, int, float, str)):
                return item
            raise ValueError("Unknown GABL value")
        kind, *args = item
        match kind:
            case "uncertain":
                record = self.unpack(args[0])
                if not isinstance(record, QuantityState):
                    raise ValueError("Invalid uncertainty record")
                return record.restore(self.sources)
            case "pressure":
                if self.version >= 6:
                    record, pressure, ids, reference = args
                    time = restore_epoch(record)
                else:
                    # The original display format did not affect the split JD.
                    first, second, scale, _fmt, precision, pressure, ids, reference = (
                        args
                    )
                    time = Epoch(
                        self.unpack(first),
                        self.unpack(second),
                        scale=scale,
                        precision=precision,
                    )
                return PressureSeries(
                    time,
                    self.unpack(pressure),
                    sample_ids=self.unpack(ids),
                    reference=reference,
                )
            case "issue":
                if type(args[0]) is not int or args[0] < 0:
                    raise ValueError("Invalid certificate index")
                return self.certificates[args[0]]
            case "na":
                return pd.NA
            case "nat":
                return pd.NaT
            case "float":
                return {"nan": np.nan, "inf": np.inf, "-inf": -np.inf}[args[0]]
            case "complex":
                return complex(*map(self.unpack, args))
            case "uuid":
                return UUID(hex=args[0])
            case "timestamp":
                return pd.Timestamp(args[0])
            case "epoch":
                iso, resolution, zone = args
                epoch = pd.Timestamp(iso).as_unit(resolution)
                return epoch if zone is None else epoch.tz_convert(zone)
            case "instant":
                return self.unpack(args[0])[()]
            case "unit":
                (unit,) = args
                return read_unit(unit) if self.version >= 4 else _legacy_unit(unit)
            case "physical":
                if self.version >= 4:
                    unit, data = args
                    return u.Quantity(self.unpack(data), read_unit(unit))
                unit, data, meta = args
                quantity = u.Quantity(self.unpack(data), _legacy_unit(unit))
                return (
                    quantity
                    if meta is None
                    else Measurement(quantity, self.unpack(meta))
                )
            case "measurement" if self.version >= 4:
                physical, metadata = args
                return Measurement(self.unpack(physical), self.unpack(metadata))
            case "array":
                return self._array(*args)
            case "objects":
                dtype, items = args
                if dtype not in ("object", "str", "string"):
                    raise ValueError("Unsupported GABL column type")
                values = self.unpack(items)
                if dtype == "object":
                    array = np.empty(len(values), dtype=object)
                    array[:] = values
                    return array
                return pd.array(values, dtype=dtype)
            case "timestamps":
                return self.unpack(args[0])
            case "range":
                start, stop, step, name = args
                return pd.RangeIndex(start, stop, step, name=name)
            case "epochs":
                ticks, unit, zone, name, frequency = args
                if unit not in ("s", "ms", "us", "ns"):
                    raise ValueError("Invalid epoch resolution")
                values = self.unpack(ticks).astype(f"datetime64[{unit}]")
                index = pd.DatetimeIndex(values, name=name)
                if zone is not None:
                    index = index.tz_localize("UTC").tz_convert(zone)
                if frequency is not None:
                    index.freq = frequency
                return index
            case "levels":
                return pd.MultiIndex.from_arrays([self.unpack(x) for x in args[0]])
            case "index":
                values = self.unpack(args[0])
                return pd.Index(
                    values, dtype=values.dtype, name=args[1], tupleize_cols=False
                )
            case "frame":
                index, columns, attrs = args
                index = self.unpack(index)
                data = {}
                for key, col in columns:
                    values = self.unpack(col)
                    data[key] = pd.Series(values, dtype=values.dtype, index=index)
                if len(columns) != len(data):
                    raise ValueError("Duplicate GABL columns")
                frame = pd.DataFrame(data, index=index)
                frame.attrs = self.unpack(attrs)
                return frame
            case "series":
                index, values, name, attrs = args
                values = self.unpack(values)
                series = pd.Series(
                    values, dtype=values.dtype, index=self.unpack(index), name=name
                )
                series.attrs = self.unpack(attrs)
                return series
            case "occupation":
                return OccupationResult(*self.unpack(args[0]))
            case "record":
                cls = _RECORDS[args[0]]
                values = self.unpack(args[1])
                if self.version < 5 and cls is QuantityState:
                    # Earlier quantities record responses in the saved unit only.
                    if "origin" in values:
                        raise ValueError("Unexpected conversion origin in legacy state")
                    values["origin"] = None
                if self.version < 3 and cls is UncertaintyInputs:
                    if "repeatability" in values:
                        raise ValueError("Unexpected repeatability in legacy inputs")
                    values["repeatability"] = None
                if self.version == 1 and cls is FittedDrop:
                    # Earlier files lack the crossings outside the fit window.
                    values["observation_id"] = None
                if set(values) != {f.name for f in fields(cls)}:
                    raise ValueError(f"Incomplete {cls.__name__} record")
                if cls is VerticalGravityProfile:
                    key = values.pop("_source_id")
                    if not isinstance(key, UUID):
                        raise ValueError("Invalid profile identity")
                    profile = cls(**values)
                    object.__setattr__(profile, "_source_id", key)
                    return profile
                record = cls(**values)
                if cls is CalibrationCertificate:
                    self.certificates.append(record)
                return record
            case "mapping":
                data = {self.unpack(key): self.unpack(value) for key, value in args[0]}
                if len(data) != len(args[0]):
                    raise ValueError("Duplicate GABL mapping keys")
                return data
            case "tuple":
                return tuple(map(self.unpack, args[0]))
            case "list":
                return list(map(self.unpack, args[0]))
            case _:
                raise ValueError(f"Unsupported GABL record {kind!r}")


def save(path, kind, value, *, overwrite):
    """Publish a complete sibling file atomically, preserving an earlier result."""
    if not isinstance(overwrite, bool):
        raise TypeError("overwrite must be a boolean")
    target = Path(path)
    if not overwrite and target.exists():
        raise FileExistsError(target)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with temporary.open("wb") as stream:
            with zipfile.ZipFile(
                stream, "w", zipfile.ZIP_DEFLATED, compresslevel=1
            ) as archive:
                manifest = {
                    "format": "gmeterpy.gabl",
                    "version": _VERSION,
                    "gmeterpy": __version__,
                    "kind": kind,
                    "state": _Writer(archive).pack(value),
                }
                raw = json.dumps(
                    manifest, allow_nan=False, separators=(",", ":")
                ).encode()
                archive.writestr("manifest.json", raw)
                archive.writestr("manifest.sha256", _digest(raw))
            stream.flush()
            os.fsync(stream.fileno())
        if overwrite:
            os.replace(temporary, target)
        else:
            os.link(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def load(path, kind, *, sources=None):
    """Read a self-contained result without extracting archive members."""
    try:
        with zipfile.ZipFile(path) as archive:
            names = set(archive.namelist())
            if len(names) != len(archive.filelist):
                raise ValueError("Duplicate GABL archive member")
            raw = archive.read("manifest.json")
            if archive.read("manifest.sha256") != _digest(raw).encode():
                raise ValueError("GABL manifest checksum mismatch")
            manifest = json.loads(raw)
            if manifest["format"] != "gmeterpy.gabl" or manifest["kind"] != kind:
                raise ValueError(f"Expected a GABL {kind} archive")
            version = manifest["version"]
            if type(version) is not int or version not in (1, 2, 3, 4, 5, _VERSION):
                raise ValueError("Unsupported GABL archive version")
            reader = _Reader(
                archive, SourceRegistry() if sources is None else sources, version
            )
            state = reader.unpack(manifest["state"])
            if names != reader.blocks | {"manifest.json", "manifest.sha256"}:
                raise ValueError("Unexpected GABL archive members")
            return state
    except (
        zipfile.BadZipFile,
        zlib.error,
        KeyError,
        IndexError,
        TypeError,
        AttributeError,
        OverflowError,
    ) as exc:
        raise ValueError("Invalid or incomplete GABL archive") from exc
