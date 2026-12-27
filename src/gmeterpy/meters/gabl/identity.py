"""Recognize repeated use of the same observed GABL trajectories."""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from re import fullmatch

import numpy as np
import pandas as pd


def _fingerprint(time, distance, clock):
    """Hash a clock label and paired SI crossings before fitting or trimming."""
    epoch = pd.Timestamp(clock)
    if pd.isna(epoch):
        return None
    if epoch.tz is not None:
        epoch = epoch.tz_convert("UTC").tz_localize(None)
    digest = sha256(b"GABL crossings 1\0")
    digest.update(epoch.isoformat(timespec="nanoseconds").encode("ascii"))
    for samples in (time, distance):
        values = np.asarray(samples, dtype="<f8")
        digest.update(values.size.to_bytes(8, "little"))
        digest.update(values.tobytes())
    return digest.hexdigest()


def _observation_id(drop):
    if hasattr(drop, "_gabl_observation_id"):
        return drop._gabl_observation_id
    return _fingerprint(drop.time, drop.distance, (drop._meta or {}).get("time"))


def _check_id(value):
    if value is not None and (
        not isinstance(value, str) or not fullmatch("[0-9a-f]{64}", value)
    ):
        raise ValueError("Invalid GABL observation fingerprint")


@dataclass(frozen=True, slots=True)
class GABLAcquisition:
    """Original observations in one occupation or a subset of it.

    Attributes
    ----------
    drop_ids : tuple
        Local (session, series, number) keys in inventory order.
    observation_ids : tuple
        Corresponding SHA-256 fingerprints including rejected drops.
        A missing fingerprint (None) means the original acquisition
        cannot be established from this record.

    Notes
    -----
    For native recordings each fingerprint uses the instrument clock
    label before conversion to UTC and all decoded elapsed seconds and
    downward distances in metres before fitting. For manually constructed
    drops the supplied time is used (aware epochs are converted to UTC).
    The fingerprint excludes file paths, local labels and processing
    choices. A match warns of reused evidence. Different encodings,
    altered samples or changed clock labels can defeat this check.
    Independence still requires the field record.
    """

    drop_ids: tuple
    observation_ids: tuple[str | None, ...]

    def __post_init__(self):
        object.__setattr__(self, "drop_ids", tuple(self.drop_ids))
        object.__setattr__(self, "observation_ids", tuple(self.observation_ids))
        if len(self.drop_ids) != len(self.observation_ids):
            raise ValueError("Expected one fingerprint per GABL drop")
        for value in self.observation_ids:
            _check_id(value)

    @property
    def duplicates(self) -> frozenset[str]:
        """Repeated fingerprints within this acquisition, ignoring missing IDs."""
        counts = Counter(self.observation_ids)
        return frozenset(key for key, n in counts.items() if key is not None and n > 1)

    @property
    def id(self) -> str | None:
        """Order-independent digest of all drops, or None for incomplete evidence."""
        if not self.observation_ids or None in self.observation_ids:
            return None
        digest = sha256(b"GABL acquisition 1\0")
        for value in sorted(self.observation_ids):
            digest.update(bytes.fromhex(value))
        return digest.hexdigest()

    def overlap(self, other: "GABLAcquisition") -> frozenset[str]:
        """Identify observations shared with another acquisition.

        Parameters
        ----------
        other : GABLAcquisition
            Original observations of a second occupation or selection.

        Returns
        -------
        frozenset of str
            Shared fingerprints, regardless of local naming and screening.

        Raises
        ------
        ValueError
            If either acquisition lacks full observation provenance.
        """
        if self.id is None or other.id is None:
            raise ValueError("Incomplete GABL observation provenance")
        return frozenset(self.observation_ids).intersection(other.observation_ids)
