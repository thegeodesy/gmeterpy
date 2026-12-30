"""CSV input for vertical gravity differences."""

import numpy as np
import pandas as pd


def read_vertical_ties(path, *, columns=None, height_unit=None, gravity_unit="uGal"):
    """Read directed differences without discarding redundant observations.

    Parameters
    ----------
    path : path-like or file-like
        CSV with a header. Recognises Sochi and Aboa columns.
    columns : mapping, optional
        Map runn, level_1, level_2, delta_g and optionally campaign_id,
        station or tie_id to source column names. Unmapped fields retain
        their input names. Heights increase upwards from a common mark.
    height_unit : {'mm', 'cm', 'm'}, optional
        Defaults to metres for Aboa headers and millimetres otherwise.
    gravity_unit : {'uGal', 'mGal'}, optional
        Unit of downward gravity at the second level minus the first.

    Returns
    -------
    pandas.DataFrame
        Heights in mm and differences in µGal, indexed by tie_id or
        one-based data record. Each level is identified by runn and
        height. With campaigns, runn is a (campaign, set) pair.
        Original fields are retained in the input units under raw_*.

    Raises
    ------
    ValueError
        For unknown units, incomplete fields or ambiguous identities.

    Examples
    --------
    >>> from io import StringIO
    >>> rows = read_vertical_ties(StringIO("runn,level_1,level_2,delta_g\\n01,0,100,-30"))
    >>> rows.runn.iloc[0]
    '01'
    """
    # Read the header as data so duplicate column names cannot be silently renamed.
    data = pd.read_csv(path, header=None, dtype=str, keep_default_na=False)
    raw = data.iloc[1:].copy()
    raw.columns = data.iloc[0].str.strip()
    if not raw.columns.is_unique or "" in raw.columns:
        raise ValueError("Expected distinct nonempty survey headers")
    aboa = {
        "runn": "set_id",
        "level_1": "lower_height_m",
        "level_2": "upper_height_m",
        "delta_g": "gravity_difference_ugal",
    }
    mapping = {key: key for key in aboa}
    if set(aboa.values()) <= set(raw):
        mapping.update(aboa)
        if height_unit is None:
            height_unit = "m"
    mapping.update(columns or {})
    if set(mapping) - {*aboa, "campaign_id", "station", "tie_id"}:
        raise ValueError("Unknown vertical survey field")
    if (
        raw.empty
        or not set(mapping.values()) <= set(raw)
        or len(set(mapping.values())) != len(mapping)
    ):
        raise ValueError("Check survey columns and data records")
    if height_unit not in (None, "mm", "cm", "m") or gravity_unit not in (
        "uGal",
        "mGal",
    ):
        raise ValueError("Check height and gravity units")
    rows = raw.add_prefix("raw_")
    rows["source_record"] = np.arange(1, len(raw) + 1)
    for key in (*mapping, "campaign_id", "station", "tie_id"):
        name = mapping.get(key, key)
        if name in raw:
            rows[key] = raw[name].str.strip()
            if rows[key].eq("").any():
                raise ValueError(f"Missing {key}")
    if "campaign_id" in rows:
        rows["runn"] = list(zip(rows.campaign_id, rows.runn, strict=True))
    scale = {None: 1, "mm": 1, "cm": 10, "m": 1000}[height_unit]
    for key, factor in (
        ("level_1", scale),
        ("level_2", scale),
        ("delta_g", 1000 if gravity_unit == "mGal" else 1),
    ):
        rows[key] = pd.to_numeric(rows[key]) * factor
        if not np.isfinite(rows[key]).all():
            raise ValueError(f"Expected finite {key}")
    rows.index = pd.Index(rows.get("tie_id", rows.source_record), name="observation")
    if not rows.index.is_unique:
        raise ValueError("Duplicate tie ID")
    rows.attrs.update(
        columns=mapping, height_unit=height_unit or "mm", gravity_unit=gravity_unit
    )
    return rows
