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


def read_vertical_covariance(path, *, kind):
    """Read a labelled covariance matrix for a vertical survey.

    Parameters
    ----------
    path : path-like or file-like
        UTF-8 JSON with keys and covariance_ugal2. Keys specify both
        matrix axes in order. Values are covariances in µGal² regardless
        of the survey CSV units. Standard errors are never inferred.
    kind : {'level', 'tie'}
        For levels, each key is [run, height_mm] or
        [[campaign, run], height_mm] with string identifiers and numeric
        upward heights in millimetres. For ties use string tie IDs or
        one-based integer record numbers when no IDs were supplied.

    Returns
    -------
    pandas.DataFrame
        Symmetric covariance in µGal² with unique, matching axes.
        Survey validation checks correspondence with the observations.

    Raises
    ------
    ValueError
        For invalid labels, shape, nonfinite entries, asymmetry or
        negative eigenvalues beyond numerical roundoff.

    Examples
    --------
    >>> from io import StringIO
    >>> data = StringIO('{"keys":["A","B"],"covariance_ugal2":[[4,1],[1,2]]}')
    >>> float(read_vertical_covariance(data, kind="tie").at["A","B"])
    1.0
    """
    import json
    from pathlib import Path

    if kind not in ("level", "tie"):
        raise ValueError("Expected level or tie covariance")
    raw = path.read() if hasattr(path, "read") else Path(path).read_bytes()
    data = json.loads(raw)
    if not isinstance(data, dict) or set(data) != {"keys", "covariance_ugal2"}:
        raise ValueError("Supply keys and covariance_ugal2")
    keys = data["keys"]
    if not isinstance(keys, list) or not keys:
        raise ValueError("Supply a nonempty list of covariance keys")

    def identifier(value):
        return isinstance(value, str) and bool(value.strip())

    def number(value):
        return type(value) in (int, float)

    labels = []
    for key in keys:
        if kind == "tie":
            if not (identifier(key) or (type(key) is int and key > 0)):
                raise ValueError("Expected tie ID or positive record number")
            labels.append(key)
        else:
            if (
                not isinstance(key, list)
                or len(key) != 2
                or not number(key[1])
                or not np.isfinite(float(key[1]))
            ):
                raise ValueError("Expected [run, height_mm] level key")
            run, height = key
            if isinstance(run, list) and len(run) == 2 and all(map(identifier, run)):
                run = tuple(run)
            elif not identifier(run):
                raise ValueError("Expected run or [campaign, run]")
            labels.append((run, float(height)))
    if len(set(labels)) != len(labels):
        raise ValueError("Duplicate covariance key")
    values = data["covariance_ugal2"]
    n = len(keys)
    if (
        not isinstance(values, list)
        or len(values) != n
        or any(
            not isinstance(row, list) or len(row) != n or not all(map(number, row))
            for row in values
        )
    ):
        raise ValueError("Expected a square numeric covariance matching the keys")
    matrix = np.asarray(values, dtype=float)
    if not np.isfinite(matrix).all() or not np.array_equal(matrix, matrix.T):
        raise ValueError("Expected a finite symmetric covariance")
    # Backward error for a dense symmetric eigensolve scales with n and norm.
    eigenvalues = np.linalg.eigvalsh(matrix)
    if (
        np.any(matrix.diagonal() < 0)
        or eigenvalues[0] < -n * np.finfo(float).eps * abs(eigenvalues).max()
    ):
        raise ValueError("Expected positive semidefinite covariance")
    index = pd.Index(labels, tupleize_cols=False)
    return pd.DataFrame(matrix, index=index, columns=index)
