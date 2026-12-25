"""TSoft format reader."""

import re

import numpy as np
import pandas as pd

# possible tags in TSoft format
_TAGS = [
    "TSF-file",
    "TIMEFORMAT",
    "COUNTINFO",
    "INCREMENT",
    "CHANNELS",
    "UNITS",
    "UNDETVAL",
    "COMMENT",
    "DATA",
    "LABEL",
    "LININTERPOL",
    "CUBINTERPOL",
    "GAP",
    "STEP",
]


def read_tsf(filename, encoding="utf-8", channels=None):
    """Read a TSoft time series with its recorded epochs and channel names.

    Parameters
    ----------
    filename : str or path-like
        Text file with a CHANNELS block and either DATETIME samples or
        DATETIMEFRAC samples with an extra millisecond field.
    encoding : str, optional
        File encoding. Defaults to UTF-8. Use ``"cp1251"`` for gPhone
        exports written with that code page.
    channels : list of str, str or None, optional
        Keep these columns in the requested order. The default returns
        all channels and the sample interval column ``dur``. A single
        string selects one column as a Series.

    Returns
    -------
    pandas.DataFrame or pandas.Series
        One row per sample, indexed by time without a time zone or clock
        conversion. Names come from the third field of each channel
        description. Values retain the file units with UNDETVAL replaced
        by NaN. The ``dur`` column gives the INCREMENT in seconds.

    Raises
    ------
    OSError
        If the file cannot be opened.
    KeyError
        If a required block or requested channel is missing.
    ValueError
        If the time format is unsupported or a sample cannot be parsed.

    Examples
    --------
    >>> from pathlib import Path
    >>> from tempfile import TemporaryDirectory
    >>> from gmeterpy.io import read_tsf
    >>> with TemporaryDirectory() as folder:
    ...     path = Path(folder) / "station.tsf"
    ...     _ = path.write_text(
    ...         "[TSF-file] v01.0\\n[TIMEFORMAT] DATETIME\\n[INCREMENT] 60\\n"
    ...         "[CHANNELS]\\nX:1:Gravity\\n[UNDETVAL] -999\\n[DATA]\\n"
    ...         "2025 01 01 12 00 00 12.5\\n", encoding="utf-8"
    ...     )
    ...     gravity = read_tsf(path, channels="Gravity")
    >>> gravity.item()
    12.5
    """
    blocks = {}
    with open(filename, encoding=encoding) as file_object:
        for line in file_object:
            _block = re.search("|".join(_TAGS), line)
            if _block:
                tag = _block[0]
                blocks[tag] = []
                line = line.replace("[" + tag + "]", "")

            line = line.strip()

            if not line:
                continue

            blocks[tag].append(line)

    blocks["UNDETVAL"] = float(blocks["UNDETVAL"][0])
    blocks["TIMEFORMAT"] = str(blocks["TIMEFORMAT"][0])

    datetime_columns = ["year", "month", "day", "hour", "minute", "second"]
    if blocks["TIMEFORMAT"] == "DATETIMEFRAC":
        datetime_columns += ["ms"]
    elif blocks["TIMEFORMAT"] == "DATETIME":
        pass
    else:
        raise ValueError

    for idx, channel in enumerate(blocks["CHANNELS"]):
        blocks["CHANNELS"][idx] = channel.strip().split(":")

    data_columns = np.asarray(blocks["CHANNELS"])[:, 2]
    columns = datetime_columns + list(data_columns)

    data = np.asarray([line.split() for line in blocks["DATA"]])
    df = pd.DataFrame(data, columns=columns, dtype=float)
    time = pd.to_datetime(df[datetime_columns])

    # A missing-value marker such as zero can be a valid clock field.
    df = df.drop(columns=datetime_columns).replace(blocks["UNDETVAL"], np.nan)
    df.index = time

    blocks["INCREMENT"] = int(blocks["INCREMENT"][0])
    df["dur"] = blocks["INCREMENT"]

    if channels is not None:
        df = df[channels]

    return df
