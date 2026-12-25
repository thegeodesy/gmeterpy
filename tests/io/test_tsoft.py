"""Read TSoft channel samples and their recorded epochs."""

import numpy as np
import pandas as pd

from gmeterpy.io import read_tsf


def test_read_tsf_missing_channel_samples(tmp_path):
    path = tmp_path / "station.tsf"
    path.write_text(
        """[TSF-file] v01.0
[TIMEFORMAT] DATETIME
[INCREMENT] 60
[CHANNELS]
X:1:Gravity
X:2:Pressure
[UNDETVAL] -999
[DATA]
2025 01 01 12 00 00 12.5 -999
2025 01 01 12 01 00 -999 1000
""",
        encoding="utf-8",
    )

    samples = read_tsf(path)

    expected = pd.DataFrame(
        {"Gravity": [12.5, np.nan], "Pressure": [np.nan, 1000.0], "dur": [60, 60]},
        index=pd.to_datetime(["2025-01-01 12:00:00", "2025-01-01 12:01:00"]),
    )
    pd.testing.assert_frame_equal(samples, expected)


def test_read_tsf_fractional_epoch_and_selected_channels(tmp_path):
    path = tmp_path / "station.tsf"
    path.write_text(
        """[TSF-file] v01.0
[TIMEFORMAT] DATETIMEFRAC
[INCREMENT] 1
[CHANNELS]
X:1:Gravity
X:2:Давление
[UNDETVAL] 0
[DATA]
2025 01 01 00 00 00 125 0 1013
""",
        encoding="cp1251",
    )

    samples = read_tsf(path, encoding="cp1251", channels=["Давление", "Gravity"])

    assert samples.index[0] == pd.Timestamp("2025-01-01 00:00:00.125")
    assert list(samples) == ["Давление", "Gravity"]
    assert samples["Давление"].item() == 1013
    assert np.isnan(samples["Gravity"].item())
