"""Exercise the text conversion, historical robust fit and plot together."""

import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import rc_context

from gmeterpy.cli import loop, scx2
from gmeterpy.core.relative import RelativeReadings, Ties
from gmeterpy.meters.scintrex import ScintrexCG5


def test_scx2_to_loop(export_file, tmp_path, monkeypatch):
    rows = [
        (str(p), i / 60, 100 + p + 0.0001 * i + 0.0003 * (i % 4))
        for i, p in enumerate(np.repeat([1, 2, 3, 2, 1], 12))
    ]
    meter = export_file(rows)
    model = "cg5" if isinstance(meter, ScintrexCG5) else "cg6"
    path = tmp_path / "readings.dat"
    path.write_text("/ Operator: survey\n" + path.read_text())
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys, "argv", ["scx2", "--meter-type", model, "--remove-drift", str(path)]
    )
    # Match a fresh CLI process even if a previous report changed pandas
    # display precision. The historical export uses DataFrame.to_string.
    with pd.option_context("display.float_format", None):
        scx2.main()
    original = RelativeReadings.from_file("readings.txt")
    assert len(original.data) == 60

    # Exercise the actual renderer at reduced resolution for the test.
    save = plt.savefig
    monkeypatch.setattr(
        plt, "savefig", lambda name, **kw: save(name, **(kw | dict(dpi=30)))
    )
    monkeypatch.setattr(sys, "argv", ["loop", "--tb", "1", "--ta", "1", "readings.txt"])
    with rc_context(), pd.option_context("display.float_format", None):
        try:
            loop.main()
        finally:
            plt.close("all")

    reduced = pd.read_csv("readings_line_1.redu", sep=r"\s+")
    assert reduced.groupby("setup").size().tolist() == [10] * 5
    assert (
        reduced.time.tolist()
        == original.data.index.strftime("%H:%M:%S")
        .to_numpy()
        .reshape(5, 12)[:, 1:-1]
        .ravel()
        .tolist()
    )
    assert (tmp_path / "report_line_1.txt").stat().st_size > 0
    ties = Ties.from_file("ties_line_1.txt").data
    # The repeated pattern is identical at all three stations. The trimmed
    # visits are symmetric in elapsed time, so both directed ties are 1 mGal.
    np.testing.assert_allclose(ties.delta_g, [1, 1], atol=0.00005, rtol=0)
    assert (tmp_path / "plot_line_1.png").read_bytes().startswith(b"\x89PNG")
