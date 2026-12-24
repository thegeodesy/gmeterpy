import numpy as np
import pandas as pd
import pytest

from gmeterpy import stats
from gmeterpy.analysis import rms


@pytest.mark.parametrize("container", [np.array, pd.Series])
def test_rms(container):
    residuals = container([-3.0, 4.0])
    assert rms(residuals) == pytest.approx(np.sqrt(12.5))


def test_legacy_rms_imports():
    assert stats.rms is rms
    assert stats.funcs.rms is rms
