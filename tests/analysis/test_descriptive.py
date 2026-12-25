import numpy as np
import pandas as pd
import pytest

from gmeterpy.analysis import rms


@pytest.mark.parametrize("container", [np.array, pd.Series])
def test_rms(container):
    residuals = container([-3.0, 4.0])
    assert rms(residuals) == pytest.approx(np.sqrt(12.5))
