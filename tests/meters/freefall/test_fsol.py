"""
Test finite speed of light corrections module.

"""

import numpy as np
import pytest
from thegeodesy import u

from gmeterpy.meters.freefall import FreeFallDrop, finite_speed_of_light_correction


@pytest.mark.parametrize("above", [False, True])
def test_light_sampling_against_simulated_reception_times(above):
    """Recover known gravity by timing the same fall on two sampling grids."""
    g, v = 9.81, 0.45  # m/s² and m/s, positive downwards
    distance = np.arange(5702) * 66.5e-6
    time = 2 * distance / (v + np.sqrt(v**2 + 2 * g * distance))
    uniform = np.linspace(0, time[-1], len(time))
    sign = 1 if above else -1

    # A constant path cancels from elapsed times. The variable return
    # path shortens during the fall if the splitter is below the reflector.
    for schema, elapsed, position in (
        ("esd", time, distance),
        ("est", uniform, v * uniform + g * uniform**2 / 2),
    ):
        recorded = elapsed + sign * position / 299_792_458
        fit = FreeFallDrop(recorded, position).fit().results
        inputs = (fit["g0"] * u.uGal, fit["v0"] * u.m / u.s, recorded[-1] * u.s)
        correction = finite_speed_of_light_correction(
            *inputs, beam_splitter_above=above, schema=schema
        )
        corrected = fit["g0"] + correction.quantity.m_as(u.uGal)

        # The continuum ESD expression misses the finite grid by 0.002 µGal.
        assert corrected == pytest.approx(g * 1e8, rel=0, abs=0.0022)
        if schema == "esd":
            historical = finite_speed_of_light_correction(
                *inputs, beam_splitter_above=above
            )
            bias = fit["g0"] + historical.quantity.m_as(u.uGal) - g * 1e8
            assert bias == pytest.approx(-sign * 0.839675, abs=0.0002)


def test_finite_speed_of_light_correction():
    """Test finite speed of light est correction."""
    g0 = 9.81 * u.m / u.s**2
    v0 = 0.4 * u.m / u.s
    T = 0.17 * u.s

    with pytest.raises(ValueError):
        finite_speed_of_light_correction(g0, v0, T, schema="klmn")

    fsof = finite_speed_of_light_correction(g0, v0, T, schema="esd").quantity.to("uGal")

    # test units
    assert isinstance(fsof, u.Quantity)

    # TEST ESD

    # test sign
    fsof_above = finite_speed_of_light_correction(
        g0, v0, T, beam_splitter_above=True, schema="esd"
    ).quantity.to("uGal")

    assert np.all(fsof_above.magnitude >= 0.0)
    assert np.all(fsof.magnitude <= 0.0)

    np.testing.assert_array_almost_equal(fsof.magnitude, -fsof_above.magnitude)

    # test numerical value
    fsof_ref = -12.67  # uGal

    np.testing.assert_array_almost_equal(fsof.magnitude, fsof_ref, decimal=2)

    # TEST EST

    g0 = 980483871.46 * u.uGal
    v0 = 0.620 * u.m / u.s
    T = 0.204 * u.s

    fsof = finite_speed_of_light_correction(g0, v0, T, schema="est").quantity.to("uGal")

    # test sign
    fsof_above = finite_speed_of_light_correction(
        g0, v0, T, beam_splitter_above=True, schema="est"
    ).quantity.to("uGal")

    assert np.all(fsof_above.magnitude >= 0.0)
    assert np.all(fsof.magnitude <= 0.0)

    np.testing.assert_array_almost_equal(fsof.magnitude, -fsof_above.magnitude)

    # test numerical value
    fsof_ref = -15.90  # uGal

    np.testing.assert_array_almost_equal(fsof.magnitude, fsof_ref, decimal=2)


def test_light_time_mixed_units_and_velocity_response():
    """The EST velocity derivative is −3g/c even in a complex-step call."""
    acceleration = np.array([981.0, 979.0]) * u.cm / u.s**2
    speed = (37.5 + 1e-24j) * u.cm / u.s

    result = finite_speed_of_light_correction(acceleration, speed, 156.25 * u.ms)
    response = result.quantity.m_as(u.m / u.s**2).imag / 1e-26

    assert result.quantity.units == u.cm**2 / (u.m * u.s**2)
    assert result.metadata["schema"] == "est"
    # A few floating-point operations plus two scale conversions.
    np.testing.assert_allclose(
        response, -3 * np.array([9.81, 9.79]) / 299792458, rtol=2e-15
    )
