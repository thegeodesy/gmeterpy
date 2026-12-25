"""Analytical surface loads and independent controls on the degree response."""

from hashlib import sha256
from importlib.resources import files

import numpy as np
import pytest
from astropy import units as u
from astropy.utils.masked import Masked
from numpy.polynomial.legendre import legval, legvander
from scipy.special import roots_legendre

from gmeterpy.models import _ocean_response
from gmeterpy.models.ocean_loading import OceanLoadingResponse, gravity_response


def test_uniform_shell_at_the_surface():
    # Half the sum of the interior (zero) and exterior attraction at the shell.
    radius = 6371 * u.km
    height = 1 * u.cm
    mass = 4 * np.pi * radius**2 * height * (1027 * u.kg / u.m**3)
    gravitational_constant = 6.67428e-11 * u.m**3 / (u.kg * u.s**2)
    expected = (gravitational_constant * mass / (2 * radius**2)).to_value(u.uGal)

    response = gravity_response(0)

    assert isinstance(response, OceanLoadingResponse)
    assert response.total.shape == (1,)
    assert (response.direct[0] * height).to_value(u.uGal) == pytest.approx(expected)
    assert response.h_prime[0] == -0.13273
    assert response.k_prime[0] == 0
    assert response.total[0].to_value(u.uGal / u.cm) == pytest.approx(
        0.6593366708978812, abs=1e-14
    )


def test_degree_one_and_degree_two_downward_gravity():
    response = gravity_response(np.int64(2))

    np.testing.assert_array_equal(response.degree, [0, 1, 2])
    np.testing.assert_array_equal(response.h_prime[1:], [-0.28566759, -0.99079949])
    np.testing.assert_array_equal(response.k_prime[1:], [0, -0.30516104])
    np.testing.assert_allclose(
        response.elastic_factor, [0.53092, 1.14267036, 2.13223172], rtol=1e-14
    )

    # A real linear response preserves the Greenwich phase of a complex load.
    load = np.array([1, -1j]) * u.cm
    effect = response.total[1:] * load

    np.testing.assert_allclose(
        effect.to_value(u.uGal),
        [0.30760177801451954, -0.26979792996963187j],
        rtol=1e-14,
    )


def test_zonal_loads_match_spatial_convolution_at_the_pole():
    # For unit zonal loads P_n(cos(theta)), the pole value is one. Using
    # chord q = 2 sin(theta/2), the normalized area is q dq/2. This cancels
    # the 1/q singularity of the direct kernel before numerical integration.
    response = gravity_response(100)
    nodes, weights = roots_legendre(256)
    q = nodes + 1
    cosine = 1 - q**2 / 2
    loads = legvander(cosine, 100)
    elastic_kernel = legval(cosine, response.elastic_factor)
    scale = 0.43068002958866636  # 2πGρ in µGal/cm

    direct = scale * (weights @ loads) / 2
    elastic = scale * ((weights * q * elastic_kernel) @ loads) / 2

    np.testing.assert_allclose(
        response.direct.to_value(u.uGal / u.cm), direct, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        response.elastic.to_value(u.uGal / u.cm), elastic, rtol=0, atol=1e-11
    )


def test_wang_table_interpolation_extent_and_sources():
    response = gravity_response(46300)

    assert response.degree[-1] == 46300
    assert response.h_prime[-1] == -6.2118304
    assert response.k_prime[-1] == -5.7989024e-5
    # Between degrees 5000 and 5010 interpolate h' and k' individually.
    assert response.h_prime[5005] == pytest.approx(-6.21072385, abs=1e-14)
    assert response.k_prime[5005] == pytest.approx(-0.000536154205, abs=1e-16)
    assert response.elastic_factor[16384] == pytest.approx(19.476830156576, abs=1e-13)

    data = files("pyTMD").joinpath("data")
    assert dict(response.source_sha256) == {
        name: sha256(data.joinpath(name).read_bytes()).hexdigest()
        for name in ("wang-prem-lln.txt", "han-wahr-lln.txt")
    }


def test_mass_scaling_and_input_independence():
    density = 1.027 * u.g / u.cm**3
    standard = gravity_response(4)
    equivalent = gravity_response(4, water_density=density)
    diluted = gravity_response(4, water_density=density / 2)

    density[...] = 1.0 * u.g / u.cm**3

    assert equivalent.water_density.unit == u.kg / u.m**3
    assert equivalent.water_density.value == pytest.approx(1027)
    np.testing.assert_allclose(equivalent.total, standard.total, rtol=1e-14)
    np.testing.assert_allclose(diluted.direct, standard.direct / 2, rtol=1e-14)
    np.testing.assert_allclose(diluted.elastic, standard.elastic / 2, rtol=1e-14)
    for array in (standard.degree, standard.h_prime, standard.k_prime, standard.direct):
        assert not array.flags.writeable


@pytest.mark.parametrize("degree", [True, 2.0, "1", [0, 1]])
def test_require_integer_degree(degree):
    with pytest.raises(TypeError, match="integer"):
        gravity_response(degree)


@pytest.mark.parametrize("degree", [-1, 46301, 10**20])
def test_reject_out_of_range_without_extrapolation(degree):
    with pytest.raises(ValueError, match="degree"):
        gravity_response(degree)


@pytest.mark.parametrize("density", [0, -1, np.nan, np.inf, [1027], 1 + 2j])
def test_reject_invalid_density(density):
    with pytest.raises(ValueError, match="density"):
        gravity_response(2, water_density=density * u.kg / u.m**3)


def test_density_requires_an_unmasked_mass_per_volume():
    with pytest.raises(TypeError):
        gravity_response(2, water_density=1027)
    with pytest.raises(u.UnitsError):
        gravity_response(2, water_density=1027 * u.kg / u.m**2)
    with pytest.raises(ValueError, match="density"):
        gravity_response(2, water_density=Masked(1027 * u.kg / u.m**3, mask=True))


def test_reject_nonfinite_load_love_number(monkeypatch):
    def broken_table(name):
        return np.array([0.0, -0.3]), np.array([0.0, np.nan]), (name, "0" * 64)

    monkeypatch.setattr(_ocean_response, "_load_table", broken_table)

    with pytest.raises(ValueError, match="Love numbers"):
        gravity_response(1)
