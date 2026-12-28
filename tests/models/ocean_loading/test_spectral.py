"""Finite spherical harmonic loading tested independently of the FFT synthesis."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import eval_legendre, roots_legendre
from thegeodesy import u

from gmeterpy.models.ocean_loading import gravity_response
from gmeterpy.models.ocean_loading._convolution import station_weights
from gmeterpy.models.ocean_loading._spectral import (
    direct_kernel,
    spectral_response,
    surface_kernel,
)


def _modes(lat, lon):
    """A uniform load, two degree-one quadratures and higher orders."""
    x = np.cos(lat) * np.cos(lon)
    y = np.cos(lat) * np.sin(lon)
    z = np.sin(lat)
    return (
        1.5 - 2j,
        x + 2j * y - 0.3 * z,
        (3 - 5j) * y * z,
        (x + 1j * y) ** 3,
        (x - 1j * y) ** 4,
    )


@pytest.mark.parametrize("degree", [0, 1, 2, 3, 4])
@pytest.mark.parametrize("site", [(0, 75), (52, -130), (-81, 179.9)])
def test_exact_synthesis_of_complex_harmonics(degree, site):
    # Gauss-Legendre quadrature integrates the products of the test modes
    # and the spherical harmonics exactly. No native atlas error enters.
    nodes, weights = roots_legendre(9)
    lat = np.arcsin(nodes)
    lon = np.deg2rad(np.arange(1, 19) * 20)
    height = sum(_modes(lat[:, None], lon[None, :]))
    phi, lam = np.deg2rad(site)
    response = gravity_response(degree)

    kernel = surface_kernel(lat, lon, phi, lam, response)
    effect = np.sum(weights[:, None] * height * kernel) / (2 * lon.size)

    expected = response.total.m_as(u.uGal / u.cm) @ _modes(phi, lam)[: degree + 1]
    assert effect == pytest.approx(expected, abs=3e-14, rel=0)


@pytest.mark.parametrize("repeated", [True, False])
def test_high_degree_matches_direct_legendre_sum(repeated):
    # A separate pointwise sum includes all degrees, with no FFT, taper
    # or analytic tail. Test both copies of Greenwich and a shifted grid.
    lat = np.deg2rad([-90, -79, -27, 0, 33, 65, 90])
    lon = np.arange(2881) if repeated else np.arange(1, 2881)
    lon = np.deg2rad(lon / 8)
    phi, lam = np.deg2rad([55.855, 37.516])
    response = gravity_response(1120)
    columns = [0, 319, 1527, -1]
    north = np.sin(lat[:, None]) * np.sin(phi)
    east = np.cos(lat[:, None]) * np.cos(phi)
    cosine = north + east * np.cos(lon[columns] - lam)
    factors = response.total.m_as(u.uGal / u.cm) * (2 * response.degree + 1)
    expected = np.einsum(
        "n,nij->ij", factors, eval_legendre(response.degree[:, None, None], cosine)
    )

    actual = surface_kernel(lat, lon, phi, lam, response)

    np.testing.assert_allclose(actual[:, columns], expected, atol=1e-10, rtol=0)
    if repeated:
        np.testing.assert_array_equal(actual[:, 0], actual[:, -1])


@pytest.mark.parametrize("regional", [True, False])
def test_height_change_and_masks_match_spatial_solution(regional):
    # Include a row boundary, a coincident dry node and the 40–80 km taper.
    latitude = np.linspace(-90, 90, 181)
    longitude = np.arange(0, 360, 0.25)
    args = (latitude, longitude, 6, 0)
    response = gravity_response(12)

    def evaluate(height, spectrum=None):
        return station_weights(
            *args, height, 90_000, regional=regional, spectrum=spectrum
        )

    spatial, excluded, sources = evaluate(153)
    spectral, mask, tables = evaluate(153, response)
    change = spectral - evaluate(0, response)[0]

    assert tables == sources
    np.testing.assert_array_equal(mask, excluded)
    assert np.isfinite(spectral).all()
    np.testing.assert_allclose(change, spatial - evaluate(0)[0], atol=2e-17, rtol=1e-10)
    assert spectral[96, 0] == 0
    if regional:
        assert spectral[96, 1] == 0
        assert spectral[96, 2] != 0
    else:
        assert mask[96, 2] and spectral[96, 2] == 0


@pytest.mark.parametrize("degree", [True, 2.5, "3"])
def test_require_integer_degree(degree):
    with pytest.raises(TypeError, match="integer"):
        spectral_response([], degree)


def test_mixed_mesh_limit_uses_coarsest_grid():
    primary = SimpleNamespace(
        latitude=np.linspace(-90, 90, 1441),
        longitude=np.arange(2880) / 8,
        waves=("Q1",),
    )
    long_period = SimpleNamespace(
        latitude=np.linspace(-90, 90, 1081),
        longitude=np.arange(1, 2161) / 6,
        waves=("MM", "MF", "SSA"),
    )

    response = spectral_response([primary, long_period], np.int64(1079))

    assert response.degree[-1] == 1079
    with pytest.raises(ValueError, match="exceeds 1079 for the MM, MF, SSA grid"):
        spectral_response([primary, long_period], 1080)


@pytest.mark.parametrize(
    "rows, count, repeat, shift", [(97, 127, False, 17.5), (131, 192, True, -180)]
)
def test_direct_quadratures_across_strips(rows, count, repeat, shift):
    # The coarser mesh just resolves both quadratures of order 63.
    # The two copies of the last meridian carry half weights.
    nodes, weights = roots_legendre(rows)
    lat = np.arcsin(nodes)
    lon = np.deg2rad(shift) + np.arange(count + int(repeat)) * (2 * np.pi / count)
    widths = np.ones(lon.size)
    if repeat:
        widths[[0, -1]] = 0.5
    phi, lam = np.deg2rad([8.25, -119.125])
    response = gravity_response(63)
    kernel = direct_kernel(lat, lon, phi, lam, response)

    # Reuse non-contiguous strips in a different order from their preparation.
    # Include the last pair of rows across the 96-row boundary.
    indices = np.r_[96:rows, 0:96]
    actual = kernel(indices)
    np.testing.assert_array_equal(actual[:1], kernel(slice(96, 97)))
    if repeat:
        np.testing.assert_array_equal(actual[:, 0], actual[:, -1])

    # Each (x +/- i y)^n is a pure degree n. Integrate the response
    # over the unit sphere and compare with 2 pi G rho / (2n + 1).
    # One cm of water and the conversion to microgal give a factor 10^6.
    scale = 2 * np.pi * 6.67428e-11 * 1027 * 1e6
    area = weights[indices, None] * widths[None, :] / (2 * count)
    for n, amplitude, sign in [(0, 1 - 0.5j, 1), (17, 2j, -1), (63, -3 + 4j, 1)]:
        wave = amplitude * (np.cos(lat[indices, None]) * np.exp(sign * 1j * lon)) ** n
        value = np.sum(area * actual * wave)
        expected = amplitude * (np.cos(phi) * np.exp(sign * 1j * lam)) ** n
        # Bound quadrature and Fourier rounding in microgal for these meshes.
        assert value == pytest.approx(scale * expected / (2 * n + 1), rel=0, abs=5e-14)


def test_mixed_longitude_grids_count_only_distinct_meridians():
    def mesh(count, repeat):
        return SimpleNamespace(
            latitude=np.linspace(-90, 90, 97),
            longitude=12.25 + np.arange(count + int(repeat)) * 360 / count,
            waves=("SA",),
        )

    grids = [mesh(192, False), mesh(126, True)]
    assert spectral_response(grids, 62).degree[-1] == 62
    with pytest.raises(ValueError, match="exceeds 62"):
        spectral_response(grids, 63)


@pytest.mark.parametrize("sign", [-1, 1])
def test_polar_station_has_no_longitude_dependence(sign):
    latitude = np.deg2rad([-90, -38, 19, 63, 90])
    longitude = np.deg2rad(np.arange(1, 361))
    response = gravity_response(60)
    a = surface_kernel(latitude, longitude, sign * np.pi / 2, 0.0, response)
    b = surface_kernel(latitude, longitude, sign * np.pi / 2, 0.78, response)

    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(a, np.broadcast_to(a[:, :1], a.shape))
