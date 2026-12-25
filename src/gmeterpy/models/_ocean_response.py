"""Degree-dependent gravity response to a thin spherical water load."""

from dataclasses import dataclass
from hashlib import sha256
from importlib.resources import files
from io import BytesIO
from numbers import Integral

import numpy as np
from astropy import units as u

# CODATA 2006, fixed to reproduce the gravimetric loading convention used here.
_G = 6.67428e-11 * u.m**3 / (u.kg * u.s**2)


@dataclass(frozen=True, eq=False)
class OceanLoadingResponse:
    """Surface gravity multipliers returned by `gravity_response`.

    Every array is indexed by spherical harmonic degree, including zero.
    The same real multiplier applies to every order and to both quadratures
    of an ocean elevation harmonic. Positive gravity points down.

    Attributes
    ----------
    degree : numpy.ndarray
        Integer degrees from zero through the requested maximum.
    h_prime, k_prime : numpy.ndarray
        Dimensionless load Love numbers for radial displacement and
        gravitational potential, respectively, in the solid Earth
        centre-of-mass frame (CE).
    water_density : astropy.units.Quantity
        Constant density in kg/m³ used to convert heights to surface mass.
    direct : astropy.units.Quantity
        Attraction of the water at the reference surface in µGal/cm.
    source_sha256 : tuple of (str, str)
        File names and SHA-256 digests of the two load Love number tables.
    """

    degree: np.ndarray
    h_prime: np.ndarray
    k_prime: np.ndarray
    water_density: u.Quantity
    direct: u.Quantity
    source_sha256: tuple[tuple[str, str], ...]

    @property
    def elastic_factor(self):
        """Dimensionless elastic coefficients for the Legendre expansion."""
        return 2 * (self.degree + 1) * self.k_prime - 4 * self.h_prime

    @property
    def elastic(self):
        """Gravity change due to deformation and induced potential in µGal/cm."""
        return self.direct * self.elastic_factor

    @property
    def total(self):
        """Combined downward gravity effect per unit water height in µGal/cm."""
        return self.direct + self.elastic


def _load_table(filename):
    """Read the full range so the interpolator cannot extend the last row."""
    from pyTMD.earth import load_love_numbers

    # Hash the same bytes that supply the coefficients.
    raw = files("pyTMD").joinpath("data", filename).read_bytes()
    h, k, _ = load_love_numbers(BytesIO(raw), reference="CE")

    return h, k, (filename, sha256(raw).hexdigest())


@u.quantity_input(water_density=u.kg / u.m**3)
def gravity_response(max_degree, *, water_density=1027 * u.kg / u.m**3):
    r"""Compute the surface gravity effect per unit ocean height by degree.

    Multiply a spherical harmonic coefficient of water height by the
    corresponding `total` entry to obtain its downward gravity effect.
    The direct and elastic terms are available separately. The response
    is independent of the atlas, station, epoch and tidal frequency.

    Parameters
    ----------
    max_degree : int
        Highest spherical harmonic degree, inclusive. Valid values range
        from 0 to 46,300 for the Wang PREM table in pyTMD 3.1.0.
    water_density : astropy.units.Quantity, optional
        Finite positive scalar mass density. The default is 1,027 kg/m³.

    Returns
    -------
    OceanLoadingResponse
        Load Love numbers, dimensionless elastic factors and gravity
        multipliers in µGal/cm. Each array has shape ``(max_degree + 1,)``.
        The additive correction has the opposite sign to the gravity effect.

    Raises
    ------
    TypeError
        If `max_degree` is not an integer or the density lacks units.
    astropy.units.UnitsError
        If the density has incompatible units.
    ValueError
        If the degree exceeds the table range, the density is invalid or
        the requested load Love numbers contain non-finite values.
    OSError
        If the installed pyTMD tables cannot be read.

    Notes
    -----
    On a spherical Earth at sea level, let :math:`S = 2\pi G\rho_w`.
    The direct and elastic degree multipliers follow Eq. 8 of [1]_,

    .. math::

        D_n = \frac{S}{2n+1}, \qquad
        E_n = D_n \left[2(n+1)k'_n - 4h'_n\right].

    The gravity and water-height expansions must use the same harmonic
    normalization. For convolution over solid angle divided by :math:`4\pi`,
    the elastic kernel uses :math:`E_n(2n+1)/S` as its dimensionless
    Legendre coefficients. These are available as `elastic_factor`.

    The surface attraction uses the symmetric thin-sheet convention at
    the load radius. A sensor above nearby water needs a separate height
    treatment. The model assumes linear elasticity and constant density,
    with :math:`G = 6.67428\,10^{-11}` m³ kg⁻¹ s⁻² (CODATA 2006).

    pyTMD interpolates the Wang PREM table [2]_ linearly in degree.
    We retain degree one in the CE frame and use the Han–Wahr [3]_
    :math:`h'_0 = -0.13273` for uniform loading. The caller determines
    the ocean mass balance before applying these multipliers.

    The first pyTMD import may create its local cache directory. Set
    ``PYTMD_CACHE_DIR`` to a writable location if needed.

    References
    ----------
    .. [1] Sulzbach et al. (2022), https://doi.org/10.1007/s00190-022-01609-w
    .. [2] Wang et al. (2012), https://doi.org/10.1016/j.cageo.2012.06.022
    .. [3] Han and Wahr (1995), https://doi.org/10.1111/j.1365-246X.1995.tb01819.x

    Examples
    --------
    Compute the downward gravity coefficient of a 2 cm degree-two load.

    >>> from astropy import units as u
    >>> from gmeterpy.models.ocean_loading import gravity_response
    >>> response = gravity_response(2)
    >>> effect = response.total[2] * (2 * u.cm)
    >>> print(f"{effect.to_value(u.uGal):.6f} µGal")
    0.539596 µGal
    """
    if not isinstance(max_degree, Integral) or isinstance(max_degree, bool):
        raise TypeError("Expected an integer maximum degree")
    if max_degree < 0:
        raise ValueError("Maximum degree must be nonnegative")

    density = water_density.to(u.kg / u.m**3)
    if (
        not density.isscalar
        or not np.isrealobj(density)
        or getattr(density, "mask", False)
        or not np.isfinite(density.value)
        or density.value <= 0
    ):
        raise ValueError("Expected a finite positive scalar water density")

    h, k, wang = _load_table("wang-prem-lln.txt")
    if max_degree >= len(h):
        raise ValueError(f"Wang PREM covers degrees 0 through {len(h) - 1}")

    stop = int(max_degree) + 1
    degree = np.arange(stop)
    h, k = h[:stop].copy(), k[:stop].copy()
    uniform, _, han = _load_table("han-wahr-lln.txt")
    h[0] = uniform[0]
    if not np.isfinite(h).all() or not np.isfinite(k).all():
        raise ValueError("Non-finite load Love numbers")

    scale = (2 * np.pi * _G * density).to(u.uGal / u.cm)
    direct = scale / (2 * degree + 1)

    for values in (degree, h, k, density, direct):
        values.flags.writeable = False

    return OceanLoadingResponse(degree, h, k, density, direct, (wang, han))
