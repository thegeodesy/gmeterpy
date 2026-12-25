"""Station geometry and complex ocean loading gravity coefficients."""

from cmath import isfinite
from dataclasses import dataclass
from numbers import Complex, Real

MAJOR = ("Q1", "O1", "P1", "K1", "N2", "M2", "S2", "K2")
_WAVES = {*MAJOR, "MM", "MF", "SSA"}


@dataclass(frozen=True, kw_only=True)
class OceanLoadingDiagnostic:
    """Contributions to one station gravity harmonic and its water balance.

    Complex values use amplitude times exp(−i g) for Greenwich lag g.
    Gravity is positive downwards. The first three gravity terms include
    the global and regional meshes after the selected mass policy. With
    full local integration they also include the detailed disk. With
    height-only integration they precede the local gauge substitution.

    Attributes
    ----------
    constituent : str
        Wave name in the corresponding `OceanLoadingHarmonics` solution.
    surface_attraction_uGal : complex
        Direct attraction of the water at sea level in µGal.
    elastic_uGal : complex
        Surface deformation and induced potential in µGal. Both surface
        terms use the chosen global degree cutoff, if any. The regional
        contribution always uses spatial convolution.
    height_increment_uGal : complex
        Change in direct attraction from sea level to sensor height in
        µGal. This term always uses spatial integration.
    removed_inner_height_uGal, local_attraction_uGal : complex
        Original height increment in the local disk and its replacement
        from the gauge in µGal. Subtract the first and add the second.
        Both are zero outside the height-only gauge substitution.
    wet_fraction : float
        Area of the wave's wet source cells divided by the area of the
        whole sphere, including the appropriate weights at the poles
        and on a repeated meridian.
    wet_mean_cm, applied_mean_cm : complex
        Area-weighted mean water height over those cells and the mean
        subtracted from them, in cm. The latter is zero under ``native``.
    mass_residual_cm : complex
        Remaining water volume divided by the area of the whole sphere,
        in cm, after the selected mass policy. Under ``native`` this is
        the wet fraction times the wet mean. Under ``wet`` it should be
        close to zero. This check precedes any regional remeshing or
        gauge substitution.
    max_extrapolation_km : float or None
        Largest distance from any regional or local atlas sample to its
        source node for this wave in km. Zero when no samples are needed
        and None for an inland calculation without a regional mesh.
    local_source : {"atlas", "gauge"} or None
        Source of the water heights in the detailed disk. None unless
        full local integration was requested.
    local_surface_attraction_uGal, local_elastic_uGal, local_height_increment_uGal : complex
        Contributions of the detailed disk in µGal. These are included
        in the first three terms and must only be counted once. They are
        zero outside full local integration.
    max_local_extrapolation_km : float or None
        Maximum sampling distance in km within the detailed disk alone.
        None for uniform gauge heights or without full local integration.
    """

    constituent: str
    surface_attraction_uGal: complex
    elastic_uGal: complex
    height_increment_uGal: complex
    removed_inner_height_uGal: complex
    local_attraction_uGal: complex
    wet_fraction: float
    wet_mean_cm: complex
    applied_mean_cm: complex
    mass_residual_cm: complex
    max_extrapolation_km: float | None
    local_source: str | None = None
    local_surface_attraction_uGal: complex = 0j
    local_elastic_uGal: complex = 0j
    local_height_increment_uGal: complex = 0j
    max_local_extrapolation_km: float | None = None

    @property
    def gravity_uGal(self):
        """Reconstruct the downward gravity coefficient from the five terms.

        Returns
        -------
        complex
            Effect in µGal with Greenwich phase lag. Summing the terms
            separately can differ from the station coefficient by roundoff.
        """
        return (
            self.surface_attraction_uGal
            + self.elastic_uGal
            + self.height_increment_uGal
            - self.removed_inner_height_uGal
            + self.local_attraction_uGal
        )


@dataclass(frozen=True, kw_only=True)
class OceanLoadingHarmonics:
    """Prepared gravity response to ocean tides at one instrument location.

    Each complex coefficient describes the downward gravity effect of a
    single constituent at the sensor. It includes both the attraction of
    the water and the response of the loaded Earth. A change of location,
    height or loading model requires a new set of coefficients. The same
    set can be used for observations at different epochs.

    Parameters
    ----------
    point : str
        Station identifier used when preparing the loading solution.
    latitude_deg, longitude_deg : float
        WGS84 geodetic latitude in degrees north (±90) and longitude in
        degrees east (±180).
    height_above_sea_m : float
        Sensor elevation in metres above the water reference used for
        the attraction calculation. This can differ from ellipsoidal height.
    model, method : str
        Ocean atlas including its release, and the integration method
        including the Earth response used to prepare the coefficients.
    mass_policy : str
        Treatment of the water mass during integration. The atlas readers
        use "native" for published heights and "wet" for subtraction of
        each wave's complex wet-area mean. A BLQ file without a declared
        policy gives "unspecified". Prediction uses the supplied gravity
        coefficients directly for every policy.
    constituents : tuple of str
        Distinct names in coefficient order. Select one or more of Q1, O1,
        P1, K1, N2, M2, S2, K2, MM, MF and SSA. Use SSA for the solar
        semiannual constituent Ssa. Its coefficient can include seasonal
        effects depending on the atlas. Omit unavailable waves. An explicit
        zero constrains admittance interpolation. Full expansion can
        infer missing long periods from at least one supplied long period.
    coefficients_uGal : tuple of complex
        One finite gravity coefficient per constituent, in µGal. For
        amplitude A and Greenwich phase lag g, use A exp(−i g). Equivalently,
        the coefficient is C − i S for cosine and sine terms C and S.
        Ocean elevations and displacement coefficients cannot be used here.
    recorded_elevation_m : float, optional
        Elevation expected in the instrument record, in metres. When
        omitted the expected elevation is ``height_above_sea_m``.
    source_sha256 : tuple of (str, str), optional
        Source names and SHA-256 digests recorded during preparation or
        import. For gravity BLQ, the digest covers the whole input file.
    declared_sha256 : tuple of (str, str), optional
        Preparation inputs identified by SHA-256 comments in a BLQ file.
        These are declarations by the file producer. The original grids
        and other preparation inputs are not reopened during import.
    max_extrapolation_km : float, optional
        Largest distance in kilometres from a regional or local water
        sample to its atlas node across all constituents. Zero when
        no atlas samples are needed on these meshes. The default is
        None when no regional distances are available.
    attribution : tuple of str, optional
        Single-line source credits to retain in gravity BLQ output and
        prediction metadata. Defaults to an empty tuple.
    diagnostics : tuple of OceanLoadingDiagnostic, optional
        One integration record per wave in `constituents` order when
        requested during preparation. Empty by default and on BLQ
        import. Predictions always use `coefficients_uGal` directly.

    Raises
    ------
    ValueError
        If the station description, coordinates, harmonics or digests
        are incomplete or inconsistent.

    Examples
    --------
    Construct a synthetic station with two gravity harmonics.

    >>> from gmeterpy.models.ocean_loading import OceanLoadingHarmonics
    >>> station = OceanLoadingHarmonics(
    ...     point="A", latitude_deg=48, longitude_deg=15, height_above_sea_m=250,
    ...     model="Synthetic", method="Example", mass_policy="native",
    ...     constituents=("M2", "K1"), coefficients_uGal=(1.25 - 0.75j, -0.4 + 0.2j),
    ... )
    """

    point: str
    latitude_deg: float
    longitude_deg: float
    height_above_sea_m: float
    model: str
    method: str
    mass_policy: str
    constituents: tuple[str, ...]
    coefficients_uGal: tuple[complex, ...]
    recorded_elevation_m: float | None = None
    source_sha256: tuple[tuple[str, str], ...] = ()
    declared_sha256: tuple[tuple[str, str], ...] = ()
    max_extrapolation_km: float | None = None
    attribution: tuple[str, ...] = ()
    diagnostics: tuple[OceanLoadingDiagnostic, ...] = ()

    def __post_init__(self):
        for label in (self.point, self.model, self.method, self.mass_policy):
            if not isinstance(label, str) or not label.strip():
                raise ValueError("Expected station, atlas, method and mass policy")

        _check_geometry(
            self.latitude_deg,
            self.longitude_deg,
            self.height_above_sea_m,
            self.recorded_elevation_m,
        )
        distance = self.max_extrapolation_km
        if distance is not None and (not _finite(distance, Real) or distance < 0):
            raise ValueError("Expected a finite nonnegative extrapolation distance")

        names = self.constituents
        if (
            not isinstance(names, tuple)
            or not names
            or not all(isinstance(name, str) and name in _WAVES for name in names)
            or len(names) != len(set(names))
        ):
            raise ValueError("Expected distinct, supported ocean constituents")
        values = self.coefficients_uGal
        if (
            not isinstance(values, tuple)
            or len(values) != len(names)
            or not all(_finite(z, Complex) for z in values)
        ):
            raise ValueError("Expected one finite gravity coefficient per constituent")

        for sources in (self.source_sha256, self.declared_sha256):
            if not isinstance(sources, tuple) or any(
                not isinstance(pair, tuple) or len(pair) != 2 for pair in sources
            ):
                raise ValueError("Expected pairs of source names and SHA-256 digests")
            for source, digest in sources:
                if not isinstance(source, str) or not source.strip():
                    raise ValueError("Expected a source name")
                _check_digest(digest)
            if len(dict(sources)) != len(sources):
                raise ValueError("Duplicate source name")

        if not isinstance(self.attribution, tuple) or any(
            not isinstance(line, str) or not line.strip() or line.splitlines() != [line]
            for line in self.attribution
        ):
            raise ValueError("Expected single-line source credits")

        if not isinstance(self.diagnostics, tuple) or not all(
            isinstance(row, OceanLoadingDiagnostic) for row in self.diagnostics
        ):
            raise ValueError("Expected a tuple of ocean loading diagnostics")
        if (
            self.diagnostics
            and tuple(row.constituent for row in self.diagnostics) != names
        ):
            raise ValueError("Expected diagnostics in station constituent order")


def _finite(value, kind):
    return isinstance(value, kind) and not isinstance(value, bool) and isfinite(value)


def _check_geometry(latitude, longitude, height, recorded_elevation):
    geometry = (latitude, longitude, height)
    if recorded_elevation is not None:
        geometry += (recorded_elevation,)
    if not all(_finite(value, Real) for value in geometry):
        raise ValueError("Expected finite station coordinates and elevations")
    if abs(latitude) > 90 or abs(longitude) > 180:
        raise ValueError("Station latitude or longitude outside WGS84 bounds")


def _check_digest(value):
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(c not in "0123456789abcdef" for c in value)
    ):
        raise ValueError("Expected a SHA-256 digest")
