"""Shared station geometry and integration of regular ocean height grids."""

import struct
import zlib
from collections.abc import Callable, Generator, Mapping
from contextlib import closing, contextmanager
from dataclasses import dataclass
from functools import partial
from hashlib import sha256
from io import BytesIO

import numpy as np

from ._harmonics import OceanLoadingHarmonics, _check_geometry


def attribute(obj, name):
    value = obj.attrs.get(name, "")
    if isinstance(value, bytes):
        value = value.decode()
    return value.strip() if isinstance(value, str) else ""


@contextmanager
def _netcdf(raw, name, *, max_bytes=150_000_000):
    """Decode one ocean height grid without extracting files to disk."""
    import pyfive

    if len(raw) > max_bytes or not raw.startswith(b"\x89HDF\r\n\x1a\n"):
        raise ValueError(f"Expected a NetCDF-4 ocean height grid in {name}")

    try:
        with BytesIO(raw) as buffer, pyfive.File(buffer) as grid:
            yield grid
    except KeyError as exc:
        raise ValueError(f"Missing field in {name}: {exc}") from exc
    # The HDF5 decoder also uses assertions for unsupported record headers.
    except (
        AssertionError,
        struct.error,
        IndexError,
        RuntimeError,
        TypeError,
        zlib.error,
    ) as exc:
        raise ValueError(f"Cannot decode ocean height grid {name}: {exc}") from exc


@dataclass(frozen=True, kw_only=True)
class Grid:
    """Constituents on one regular grid and their native files.

    Each file supplies its wave, name and bytes. The archive order may
    differ from the requested coefficient order. The inland exclusion
    covers the 80 km regional mesh plus a half-cell diagonal.
    """

    latitude: np.ndarray
    longitude: np.ndarray
    exclusion_m: float
    waves: tuple[str, ...]
    files: Generator[tuple[str, str, bytes], None, None]
    integrate: Callable
    open_file: Callable = _netcdf
    expected_sha256: Mapping[str, str] | None = None


def _complex_heights(amplitude, phase, missing, wave, lag_range):
    """Convert centimetres and Greenwich lags to A exp(−i g) on wet nodes."""
    wet = amplitude != missing
    if not np.array_equal(wet, phase != missing):
        raise ValueError(f"Inconsistent {wave} ocean mask")

    a = amplitude[wet].astype(float, copy=False)
    lag = phase[wet].astype(float, copy=False)
    if (
        not np.isfinite(a).all()
        or np.any(a < 0)
        or not np.all((lag >= lag_range[0]) & (lag <= lag_range[1]))
    ):
        raise ValueError(f"Invalid {wave} amplitude or Greenwich lag")

    height = np.zeros(wet.shape, dtype=complex)
    height[wet] = a * np.exp(-1j * np.deg2rad(lag))
    return height, wet


class HeightIntegral:
    """Accumulate a wave's gravity effect and optional wet-area mean in one pass."""

    def __init__(self, weights, cell_area):
        self.weights = weights
        self.cell_area = cell_area
        self.gravity = 0j
        self.wet_area = 0.0
        self.height_integral = 0j
        self.wet_response = 0.0

    def add(self, rows, height, wet=None):
        """Sum one strip of complex heights in cm with dry nodes set to zero."""
        weights = self.weights[rows]
        self.gravity += np.einsum("ij,ij->", weights, height)
        if self.cell_area is None:
            return

        # Only EOT20 uses zero height to mark land. Other atlases supply
        # an explicit mask that can include zero-amplitude ocean nodes.
        if wet is None:
            wet = height != 0

        # The mean uses the entire source ocean, including cells replaced
        # by the regional mesh. Only the gravity weights include the taper.
        area = self.cell_area(rows)
        self.wet_area += np.einsum("ij,ij->", area, wet)
        self.height_integral += np.einsum("ij,ij->", area, height)
        self.wet_response += np.einsum("ij,ij->", weights, wet)

    def result(self):
        """Return the global effect in µGal and the mean to remove regionally in cm."""
        if self.cell_area is None:
            return complex(self.gravity), 0j

        # By linearity, subtract the response to a uniform layer over
        # the wet mask without reading the atlas a second time.
        mean = self.height_integral / self.wet_area
        return complex(self.gravity - mean * self.wet_response), mean


def integrate_heights(
    amplitude,
    phase,
    missing,
    wave,
    weights,
    excluded,
    regional,
    *,
    lag_range=(0, 360),
    cell_area=None,
):
    """Integrate amplitude and lag fields while preserving supported zeros."""
    integral = HeightIntegral(weights, cell_area)
    wet_count = 0
    for start in range(0, weights.shape[0], 96):
        rows = slice(start, start + 96)
        height, wet = _complex_heights(
            amplitude[rows], phase[rows], missing, wave, lag_range
        )
        if excluded is not None and np.any(wet & excluded[rows]):
            raise ValueError(
                f"{wave} water near the station requires a regional coastline"
            )
        wet_count += np.count_nonzero(wet)
        integral.add(rows, height, wet)

    if wet_count == 0 or wet_count == weights.size:
        raise ValueError(f"Invalid {wave} ocean mask")

    total, mean = integral.result()
    if regional is None:
        return total, None

    rows = regional.rows
    height, wet = _complex_heights(
        amplitude[rows], phase[rows], missing, wave, lag_range
    )
    nearby, distance = regional.integrate(height, wave, support=wet, mean=mean)
    return complex(total + nearby), distance


def integrate_station(
    grids,
    *,
    model,
    point,
    latitude_deg,
    longitude_deg,
    height_above_sea_m,
    recorded_elevation_m,
    coastline,
    local_shoreline,
    tide_gauge,
    local_radius_m,
    spherical_harmonic_degree=None,
    mass_policy="native",
    polar_note=None,
    attribution=(),
):
    """Integrate each atlas wave at one sensor using common gravity weights.

    Each atlas decoder validates a single wave and returns its downward
    gravity coefficient and maximum sampling distance. Reuse the shoreline
    and local gauge across grids, but compute weights on each native mesh.
    """
    from ._convolution import _area, station_weights

    if not isinstance(mass_policy, str) or mass_policy not in ("native", "wet"):
        raise ValueError("Expected mass_policy to be 'native' or 'wet'")

    if (
        not isinstance(point, str)
        or not point
        or point.strip() != point
        or point.startswith("$$")
        or "," in point
        or "lon/lat" in point.lower()
        or point.splitlines() != [point]
    ):
        raise ValueError("Expected a single-line station name suitable for BLQ")

    _check_geometry(
        latitude_deg, longitude_deg, height_above_sea_m, recorded_elevation_m
    )
    if abs(latitude_deg) > 85:
        raise ValueError(f"Regional {model} integration is limited to ±85° latitude")
    if coastline is None and abs(latitude_deg) > 66:
        raise ValueError(f"{model} stations beyond ±66° require a regional coastline")
    if height_above_sea_m < 0:
        raise ValueError("Expected a nonnegative sensor height above sea level")

    inputs = (local_shoreline, tide_gauge, local_radius_m)
    has_local = any(value is not None for value in inputs)
    if has_local and (coastline is None or any(value is None for value in inputs)):
        raise ValueError(
            "Local attraction requires coastline, local_shoreline, tide_gauge and local_radius_m"
        )

    # Materialize the grid descriptions to check all requested releases
    # before building weights or decoding the first constituent.
    grids = tuple(grids)
    spectrum = None
    if spherical_harmonic_degree is not None:
        from ._spectral import spectral_response

        spectrum = spectral_response(grids, spherical_harmonic_degree)

    local = None
    if has_local:
        from ._local import local_attraction

        local = local_attraction(
            local_shoreline,
            tide_gauge,
            local_radius_m,
            latitude_deg,
            longitude_deg,
            height_above_sea_m,
        )

    lat = float(latitude_deg)
    lon = float(longitude_deg)
    height = float(height_above_sea_m)
    if spectrum is None:
        method = "Spherical convolution with Wang PREM and finite-height attraction"
    else:
        method = (
            f"Spherical harmonics through degree and order {spherical_harmonic_degree} "
            "with Wang PREM and spatial height adjustment"
        )
    is_land = None
    shoreline = None
    if coastline is not None:
        from ._coastline import regional_land
        from ._regional import regional_water

        is_land, shoreline = regional_land(coastline, lat, lon)
        method += f", {shoreline.description} (40-80 km taper)"
        if polar_note and abs(latitude_deg) > 66:
            method += ". " + polar_note

    waves = tuple(wave for grid in grids for wave in grid.waves)
    values = {}
    digests = {}
    distances = []
    for grid in grids:
        regional = None
        if is_land is not None:
            regional = regional_water(
                is_land, grid.latitude, grid.longitude, lat, lon, height, local
            )
        weights, excluded, sources = station_weights(
            grid.latitude,
            grid.longitude,
            lat,
            lon,
            height,
            grid.exclusion_m,
            regional=regional is not None,
            spectrum=spectrum,
        )

        cell_area = None
        if mass_policy == "wet":
            cell_area = partial(
                _area, np.deg2rad(grid.latitude), np.deg2rad(grid.longitude)
            )

        with closing(grid.files):
            for wave, name, raw in grid.files:
                digest = sha256(raw).hexdigest()
                if (
                    grid.expected_sha256 is not None
                    and digest != grid.expected_sha256[wave]
                ):
                    raise ValueError(
                        f"SHA-256 mismatch for {model} ocean height grid {name}"
                    )

                with grid.open_file(raw, name) as field:
                    value, distance = grid.integrate(
                        field, wave, weights, excluded, regional, cell_area=cell_area
                    )
                # Release large NetCDF buffers before expanding the next wave.
                del raw

                values[wave] = value
                digests[wave] = (name, digest)
                if distance is not None:
                    distances.append(distance)

    if shoreline is not None:
        sources += shoreline.sources
    sources += tuple(digests[wave] for wave in waves)

    if local is not None:
        method += ". " + local.method
        sources += local.sources

    return OceanLoadingHarmonics(
        point=point,
        latitude_deg=latitude_deg,
        longitude_deg=longitude_deg,
        height_above_sea_m=height_above_sea_m,
        recorded_elevation_m=recorded_elevation_m,
        model=model,
        method=method,
        mass_policy=mass_policy,
        constituents=waves,
        coefficients_uGal=tuple(values[wave] for wave in waves),
        source_sha256=sources,
        attribution=attribution,
        max_extrapolation_km=max(distances, default=None),
    )
