"""Read and write BLQ ocean loading tables in their native component order."""

import math
import re
from cmath import phase, rect
from dataclasses import dataclass
from hashlib import sha256
from numbers import Real
from pathlib import Path
from typing import NamedTuple

from gmeterpy.models.ocean_loading import OceanLoadingHarmonics

_METHOD_PREFIX = "Integration method: "
_MASS_PREFIX = "Water mass policy:"
# Earlier otl files include atlas credits without a Credit prefix.
_CREDIT_PREFIXES = (
    "Credit: ",
    "Ocean heights from https://doi.org/",
    "Q1 O1 P1 K1 N2 M2 S2 K2 from ",
    "Mm Mf Ssa from RE14, ",
    "CC BY-NC 4.0, https://doi.org/",
    "https://earth.gsfc.nasa.gov/geo/data/ocean-tide-models",
)
_WAVES = ("M2", "S2", "N2", "K2", "K1", "O1", "P1", "Q1", "MF", "MM", "SSA")


class _Layout(NamedTuple):
    components: tuple[str, ...]
    labels: tuple[str, ...]
    marker: str


_LAYOUTS = {
    "displacement": _Layout(
        ("up", "west", "south"), ("RADIAL", "TANGENTL EW", "TANGENTL NS"), "RADI TANG"
    ),
    "gravity": _Layout(("gravity_up",), (), "GRAV"),
    "gravity+tilt": _Layout(
        ("gravity_up", "tilt_east", "tilt_north"),
        ("RADIAL", "TILT E", "TILT N"),
        "GRAV TILT",
    ),
    "strain": _Layout(
        ("strain_nn", "strain_ee", "strain_ne"), ("ENN", "EEE", "ENE"), "STRA"
    ),
}
_TO_MICROGAL = {
    "nm/s2": 0.1,
    "um/s2": 100.0,
    "mgal": 1000.0,
    "ugal": 1.0,
    "0.1mgal": 100.0,
    "0.1mgal=1um/s2": 100.0,
}


def _gravity_factor(unit):
    key = unit.casefold().replace("μ", "u").replace(" ", "")
    key = key.replace("²", "2").replace("**2", "2").replace("^2", "2")
    key = key.replace("*s-2", "/s2")
    if key not in _TO_MICROGAL:
        raise ValueError(f"Unsupported BLQ gravity unit {unit!r}")
    return _TO_MICROGAL[key]


def _finite(value):
    return (
        isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)
    )


def _label(text):
    if (
        not isinstance(text, str)
        or not text
        or text.splitlines() != [text]
        or text.strip() != text
    ):
        raise ValueError("Expected a nonempty single-line BLQ label")
    return " ".join(text.split())


def _check_comments(comments):
    if isinstance(comments, str):
        raise ValueError("Supply BLQ comments as separate lines")
    for comment in comments:
        line = _label(comment).upper()
        if (
            line.startswith(
                (
                    "END TABLE",
                    "END HEADER",
                    "OCEAN LOADING ",
                    "COLUMN ORDER:",
                    "AMPLITUDES (",
                    "PHASES (",
                    "OCEAN TIDE MODEL:",
                    "NUMFMT ",
                )
            )
            or "LON/LAT:" in line
        ):
            raise ValueError("BLQ structural records cannot be supplied as comments")


@dataclass(frozen=True, kw_only=True)
class BLQStation:
    """One named station in a BLQ ocean loading table.

    Parameters
    ----------
    name : str
        Full station label, including any monument identifier.
    longitude_deg, latitude_deg : float
        Geographic longitude east and latitude north in degrees. Longitude
        may be in [−180, 180] or [0, 360]. Latitude is in [−90, 90].
    amplitudes, phases_deg : tuple of tuples of float
        Nonnegative amplitudes in the parent table's units and Greenwich
        lags in degrees. Rows follow `BLQTable.components`. Columns follow
        `BLQTable.constituents`. A zero amplitude with lag 720 denotes an
        unavailable value. A zero amplitude with ordinary lag is valid.
    height_m : float, optional
        Reported height in metres. Its reference depends on the product.
        Leave unspecified if the position record has only two coordinates.
    comments : tuple of str, optional
        Station-specific comment lines without the BLQ comment prefix,
        excluding the position record.
    """

    name: str
    longitude_deg: float
    latitude_deg: float
    amplitudes: tuple[tuple[float, ...], ...]
    phases_deg: tuple[tuple[float, ...], ...]
    height_m: float | None = None
    comments: tuple[str, ...] = ()

    def __post_init__(self):
        if _label(self.name).startswith("$$"):
            raise ValueError("Invalid BLQ station name")

        # Keep a snapshot even when the caller supplies mutable NumPy rows.
        object.__setattr__(self, "amplitudes", tuple(map(tuple, self.amplitudes)))
        object.__setattr__(self, "phases_deg", tuple(map(tuple, self.phases_deg)))
        _check_comments(self.comments)
        object.__setattr__(self, "comments", tuple(self.comments))

        if not _finite(self.longitude_deg) or not -180 <= self.longitude_deg <= 360:
            raise ValueError("Invalid BLQ longitude")
        if not _finite(self.latitude_deg) or abs(self.latitude_deg) > 90:
            raise ValueError("Invalid BLQ latitude")
        if self.height_m is not None and not _finite(self.height_m):
            raise ValueError("Invalid BLQ station height")


@dataclass(frozen=True, kw_only=True)
class BLQTable:
    """Ocean loading amplitudes and phase lags for one or more stations.

    Components retain the file's directions and units. Only an explicit
    call to `gravity_harmonics` converts gravity for prediction.

    Parameters
    ----------
    quantity : {'displacement', 'gravity', 'gravity+tilt', 'strain'}
        Displacement is up, west, south. Gravity is up, with optional east
        and north tilt. Strain is north-north, east-east, north-east.
    units : tuple of str
        One declared amplitude unit per component, for example
        ``("m", "m", "m")`` or ``("nm/s2", "nrad", "nrad")``. Legacy tilt
        scales can be ambiguous. The original values and labels are kept.
    stations : tuple of BLQStation
        One or more uniquely named stations, in file order.
    constituents : tuple of str, optional
        Eleven distinct wave names in column order. The default is M2, S2,
        N2, K2, K1, O1, P1, Q1, MF, MM, SSA.
    model : str, optional
        Ocean tide model description, including any separate source for Ssa.
    comments : tuple of str, optional
        Additional header comments, without the BLQ comment prefix.
    source_sha256 : str, optional
        SHA-256 digest of the exact input bytes when read from a file.

    Raises
    ------
    ValueError
        For incompatible rows, missing or duplicate constituents, invalid
        values or inconsistent component and station metadata.

    Notes
    -----
    See Onsala's ocean tide loading definitions [1]_ and the BLQ layouts
    in the tide loading software ttimm 1.14 [2]_. This table represents
    the supplied waves only. The interpretation of Ssa, including any
    seasonal signal, depends on the ocean model.

    References
    ----------
    .. [1] https://barre.oso.chalmers.se/loading/BLQ_phases.html
    .. [2] https://barre.oso.chalmers.se/hgs/ttimm/index.html
    """

    quantity: str
    units: tuple[str, ...]
    stations: tuple[BLQStation, ...]
    constituents: tuple[str, ...] = _WAVES
    model: str | None = None
    comments: tuple[str, ...] = ()
    source_sha256: str | None = None

    @property
    def components(self):
        """Names of the amplitude and phase rows in their common order."""
        return _LAYOUTS[self.quantity].components

    def __post_init__(self):
        object.__setattr__(self, "constituents", tuple(self.constituents))
        object.__setattr__(self, "stations", tuple(self.stations))
        object.__setattr__(self, "units", tuple(self.units))
        if self.quantity not in _LAYOUTS:
            raise ValueError(f"Unsupported BLQ quantity {self.quantity!r}")
        if len(self.constituents) != len(_WAVES) or set(self.constituents) != set(
            _WAVES
        ):
            raise ValueError(
                "Expected the eleven distinct BLQ constituents including Ssa"
            )
        if len(self.units) != len(self.components):
            raise ValueError("Expected one BLQ amplitude unit per component")
        for unit in self.units:
            if re.search(r"[,;]|\s/\s", _label(unit)):
                raise ValueError("Supply a separate unit for each BLQ component")

        _check_comments(self.comments)
        object.__setattr__(self, "comments", tuple(self.comments))
        if self.model is not None:
            _label(self.model)
        if not all(isinstance(s, BLQStation) for s in self.stations):
            raise TypeError("Expected BLQStation records")
        if not self.stations or len({s.name for s in self.stations}) != len(
            self.stations
        ):
            raise ValueError("Expected one or more uniquely named BLQ stations")
        if self.source_sha256 is not None and not re.fullmatch(
            "[0-9a-f]{64}", self.source_sha256
        ):
            raise ValueError("Invalid BLQ source digest")

        for station in self.stations:
            _check_rows(station, len(self.components))
            if self.quantity.startswith("gravity"):
                _check_scale(station.comments, self.units)

    def gravity_harmonics(
        self, station=None, *, height_above_sea_m=None, recorded_elevation_m=None
    ):
        """Convert one station's upward BLQ gravity to downward effects in µGal.

        Parameters
        ----------
        station : str, optional
            Full case-sensitive station label. Required for a multi-site file.
        height_above_sea_m : float, optional
            Height above the water reference used to calculate attraction,
            in metres. Supply this when the gravity record omits height.
            If both values are present they must agree.
        recorded_elevation_m : float, optional
            Elevation in the instrument record, in metres. By default the
            GABL provider checks against the sensor height.

        Returns
        -------
        gmeterpy.models.ocean_loading.OceanLoadingHarmonics
            One coefficient per available gravity wave in file order. For
            amplitude A converted to µGal and Greenwich lag g in radians,
            the downward coefficient is −A exp(−i g). The predictor applies
            the correction sign. Tilt rows do not enter the result.
            Header lines marked ``Credit:`` provide source attribution.
            An ``Integration method:`` comment identifies the original
            calculation. Without it the method is reported as BLQ gravity.
            A ``Water mass policy:`` comment in the header or at the
            selected station gives the policy used to prepare the waves.
            Without a declaration the policy is ``"unspecified"``.
            Recognised preparation hashes and maximum extrapolation
            distances from ``otl`` are retained. The digest of the BLQ
            itself is computed separately from the original bytes.

        Raises
        ------
        ValueError
            If there is no gravity component, the station is ambiguous or
            absent, its height is missing or conflicting, or no wave is valid.
            Also raised for empty or conflicting water mass declarations
            or conflicting preparation records.

        Notes
        -----
        Check the WGS84 station position and the reference of the reported
        height against the loading calculation. The mass policy is
        descriptive metadata. Reading a file never adjusts its waves.
        BLQ coordinates may be rounded. The GABL provider still requires
        the station geometry to agree with the observation record.
        """
        if "gravity_up" not in self.components:
            raise ValueError("This BLQ table has no gravity component")
        if station is None and len(self.stations) != 1:
            raise ValueError("Select a BLQ station by name")
        site = next(
            (s for s in self.stations if station is None or s.name == station), None
        )
        if site is None:
            raise ValueError(f"Unknown BLQ station {station!r}")

        height = site.height_m
        if height is None:
            if height_above_sea_m is None:
                raise ValueError(
                    "Supply height_above_sea_m for a BLQ record without height"
                )
            height = height_above_sea_m
        elif height_above_sea_m is not None and height_above_sea_m != height:
            raise ValueError("Sensor height conflicts with the BLQ station height")

        factor = _gravity_factor(self.units[0])
        coefficients = {}
        for wave, amplitude, lag in zip(
            self.constituents, site.amplitudes[0], site.phases_deg[0], strict=True
        ):
            if lag != 720:
                coefficients[wave] = rect(
                    -float(amplitude) * factor, -math.radians(lag)
                )

        longitude = site.longitude_deg
        if longitude > 180:
            longitude -= 360

        declared, distance = _preparation(self.comments + site.comments)
        return OceanLoadingHarmonics(
            point=site.name,
            latitude_deg=site.latitude_deg,
            longitude_deg=longitude,
            height_above_sea_m=height,
            recorded_elevation_m=recorded_elevation_m,
            model=self.model or _site_model(site.comments),
            method=next(
                (
                    line.removeprefix(_METHOD_PREFIX)
                    for line in self.comments
                    if line.startswith(_METHOD_PREFIX)
                ),
                "BLQ gravity",
            ),
            mass_policy=_mass_policy(self.comments + site.comments),
            constituents=tuple(coefficients),
            coefficients_uGal=tuple(coefficients.values()),
            source_sha256=(("blq", self.source_sha256),) if self.source_sha256 else (),
            declared_sha256=declared,
            max_extrapolation_km=distance,
            attribution=tuple(
                line.removeprefix("Credit: ")
                for line in self.comments
                if line.startswith(_CREDIT_PREFIXES)
            ),
        )

    @classmethod
    def from_gravity(cls, harmonics):
        """Prepare a gravity-only BLQ table from a downward gravity response.

        Parameters
        ----------
        harmonics : gmeterpy.models.ocean_loading.OceanLoadingHarmonics
            Station coefficients in µGal with Greenwich lag convention.

        Returns
        -------
        BLQTable
            Upward amplitudes in nm/s² and lags in degrees, in BLQ order.
            Missing waves have zero amplitude and the unavailable lag 720.
            The station height is the height above sea level. BLQ has no
            separate field for instrument elevation or integration inputs.
            The header retains source credits and records the calculation
            method, including the cutoff of a finite spherical harmonic
            sum, in an ``Integration method:`` comment. A separate
            ``Water mass policy:`` comment preserves the treatment of
            ocean mass without changing the standard BLQ rows.

        Raises
        ------
        TypeError
            If the argument is not a station gravity solution.
        ValueError
            If a label or comment contains a reserved BLQ field.

        Examples
        --------
        >>> from gmeterpy.io import BLQTable
        >>> from gmeterpy.models.ocean_loading import OceanLoadingHarmonics
        >>> site = OceanLoadingHarmonics(
        ...     point="A", latitude_deg=48, longitude_deg=15, height_above_sea_m=250,
        ...     model="Synthetic", method="Example", mass_policy="wet",
        ...     constituents=("M2",), coefficients_uGal=(1.25 - 0.75j,),
        ... )
        >>> table = BLQTable.from_gravity(site)
        >>> table.gravity_harmonics().mass_policy
        'wet'
        """
        if not isinstance(harmonics, OceanLoadingHarmonics):
            raise TypeError("Expected OceanLoadingHarmonics for one station")

        values = dict(
            zip(harmonics.constituents, harmonics.coefficients_uGal, strict=True)
        )
        amplitudes, lags = [], []
        for name in _WAVES:
            if name in values:
                upward = -complex(values[name])
                amplitudes.append(10 * abs(upward))
                lags.append(-math.degrees(phase(upward)) if upward else 0.0)
            else:
                amplitudes.append(0.0)
                lags.append(720.0)

        site = BLQStation(
            name=harmonics.point,
            latitude_deg=harmonics.latitude_deg,
            longitude_deg=harmonics.longitude_deg,
            height_m=harmonics.height_above_sea_m,
            comments=("SCF=1.0E+04",),
            amplitudes=(tuple(amplitudes),),
            phases_deg=(tuple(lags),),
        )
        return cls(
            quantity="gravity",
            units=("nm/s2",),
            stations=(site,),
            model=harmonics.model,
            comments=(
                *(f"Credit: {line}" for line in harmonics.attribution),
                _METHOD_PREFIX + " ".join(harmonics.method.split()),
                _MASS_PREFIX + " " + " ".join(harmonics.mass_policy.split()),
            ),
        )


def _check_rows(station, count):
    for group in (station.amplitudes, station.phases_deg):
        if len(group) != count or any(len(row) != len(_WAVES) for row in group):
            raise ValueError(
                f"Expected {count} rows of eleven values for {station.name}"
            )
    for amplitudes, lags in zip(station.amplitudes, station.phases_deg, strict=True):
        for amplitude, lag in zip(amplitudes, lags, strict=True):
            if not _finite(amplitude) or amplitude < 0:
                raise ValueError("Expected finite nonnegative BLQ amplitudes")
            if not _finite(lag) or (
                abs(lag) > 360 and not (lag == 720 and amplitude == 0)
            ):
                raise ValueError("Invalid BLQ phase lag or missing-wave marker")


def _check_scale(notes, units):
    # Onsala has already scaled mGal and microradians into the header units.
    # Legacy gravity+tilt records can give just the gravity scale.
    factor = _gravity_factor(units[0])
    tilt_scales = {"nrad": 1000, "urad": 1, "0.1urad": 10}
    for line in notes:
        line = re.sub(r"\s*,\s*", ",", line)
        for match in re.finditer(r"\bSCF\s*=\s*(\S*)", line, re.I):
            scales = [_number(field) for field in match[1].split(",")]
            if len(scales) not in (1, len(units)):
                raise ValueError("Expected one BLQ scale or one per component")
            if any(not math.isfinite(scale) or scale <= 0 for scale in scales):
                raise ValueError("Expected positive finite BLQ scale factors")
            if not math.isclose(scales[0] * factor, 1000.0):
                raise ValueError("BLQ station scale conflicts with gravity units")

            for index, scale in enumerate(scales[1:], start=1):
                unit = units[index].casefold().replace("μ", "u").replace(" ", "")
                if unit in tilt_scales and not math.isclose(scale, tilt_scales[unit]):
                    raise ValueError("BLQ station scale conflicts with tilt units")


def _preparation(notes):
    """Read only labelled input digests and distances emitted by otl."""
    declared = {}
    distance = None
    for line in notes:
        match = re.fullmatch(r"SHA256 ([\w.+-]+) ([0-9a-f]{64})", line)
        if match:
            name, digest = match.groups()
            if declared.setdefault(name, digest) != digest:
                raise ValueError(f"Conflicting BLQ input digests for {name}")

        match = re.fullmatch(
            r"Maximum regional(?: and local)? extrapolation (\d+(?:\.\d+)?) km", line
        )
        if match:
            value = float(match[1])
            if distance is not None and value != distance:
                raise ValueError("Conflicting BLQ extrapolation distances")
            distance = value

    return tuple(declared.items()), distance


def _mass_policy(notes):
    policies = {
        line.removeprefix(_MASS_PREFIX).strip()
        for line in notes
        if line.startswith(_MASS_PREFIX)
    }
    if "" in policies or len(policies) > 1:
        raise ValueError("Empty or conflicting BLQ water mass policy")
    return next(iter(policies), "unspecified")


def _site_model(notes):
    for line in notes:
        if match := re.match(r"(?:Complete )?(.+?)(?:_PP)? +ID *:", line, re.I):
            return match[1]
    return "unspecified"


def _number(field):
    if not re.fullmatch(
        r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eEdD][+-]?[0-9]+)?", field
    ):
        raise ValueError(f"Invalid numeric BLQ field {field!r}")
    return float(field.upper().replace("D", "E"))


def _header(lines):
    """Separate structural declarations from the provider's free-text notes."""
    title = re.fullmatch(r"Ocean (?:tide )?loading (.+)", _label(lines[0]), re.I)
    if not title:
        raise ValueError("Expected an ocean loading BLQ header")
    quantity = re.sub(r" *(?:\+| and ) *", "+", title[1].lower())
    if quantity not in _LAYOUTS:
        raise ValueError(f"Unsupported BLQ quantity {quantity!r}")
    layout = _LAYOUTS[quantity]

    waves = units = model = None
    labels = []
    comments = []
    groups = []
    for raw in lines[1:]:
        line = " ".join(raw.upper().split())
        if (
            not line
            or line in ("ROW ORDER:", "END HEADER")
            or line.startswith("NUMFMT ")
        ):
            continue
        if line.startswith("COLUMN ORDER:"):
            if waves is not None:
                raise ValueError("Duplicate BLQ column order")
            waves = tuple(line.partition(":")[2].split())
        elif match := re.fullmatch(r"AMPLITUDES *\((.+)\)", raw, re.I):
            groups.append("amplitude")
            units = tuple(
                re.split(r"\s*(?:[,;]|/(?!s[²2*^]))\s*", match[1].strip(), flags=re.I)
            )
            if quantity == "gravity+tilt" and len(units) == 2:
                units += (units[-1],)
            elif len(units) == 1 and quantity != "gravity+tilt":
                units *= len(layout.components)
        elif re.fullmatch(r"PHASES *\((?:DEG|DEGREES)\)", line):
            groups.append("phase")
        elif line.startswith("OCEAN TIDE MODEL:"):
            description = raw.partition(":")[2].strip()
            if model is not None and model != description:
                raise ValueError("Conflicting BLQ ocean tide models")
            model = description
        elif re.fullmatch(r"E[ _]?(?:NN|EE|NE)", line):
            labels.append(line.replace(" ", "").replace("_", ""))
        elif line in (
            "RADIAL",
            "GRAVITY",
            "TILT E",
            "TILT N",
            "TANGENTL EW",
            "TANGENTL NS",
        ):
            labels.append("RADIAL" if line == "GRAVITY" else line)
        elif raw.startswith((_METHOD_PREFIX, _MASS_PREFIX)):
            # The calculation description can mention the downward
            # gravity response. BLQ amplitudes are still upward positive.
            comments.append(raw)
        elif re.match(r"(?:SCALE|FACTOR) *:", line):
            raise ValueError("Unsupported BLQ amplitude scale override")
        elif re.search(r"\bGRAVITY\b.*(?:DOWN|NEGATIVE)", line):
            raise ValueError("Expected upward-positive BLQ gravity")
        elif re.search(
            r"\bPHASE\b.*(?:LOCAL|LEAD|NEGATIVE|RELATIVE TO (?!GREENWICH))", line
        ):
            raise ValueError("Expected positive Greenwich phase lags")
        else:
            comments.append(raw)

    if not waves or groups != ["amplitude", "phase"]:
        raise ValueError(
            "Expected BLQ column order, amplitude units and phases in degrees"
        )
    expected = layout.labels or ("RADIAL",)
    if labels and tuple(labels) != expected * 2:
        raise ValueError("BLQ row order conflicts with the declared components")
    return quantity, waves, units, model, tuple(comments)


def _station(name, notes, rows, layout):
    position = None
    comments = []
    for line in notes:
        if match := re.fullmatch(r"(.*?)lon/lat\s*:\s*(.+)", line, re.I):
            if position is not None:
                raise ValueError(f"Duplicate BLQ position for {name}")
            prefix = " ".join(match[1].upper().split())
            marker = re.search(r"\b(RADI TANG|GRAV TILT|GRAV|STRA(?:IN)?)$", prefix)
            if marker and marker[1].removesuffix("IN") != layout.marker:
                raise ValueError("Station type conflicts with BLQ header")
            # The position comment can repeat just the site code, without
            # the monument identifier printed on the station line.
            if marker:
                identifier = prefix[: marker.start()].partition(",")[0].strip()
                full_name = _label(name).upper()
                if (
                    identifier
                    and identifier != full_name
                    and not full_name.startswith(identifier + " ")
                ):
                    raise ValueError(
                        f"BLQ position belongs to a different station than {name}"
                    )
            position = tuple(_number(field) for field in match[2].split())
        elif line:
            comments.append(line)
    if position is None or len(position) not in (2, 3):
        raise ValueError(
            f"Expected BLQ longitude, latitude and optional height for {name}"
        )

    n = len(layout.components)
    return BLQStation(
        name=name,
        longitude_deg=position[0],
        latitude_deg=position[1],
        height_m=position[2] if len(position) == 3 else None,
        comments=tuple(comments),
        amplitudes=tuple(rows[:n]),
        phases_deg=tuple(rows[n:]),
    )


def _table_lines(text):
    """Recognize the plain-text Onsala reply without importing mail metadata."""
    lines = [line for line in text.splitlines() if line.strip()]
    # Some saved replies prefix the mail headers with BLQ comment markers.
    prefix = [s.lstrip("$ ").strip().casefold() for s in lines[:4]]
    if (
        len(prefix) == 4
        and prefix[0].startswith("to:")
        and prefix[1] == "subject: ocean loading values results"
        and prefix[2].startswith("from:")
        and prefix[3] == "content-type: text/plain"
    ):
        start = 4
        while start < len(lines) and lines[start].strip() == "$$":
            start += 1
        lines = lines[start:]

    # A successful reply has empty error and warning fields. Do not discard
    # diagnostics or additional data after a table.
    if len(lines) >= 5 and lines[-5].strip().upper() == "$$ END TABLE":
        footer = [line.strip().casefold() for line in lines[-4:]]
        if footer[0].startswith("token:") and footer[3].startswith("done:"):
            if footer[1:3] != ["errors:", "warnings:"]:
                raise ValueError("Check the errors and warnings in the Onsala reply")
            lines = lines[:-4]
    return lines


def _stations(lines, layout):
    name = None
    notes = []
    rows = []
    for index, raw in enumerate(lines):
        line = raw.strip()
        if line.upper() == "$$ END TABLE":
            if any(rest.strip() != "$$" for rest in lines[index + 1 :]):
                raise ValueError("Unexpected data after BLQ table")
            break
        if line.startswith("$$"):
            if name is not None:
                notes.append(line[2:].strip())
            elif line != "$$":
                raise ValueError("Unexpected comment between BLQ stations")
            continue
        if name is None:
            name = line
            continue

        fields = line.split()
        # In the original (2X,11F7.0) records two full fields can touch.
        if len(fields) != 11 and len(raw) == 79 and raw[:2] == "  ":
            fields = [raw[i : i + 7].strip() for i in range(2, 79, 7)]
        if len(fields) != 11:
            raise ValueError(f"Expected eleven fields in the BLQ row for {name}")
        rows.append(tuple(_number(field) for field in fields))
        if len(rows) == 2 * len(layout.components):
            yield _station(name, notes, rows, layout)
            name = None
            notes = []
            rows = []

    if name is not None:
        raise ValueError(f"Incomplete BLQ station record for {name}")


def read_blq(path):
    """Read all stations and components from a headered ocean loading BLQ file.

    Amplitudes and phase lags retain the input column order and component
    directions. In particular, the two tilt rows in a gravity-and-tilt
    file and the phases of zero amplitudes are preserved.

    Parameters
    ----------
    path : str or pathlib.Path
        UTF-8 BLQ file containing displacement, gravity, gravity with tilt,
        or strain. The header must declare the eleven standard constituents,
        amplitude units and phases in degrees. A station position supplies
        longitude and latitude in degrees and optionally height in metres.
        The plain-text Onsala reply is also accepted when its error and
        warning fields are empty. Mail headers and request identifiers are
        excluded from the table. The digest still covers the entire file.

    Returns
    -------
    BLQTable
        The stations in file order, the common layout, model and comments,
        and a SHA-256 digest computed over the source bytes. To predict a
        gravity correction, select a site with `BLQTable.gravity_harmonics`.

    Raises
    ------
    OSError
        If the file cannot be read.
    ValueError
        For incomplete or inconsistent records, duplicate names, unsupported
        units or phase conventions, or missing position information.

    Notes
    -----
    A station's ``SCF`` describes scaling already applied to the amplitudes.
    Gravity-and-tilt records can supply one gravity scale or three scales
    in radial, east and north order. The reader checks the gravity scale
    against the units and preserves the printed amplitudes and tilt rows.

    Examples
    --------
    Read a synthetic table with one 10 nm/s² upward M2 amplitude.

    >>> from pathlib import Path
    >>> from tempfile import TemporaryDirectory
    >>> from gmeterpy.io import read_blq
    >>> text = '''$$ Ocean loading gravity
    ... $$ COLUMN ORDER: M2 S2 N2 K2 K1 O1 P1 Q1 Mf Mm Ssa
    ... $$ AMPLITUDES (nm/s^2)
    ... $$ PHASES (degrees)
    ... $$ END HEADER
    ... Site
    ... $$ Site, GRAV lon/lat: 15 48 250
    ... 10 0 0 0 0 0 0 0 0 0 0
    ... 0 0 0 0 0 0 0 0 0 0 0
    ... '''
    >>> with TemporaryDirectory() as folder:
    ...     path = Path(folder) / "site.blq"
    ...     _ = path.write_text(text, encoding="utf-8")
    ...     table = read_blq(path)
    >>> table.gravity_harmonics("Site").coefficients_uGal[0].real
    -1.0
    """
    raw = Path(path).read_bytes()
    lines = _table_lines(raw.decode("utf-8-sig"))
    header = []
    for line in lines:
        if not line.lstrip().startswith("$$"):
            break
        header.append(line.strip()[2:].strip())
    if not header:
        raise ValueError("Expected a headered BLQ file")

    quantity, waves, units, model, comments = _header(header)
    stations = tuple(_stations(lines[len(header) :], _LAYOUTS[quantity]))
    return BLQTable(
        quantity=quantity,
        constituents=waves,
        units=units,
        model=model,
        comments=comments,
        stations=stations,
        source_sha256=sha256(raw).hexdigest(),
    )


def _field(value):
    """Use short decimal fields for standard BLQ precision without rounding."""
    value = float(value)
    if value == 0:
        return "0.0"
    if 0 < value < 1 and round(value, 5) == value:
        return f"{value:.5f}"[1:]
    return str(value)


def write_blq(path, table):
    """Write a new BLQ table with all supplied stations and components.

    The output groups amplitude rows before Greenwich phase lags. It keeps
    native units, wave order, unavailable values and descriptive comments.
    Layout declarations and whitespace are standardized.

    Parameters
    ----------
    path : str or pathlib.Path
        Destination in an existing directory. An existing file is preserved.
    table : BLQTable
        A table from `read_blq` or constructed in memory. Use
        `BLQTable.from_gravity` to export a station gravity solution.

    Returns
    -------
    None
        Write a UTF-8 file with one common header. The usual row format
        is two spaces and eleven seven-character fields. Wider numbers are
        preserved with a BLQ NUMFMT declaration. Older fixed-width readers
        may require rounding such values before export.

    Raises
    ------
    TypeError
        If the input is not a BLQ table.
    ValueError
        If a comment would break the BLQ record structure.
    FileExistsError
        If the destination already exists.
    OSError
        If the file cannot be written.

    Examples
    --------
    >>> from pathlib import Path
    >>> from tempfile import TemporaryDirectory
    >>> from gmeterpy.io import BLQStation, BLQTable, read_blq, write_blq
    >>> rows = ((1.0,) * 11, (2.0,) * 11, (3.0,) * 11)
    >>> site = BLQStation(name="A", longitude_deg=15, latitude_deg=48,
    ...                   amplitudes=rows, phases_deg=((0.0,) * 11,) * 3)
    >>> table = BLQTable(quantity="displacement", units=("m",) * 3, stations=(site,))
    >>> with TemporaryDirectory() as folder:
    ...     path = Path(folder) / "site.blq"
    ...     write_blq(path, table)
    ...     read_blq(path).components
    ('up', 'west', 'south')
    """
    if not isinstance(table, BLQTable):
        raise TypeError("Expected a BLQTable")
    layout = _LAYOUTS[table.quantity]
    units = table.units[0] if len(set(table.units)) == 1 else " / ".join(table.units)
    fields = [
        tuple(_field(value) for value in row)
        for station in table.stations
        for row in station.amplitudes + station.phases_deg
    ]
    width = max(7, 1 + max(len(value) for row in fields for value in row))

    lines = [
        f"$$ Ocean loading {table.quantity}",
        "$$ COLUMN ORDER: " + " ".join(f"{wave:>3}" for wave in table.constituents),
        "$$ ROW ORDER:",
        f"$$ AMPLITUDES ({units})",
        *[f"$$   {label}" for label in layout.labels],
        "$$ PHASES (degrees)",
        *[f"$$   {label}" for label in layout.labels],
    ]
    if width != 7:
        lines.append(f"$$ NUMFMT (2X,11F{width}.0)")
    if table.model:
        lines.append(f"$$ Ocean tide model: {table.model}")
    lines.extend(f"$$ {line}" for line in table.comments)
    lines.append("$$ END HEADER")

    rows = iter(fields)
    for station in table.stations:
        position = [station.longitude_deg, station.latitude_deg]
        if station.height_m is not None:
            position.append(station.height_m)
        coords = " ".join(str(float(value)) for value in position)
        lines.extend(("$$", f"  {station.name}"))
        lines.extend(f"$$ {note}" for note in station.comments)
        lines.extend(["$$"] * (2 - len(station.comments)))
        lines.append(f"$$ {station.name}, {layout.marker} lon/lat: {coords}")
        for _ in range(2 * len(table.components)):
            lines.append("  " + "".join(value.rjust(width) for value in next(rows)))
    lines.append("$$ END TABLE")

    # Only remove a partial file if this call created it. In particular,
    # an exclusive-open failure must leave the existing station file alone.
    path = Path(path)
    stream = path.open("x", encoding="utf-8", newline="\n")
    try:
        with stream as destination:
            destination.write("\n".join(lines) + "\n")
    except (OSError, ValueError):
        path.unlink(missing_ok=True)
        raise
