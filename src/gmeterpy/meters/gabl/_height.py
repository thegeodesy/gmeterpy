"""Apply a local vertical profile to screened GABL results."""

from dataclasses import dataclass

import numpy as np
from thegeodesy import u
from thegeodesy.metrology import magnitude_in

from gmeterpy.models import VerticalGravityProfile


@dataclass(frozen=True)
class HeightTransfer:
    """A fixed target and profile, applied once after each screening."""

    profile: VerticalGravityProfile
    target_m: float
    allow_extrapolation: bool

    @classmethod
    def bind(cls, project, height, profile, datum, allow_extrapolation):
        previous = project._transfer
        if previous is not None:
            if profile is None:
                profile = previous.profile
            if datum is None:
                datum = previous.profile.height_datum

        if not isinstance(profile, VerticalGravityProfile):
            raise TypeError("Supply a VerticalGravityProfile for the first transfer")
        if not isinstance(height, u.Quantity) or height.ndim != 0:
            raise TypeError("Expected a scalar height with length units")
        target = float(magnitude_in(height, u.m))
        if not np.isfinite(target):
            raise ValueError("Expected a finite reference height")
        if not isinstance(allow_extrapolation, bool):
            raise TypeError("allow_extrapolation must be a boolean")

        if datum is None:
            datum = project.meta.get("height_datum")
        if datum != profile.height_datum or (
            previous is not None and datum != previous.profile.height_datum
        ):
            raise ValueError(
                "Declare the same local height datum for setup and profile"
            )
        return cls(profile, target, allow_extrapolation)

    @staticmethod
    def heights(project):
        """Read effective heights in metres from the original drop rows."""
        if "h_eff" not in project.data:
            raise ValueError("Missing effective heights for GABL transfer")
        heights = project.data.h_eff.to_numpy(dtype=float, na_value=np.nan)
        return u.Quantity(heights, project.units.get("h_eff", u.m)).m_as(u.m)

    def apply(self, project, data):
        """Add the transfer to a detached table, preserving original geometry."""
        reserved = {
            "c_height",
            "g_before_transfer",
            "reference_height_m",
            "extrapolated",
        }
        conflicts = reserved.intersection(data.columns)
        if conflicts:
            raise ValueError(
                f"Height transfer conflicts with columns {sorted(conflicts)}"
            )

        profile = self.profile
        if "station" not in data or not data.station.isin([profile.station]).all():
            raise ValueError("Profile station must match the GABL station name")
        if project.meta.get(
            "height_datum", profile.height_datum
        ) != profile.height_datum or (
            "height_datum" in data
            and not data.height_datum.isin([profile.height_datum]).all()
        ):
            raise ValueError(
                "Profile height datum differs from the recorded setup datum"
            )
        if project.units.get("g", u.uGal) != u.uGal:
            raise ValueError("GABL height transfer requires gravity in µGal")

        source = self.heights(project)
        accepted = data.accepted.to_numpy(dtype=bool)
        valid = np.isfinite(source)
        if not valid[accepted].all():
            raise ValueError(
                "Expected a finite effective height for each accepted drop"
            )

        if profile.height_range is None:
            outside = np.ones(len(source), dtype=bool)
        else:
            low, high = profile.height_range
            outside = (
                ~valid
                | (source < low)
                | (source > high)
                | (not low <= self.target_m <= high)
            )
        if not self.allow_extrapolation and outside[accepted].any():
            raise ValueError(
                "Profile coverage must include accepted heights and target"
            )

        # A rejected group can lie outside the survey. Keep its original
        # values and flags without silently extrapolating the polynomial.
        evaluate = valid if self.allow_extrapolation else ~outside
        change = np.full(len(source), np.nan)
        change[evaluate] = profile.difference(source[evaluate], self.target_m)
        if not np.isfinite(change[accepted]).all():
            raise ValueError("Nonfinite gravity change in height transfer")

        return data.assign(
            h_eff=source,
            reference_height_m=self.target_m,
            extrapolated=outside,
            g_before_transfer=data.g_result,
            c_height=change,
            g_result=data.g_result + change,
        )
