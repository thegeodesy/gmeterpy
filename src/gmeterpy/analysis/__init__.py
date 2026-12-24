"""Statistical methods for gravimetric observations."""

from .descriptive import rms
from .rejection import sigma_clip_mask

__all__ = ["rms", "sigma_clip_mask"]
