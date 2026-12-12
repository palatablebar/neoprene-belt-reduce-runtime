"""Anchor-subtracted channel normalization for calender peel-strength features."""

from .contracts import (
    FIXED_SCALE,
    ChannelMomentState,
    NormalizedSlice,
    NormSnapshot,
    NormVersionMismatchError,
)
from .service import PeelForceNormService, float_to_fp

__all__ = [
    "FIXED_SCALE",
    "ChannelMomentState",
    "NormalizedSlice",
    "NormSnapshot",
    "NormVersionMismatchError",
    "PeelForceNormService",
    "float_to_fp",
]
