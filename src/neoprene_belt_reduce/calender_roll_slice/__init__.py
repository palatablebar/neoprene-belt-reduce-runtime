"""Calendering roll slice ingestion, causal gating, and canonical bucketing."""

from .contracts import (
    CHANNEL_NAMES,
    FEATURE_CHANNELS,
    CalenderReading,
    CanonicalSlice,
    RejectionEntry,
    SliceBatchResult,
    SliceFilterPolicy,
)
from .service import CalenderRollSliceService

__all__ = [
    "CHANNEL_NAMES",
    "FEATURE_CHANNELS",
    "CalenderReading",
    "CanonicalSlice",
    "RejectionEntry",
    "SliceBatchResult",
    "SliceFilterPolicy",
    "CalenderRollSliceService",
]
