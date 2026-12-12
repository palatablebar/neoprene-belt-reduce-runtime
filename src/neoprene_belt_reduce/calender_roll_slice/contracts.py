"""Data contracts for calendering roll readings and canonical belt slices."""

from __future__ import annotations

from dataclasses import dataclass, field

FEATURE_CHANNELS: tuple[str, ...] = (
    "cord_tension_n",
    "compound_mooney",
    "nip_gap_mm",
    "roll_temp_c",
)

CHANNEL_NAMES: tuple[str, ...] = FEATURE_CHANNELS + ("peel_force_n_mm",)


@dataclass(frozen=True)
class CalenderReading:
    """Raw sensor sample collected along a chloroprene timing belt calender pass."""

    roller_line: str
    belt_lot: str
    gauge_seq: int
    roller_id: str
    sample_ts_ms: int
    cord_tension_n: float
    compound_mooney: float
    nip_gap_mm: float
    roll_temp_c: float
    peel_force_n_mm: float
    roller_weight: float = 1.0
    is_splice: bool = False
    is_padding: bool = False
    recipe_version: int = 1

    def canonical_key(self) -> tuple[str, str, int]:
        return (self.roller_line, self.belt_lot, self.gauge_seq)


@dataclass(frozen=True)
class CanonicalSlice:
    """Validated, causally eligible, non-masked calender reading ready for scaling."""

    roller_line: str
    belt_lot: str
    gauge_seq: int
    roller_id: str
    shard_id: str
    sample_ts_ms: int
    cord_tension_n: float
    compound_mooney: float
    nip_gap_mm: float
    roll_temp_c: float
    peel_force_n_mm: float
    roller_weight: float
    recipe_version: int

    @property
    def canonical_key(self) -> tuple[str, str, int]:
        return (self.roller_line, self.belt_lot, self.gauge_seq)

    def channel_map(self) -> dict[str, float]:
        return {
            "cord_tension_n": self.cord_tension_n,
            "compound_mooney": self.compound_mooney,
            "nip_gap_mm": self.nip_gap_mm,
            "roll_temp_c": self.roll_temp_c,
            "peel_force_n_mm": self.peel_force_n_mm,
        }


@dataclass(frozen=True)
class SliceFilterPolicy:
    """Intake gating parameters for causal cutoff and shard bucketing."""

    cutoff_ts_ms: int | None = None
    num_shards: int = 4
    min_roller_weight: float = 1e-6
    deduplicate_canonical_key: bool = True
    allowed_recipe_version: int | None = None
    nip_gap_min_mm: float | None = None
    nip_gap_max_mm: float | None = None


@dataclass(frozen=True)
class RejectionEntry:
    """Record describing why a raw reading was filtered from the active batch."""

    canonical_key: tuple[str, str, int]
    roller_id: str
    reason: str


@dataclass(frozen=True)
class SliceBatchResult:
    """Result of filtering, canonicalizing, and sharding a raw reading batch."""

    accepted: tuple[CanonicalSlice, ...]
    rejected: tuple[RejectionEntry, ...]
    shards: dict[str, tuple[CanonicalSlice, ...]]
    cutoff_ts_ms: int | None
    mask_counts: dict[str, int] = field(default_factory=dict)
