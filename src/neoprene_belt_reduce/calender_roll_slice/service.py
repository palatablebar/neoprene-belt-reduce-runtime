"""Service implementing causal gating, mask isolation, and canonical sharding."""

from __future__ import annotations

import hashlib
import math
from typing import Iterable, Mapping, Sequence

from .contracts import (
    CHANNEL_NAMES,
    CalenderReading,
    CanonicalSlice,
    RejectionEntry,
    SliceBatchResult,
    SliceFilterPolicy,
)


def _is_finite_real(value: object) -> bool:
    if isinstance(value, bool):
        return False
    if not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


class CalenderRollSliceService:
    """Validates multi-roller calender samples and assigns canonical shard buckets."""

    def __init__(self, default_num_shards: int = 4) -> None:
        if default_num_shards < 1:
            raise ValueError("default_num_shards must be >= 1")
        self._default_num_shards = default_num_shards

    def compute_shard_id(
        self,
        roller_line: str,
        belt_lot: str,
        gauge_seq: int,
        num_shards: int | None = None,
    ) -> str:
        """Compute deterministic shard identifier from the canonical belt key."""
        buckets = num_shards if num_shards is not None else self._default_num_shards
        if buckets < 1:
            raise ValueError("num_shards must be >= 1")
        key_bytes = f"{roller_line}|{belt_lot}|{gauge_seq}".encode("utf-8")
        digest = hashlib.sha256(key_bytes).digest()
        bucket_idx = int.from_bytes(digest[:8], "big") % buckets
        return f"shard-{bucket_idx:02d}"

    def parse_readings(self, raw_rows: Sequence[Mapping[str, object]]) -> tuple[CalenderReading, ...]:
        """Parse dictionary payloads into typed CalenderReading objects."""
        parsed: list[CalenderReading] = []
        for idx, row in enumerate(raw_rows):
            try:
                reading = CalenderReading(
                    roller_line=str(row["roller_line"]),
                    belt_lot=str(row["belt_lot"]),
                    gauge_seq=int(row["gauge_seq"]),
                    roller_id=str(row["roller_id"]),
                    sample_ts_ms=int(row["sample_ts_ms"]),
                    cord_tension_n=float(row["cord_tension_n"]),
                    compound_mooney=float(row["compound_mooney"]),
                    nip_gap_mm=float(row["nip_gap_mm"]),
                    roll_temp_c=float(row["roll_temp_c"]),
                    peel_force_n_mm=float(row["peel_force_n_mm"]),
                    roller_weight=float(row.get("roller_weight", 1.0)),
                    is_splice=bool(row.get("is_splice", False)),
                    is_padding=bool(row.get("is_padding", False)),
                    recipe_version=int(row.get("recipe_version", 1)),
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Malformed calender reading at index {idx}: {exc}") from exc
            parsed.append(reading)
        return tuple(parsed)

    def _rejection_reason(self, reading: CalenderReading, policy: SliceFilterPolicy) -> str | None:
        if reading.is_padding:
            return "padding_masked"
        if reading.is_splice:
            return "splice_masked"
        if not reading.roller_line or not reading.belt_lot or not reading.roller_id:
            return "missing_identifier"
        if reading.gauge_seq < 0 or reading.sample_ts_ms < 0:
            return "invalid_sequence_or_ts"
        if policy.allowed_recipe_version is not None:
            if reading.recipe_version != policy.allowed_recipe_version:
                return "recipe_version_mismatch"
        if policy.cutoff_ts_ms is not None and reading.sample_ts_ms > policy.cutoff_ts_ms:
            return "future_timestamp_cutoff"
        if not _is_finite_real(reading.roller_weight):
            return "non_finite_weight"
        if float(reading.roller_weight) < policy.min_roller_weight:
            return "non_positive_weight"
        if policy.nip_gap_min_mm is not None and reading.nip_gap_mm < policy.nip_gap_min_mm:
            return "nip_gap_out_of_range"
        if policy.nip_gap_max_mm is not None and reading.nip_gap_mm > policy.nip_gap_max_mm:
            return "nip_gap_out_of_range"
        for channel in CHANNEL_NAMES:
            val = getattr(reading, channel)
            if not _is_finite_real(val):
                return f"non_finite_{channel}"
        return None

    def ingest_batch(
        self,
        readings: Iterable[CalenderReading],
        policy: SliceFilterPolicy | None = None,
    ) -> SliceBatchResult:
        """Filter, causally gate, deduplicate, sort, and shard raw readings."""
        active_policy = policy or SliceFilterPolicy(num_shards=self._default_num_shards)
        rejected: list[RejectionEntry] = []
        mask_counts: dict[str, int] = {}
        accepted_raw: list[CanonicalSlice] = []

        for reading in readings:
            reason = self._rejection_reason(reading, active_policy)
            if reason is not None:
                rejected.append(
                    RejectionEntry(
                        canonical_key=reading.canonical_key(),
                        roller_id=reading.roller_id,
                        reason=reason,
                    )
                )
                mask_counts[reason] = mask_counts.get(reason, 0) + 1
                continue

            shard_id = self.compute_shard_id(
                reading.roller_line,
                reading.belt_lot,
                reading.gauge_seq,
                num_shards=active_policy.num_shards,
            )
            accepted_raw.append(
                CanonicalSlice(
                    roller_line=reading.roller_line,
                    belt_lot=reading.belt_lot,
                    gauge_seq=reading.gauge_seq,
                    roller_id=reading.roller_id,
                    shard_id=shard_id,
                    sample_ts_ms=reading.sample_ts_ms,
                    cord_tension_n=float(reading.cord_tension_n),
                    compound_mooney=float(reading.compound_mooney),
                    nip_gap_mm=float(reading.nip_gap_mm),
                    roll_temp_c=float(reading.roll_temp_c),
                    peel_force_n_mm=float(reading.peel_force_n_mm),
                    roller_weight=float(reading.roller_weight),
                    recipe_version=reading.recipe_version,
                )
            )

        accepted_raw.sort(
            key=lambda item: (
                item.roller_line,
                item.belt_lot,
                item.gauge_seq,
                item.sample_ts_ms,
                item.roller_id,
            )
        )

        deduped: list[CanonicalSlice] = []
        seen_keys: set[tuple[str, str, int]] = set()
        for sl in accepted_raw:
            if active_policy.deduplicate_canonical_key and sl.canonical_key in seen_keys:
                rejected.append(
                    RejectionEntry(
                        canonical_key=sl.canonical_key,
                        roller_id=sl.roller_id,
                        reason="duplicate_canonical_key",
                    )
                )
                mask_counts["duplicate_canonical_key"] = (
                    mask_counts.get("duplicate_canonical_key", 0) + 1
                )
                continue
            seen_keys.add(sl.canonical_key)
            deduped.append(sl)

        shard_buckets: dict[str, list[CanonicalSlice]] = {}
        for sl in deduped:
            shard_buckets.setdefault(sl.shard_id, []).append(sl)
        ordered_shards = {
            shard_id: tuple(shard_buckets[shard_id])
            for shard_id in sorted(shard_buckets.keys())
        }

        return SliceBatchResult(
            accepted=tuple(deduped),
            rejected=tuple(rejected),
            shards=ordered_shards,
            cutoff_ts_ms=active_policy.cutoff_ts_ms,
            mask_counts=mask_counts,
        )

    def partition_micro_batches(
        self,
        slices: Sequence[CanonicalSlice],
        batch_size: int,
    ) -> tuple[tuple[CanonicalSlice, ...], ...]:
        """Split a slice sequence into contiguous micro-batches."""
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        return tuple(
            tuple(slices[idx : idx + batch_size])
            for idx in range(0, len(slices), batch_size)
        )

    def partition_by_roller_line(
        self,
        slices: Sequence[CanonicalSlice],
    ) -> dict[str, tuple[CanonicalSlice, ...]]:
        """Group canonical slices deterministically by calendering roller line."""
        grouped: dict[str, list[CanonicalSlice]] = {}
        for sl in slices:
            grouped.setdefault(sl.roller_line, []).append(sl)
        return {
            line: tuple(
                sorted(
                    items,
                    key=lambda item: (item.roller_line, item.belt_lot, item.gauge_seq),
                )
            )
            for line, items in sorted(grouped.items())
        }
