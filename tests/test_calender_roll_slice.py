"""Unit tests for calender_roll_slice intake, causal gating, and canonical bucketing."""

from __future__ import annotations

import math
import unittest

from neoprene_belt_reduce.calender_roll_slice import (
    CalenderReading,
    CalenderRollSliceService,
    SliceFilterPolicy,
)


def _sample(
    seq: int = 1,
    line: str = "CAL-LINE-01",
    lot: str = "CR-LOT-01",
    roller: str = "TOP-NIP-A",
    ts: int = 1_000,
    tension: float = 240.0,
    peel: float = 18.5,
    weight: float = 1.0,
    is_splice: bool = False,
    is_padding: bool = False,
    version: int = 1,
    nip: float = 1.45,
) -> CalenderReading:
    return CalenderReading(
        roller_line=line,
        belt_lot=lot,
        gauge_seq=seq,
        roller_id=roller,
        sample_ts_ms=ts,
        cord_tension_n=tension,
        compound_mooney=48.0,
        nip_gap_mm=nip,
        roll_temp_c=78.0,
        peel_force_n_mm=peel,
        roller_weight=weight,
        is_splice=is_splice,
        is_padding=is_padding,
        recipe_version=version,
    )


class TestCalenderRollSlice(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = CalenderRollSliceService(default_num_shards=4)

    def test_causal_cutoff_rejects_future_readings(self) -> None:
        rows = [_sample(seq=1, ts=1000), _sample(seq=2, ts=1500), _sample(seq=3, ts=2001)]
        res = self.svc.ingest_batch(rows, SliceFilterPolicy(cutoff_ts_ms=2000))
        self.assertEqual([s.gauge_seq for s in res.accepted], [1, 2])
        self.assertEqual(res.mask_counts.get("future_timestamp_cutoff"), 1)

    def test_padding_and_splice_masks_isolated(self) -> None:
        rows = [
            _sample(seq=1),
            _sample(seq=2, is_padding=True, peel=0.01),
            _sample(seq=3, is_splice=True, peel=99.0),
        ]
        res = self.svc.ingest_batch(rows)
        self.assertEqual(len(res.accepted), 1)
        self.assertEqual(res.mask_counts.get("padding_masked"), 1)
        self.assertEqual(res.mask_counts.get("splice_masked"), 1)

    def test_non_finite_channels_and_weights_rejected(self) -> None:
        rows = [
            _sample(seq=1),
            _sample(seq=2, tension=math.nan),
            _sample(seq=3, peel=math.inf),
            _sample(seq=4, weight=0.0),
            _sample(seq=5, weight=math.nan),
        ]
        res = self.svc.ingest_batch(rows)
        self.assertEqual(len(res.accepted), 1)
        self.assertEqual(len(res.rejected), 4)
        self.assertEqual(res.mask_counts.get("non_finite_cord_tension_n"), 1)
        self.assertEqual(res.mask_counts.get("non_finite_peel_force_n_mm"), 1)

    def test_canonical_key_deduplication_and_sorting(self) -> None:
        rows = [
            _sample(seq=3, line="CAL-LINE-02", ts=1200),
            _sample(seq=1, line="CAL-LINE-01", ts=1100),
            _sample(seq=1, line="CAL-LINE-01", ts=1300),
        ]
        res = self.svc.ingest_batch(rows, SliceFilterPolicy(deduplicate_canonical_key=True))
        self.assertEqual(len(res.accepted), 2)
        self.assertEqual(res.accepted[0].canonical_key, ("CAL-LINE-01", "CR-LOT-01", 1))
        self.assertEqual(res.accepted[0].sample_ts_ms, 1100)
        self.assertEqual(res.mask_counts.get("duplicate_canonical_key"), 1)

    def test_deterministic_shard_bucketing_and_line_partition(self) -> None:
        shard_a = self.svc.compute_shard_id("CAL-LINE-01", "CR-LOT-01", 7, num_shards=4)
        shard_b = self.svc.compute_shard_id("CAL-LINE-01", "CR-LOT-01", 7, num_shards=4)
        self.assertEqual(shard_a, shard_b)
        rows = [_sample(seq=1, line="CAL-LINE-02"), _sample(seq=2, line="CAL-LINE-01")]
        accepted = self.svc.ingest_batch(rows).accepted
        by_line = self.svc.partition_by_roller_line(accepted)
        self.assertEqual(list(by_line.keys()), ["CAL-LINE-01", "CAL-LINE-02"])

    def test_recipe_version_gate_and_parse_readings(self) -> None:
        raw = [
            {
                "roller_line": "CAL-LINE-01",
                "belt_lot": "CR-LOT-09",
                "gauge_seq": 10,
                "roller_id": "TOP-NIP-A",
                "sample_ts_ms": 5000,
                "cord_tension_n": 241.5,
                "compound_mooney": 47.8,
                "nip_gap_mm": 1.44,
                "roll_temp_c": 79.0,
                "peel_force_n_mm": 18.9,
                "recipe_version": 2,
            }
        ]
        parsed = self.svc.parse_readings(raw)
        res = self.svc.ingest_batch(parsed, SliceFilterPolicy(allowed_recipe_version=1))
        self.assertEqual(len(res.accepted), 0)
        self.assertEqual(res.mask_counts.get("recipe_version_mismatch"), 1)
        micros = self.svc.partition_micro_batches(
            self.svc.ingest_batch([_sample(seq=i) for i in range(5)]).accepted, 2
        )
        self.assertEqual([len(m) for m in micros], [2, 2, 1])

    def test_nip_gap_bounds_reject_out_of_range_readings(self) -> None:
        rows = [
            _sample(seq=1, nip=1.45),
            _sample(seq=2, nip=9.99),
            _sample(seq=3, nip=0.1),
            _sample(seq=4, nip=1.50),
        ]
        policy = SliceFilterPolicy(nip_gap_min_mm=0.5, nip_gap_max_mm=3.0)
        res = self.svc.ingest_batch(rows, policy)
        self.assertEqual([s.gauge_seq for s in res.accepted], [1, 4])
        self.assertEqual(res.mask_counts.get("nip_gap_out_of_range"), 2)

    def test_nip_gap_bounds_disabled_by_default(self) -> None:
        # Without explicit bounds, any finite nip gap is admitted (back-compat).
        res = self.svc.ingest_batch([_sample(seq=1, nip=12.0)], SliceFilterPolicy())
        self.assertEqual(len(res.accepted), 1)
        self.assertNotIn("nip_gap_out_of_range", res.mask_counts)


if __name__ == "__main__":
    unittest.main()
