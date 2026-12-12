"""Unit tests for calender_replay_kit six-mode parity, fault replay, and benchmarks."""

from __future__ import annotations

import unittest

from neoprene_belt_reduce.calender_replay_kit import (
    CalenderReplayKitService,
    generate_calender_dataset,
)


class TestCalenderReplayKit(unittest.TestCase):
    def setUp(self) -> None:
        self.kit = CalenderReplayKitService()

    def test_six_mode_parity_all_modes_bit_identical(self) -> None:
        report = self.kit.run_six_mode_parity(micro_batch_size=4, seed=42)
        self.assertTrue(report.all_equal, msg=f"Mismatches: {report.mismatches}")
        self.assertEqual(
            sorted(report.modes.keys()),
            ["full", "micro", "padded", "sharded", "shuffled", "single"],
        )
        hashes = {m.digest_hash for m in report.modes.values()}
        self.assertEqual(len(hashes), 1)

    def test_six_mode_parity_under_large_channel_offset_shift(self) -> None:
        shifted = generate_calender_dataset(num_items=18, seed=77, offset_shift=1_000_000.0)
        report = self.kit.run_six_mode_parity(readings=shifted, micro_batch_size=3, seed=77)
        self.assertTrue(report.all_equal, msg=f"Shifted mismatches: {report.mismatches}")

    def test_fault_replay_suite_passes_all_scenarios(self) -> None:
        report = self.kit.run_fault_replay(seed=42)
        self.assertTrue(report.all_passed)
        names = {s.name for s in report.scenarios}
        self.assertIn("six_mode_parity", names)
        self.assertIn("idempotent_replay_and_conflict", names)
        self.assertIn("late_roller_retraction_exact", names)
        self.assertIn("rollback_pending_purge_and_fence", names)
        self.assertIn("outlier_roller_quarantine", names)

    def test_streaming_benchmark_reports_bounded_tracemalloc_telemetry(self) -> None:
        bench = self.kit.run_benchmark(items=120, batches=10, seed=13)
        self.assertEqual(bench.items, 120)
        self.assertEqual(bench.batches, 10)
        self.assertGreater(bench.items_per_sec, 0.0)
        self.assertGreaterEqual(bench.p95_latency_ms, 0.0)
        self.assertGreater(bench.peak_memory_kib, 0.0)
        self.assertLess(bench.peak_memory_kib, 64_000.0)

    def test_dataset_generator_is_deterministic(self) -> None:
        ds_a = generate_calender_dataset(num_items=10, seed=55)
        ds_b = generate_calender_dataset(num_items=10, seed=55)
        self.assertEqual(ds_a, ds_b)

    def test_invalid_inputs_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            self.kit.run_six_mode_parity(readings=[])
        with self.assertRaises(ValueError):
            self.kit.run_benchmark(items=0, batches=5)


if __name__ == "__main__":
    unittest.main()
