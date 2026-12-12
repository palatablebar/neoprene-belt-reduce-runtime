"""Integration tests for lot-version routing, rollback reproducibility, and gap gating."""

from __future__ import annotations

import unittest

from neoprene_belt_reduce.calender_roll_slice import CalenderReading
from neoprene_belt_reduce.pipeline import CalenderPipeline


def _row(
    seq: int,
    lot: str,
    version: int,
    ts: int,
    *,
    nip: float = 1.45,
    peel: float = 18.5,
    roller: str = "TOP-NIP-A",
) -> CalenderReading:
    return CalenderReading(
        roller_line="CAL-LINE-01", belt_lot=lot, gauge_seq=seq, roller_id=roller,
        sample_ts_ms=ts, cord_tension_n=240.0 + seq * 0.1, compound_mooney=48.0,
        nip_gap_mm=nip, roll_temp_c=78.0, peel_force_n_mm=peel, roller_weight=1.0,
        is_splice=False, is_padding=False, recipe_version=version,
    )


def _cut_over(pipe: CalenderPipeline, new_version: int) -> None:
    """Start a clean calibration while retaining the operational lot-version registry."""
    pipe._norm.reset_for_version(new_version)
    pipe._reducer.reset_for_version(new_version)
    pipe._grad.reset_for_version(new_version)
    pipe._drift.reset_for_version(new_version)
    pipe._shard_slices.clear()


class TestLotVersionRouting(unittest.TestCase):
    def test_late_retest_of_old_lot_evaluated_at_open_reel_version(self) -> None:
        pipe = CalenderPipeline(":memory:", recipe_version=1)
        try:
            pipe.submit_batch(
                "open", [_row(i, "INFLIGHT", 1, 1000 + i * 10) for i in range(1, 4)],
                shard_id="open",
            )
            _cut_over(pipe, 2)
            active_digest_before = pipe._reducer.active_digest.content_hash()

            late = pipe.submit_batch("late", [_row(99, "INFLIGHT", 1, 9000, peel=17.9)])
            self.assertEqual(late["status"], "legacy_evaluation")
            self.assertEqual(len(late["legacy_evaluations"]), 1)
            self.assertEqual(late["legacy_evaluations"][0]["recipe_version"], 1)
            # Active v2 ledger state must remain untouched.
            self.assertEqual(late["digest_hash"], active_digest_before)
            self.assertEqual(pipe._lot_versions["INFLIGHT"], 1)
        finally:
            pipe.close()

    def test_contradictory_version_stamp_on_bound_lot_is_flagged(self) -> None:
        pipe = CalenderPipeline(":memory:", recipe_version=1)
        try:
            pipe.submit_batch("open", [_row(1, "LOT-X", 1, 1000)], shard_id="open")
            _cut_over(pipe, 2)
            res = pipe.submit_batch("conflict", [_row(2, "LOT-X", 2, 2000)])
            self.assertTrue(res["lot_version_conflicts"])
            self.assertEqual(res["lot_version_conflicts"][0]["bound_version"], 1)
        finally:
            pipe.close()

    def test_new_lot_after_cutover_binds_candidate_version(self) -> None:
        pipe = CalenderPipeline(":memory:", recipe_version=1)
        try:
            _cut_over(pipe, 2)
            res = pipe.submit_batch("fresh", [_row(1, "FRESH", 2, 1000)], shard_id="fresh")
            self.assertEqual(res["status"], "committed")
            self.assertEqual(pipe._lot_versions["FRESH"], 2)
        finally:
            pipe.close()


class TestNipGapPipelineIntegration(unittest.TestCase):
    def test_out_of_range_gap_excluded_from_strength(self) -> None:
        pipe = CalenderPipeline(":memory:", recipe_version=1)
        try:
            readings = [
                _row(1, "GAP-LOT", 1, 1000, nip=1.45),
                _row(2, "GAP-LOT", 1, 1010, nip=9.99, peel=2.0),
            ]
            res = pipe.submit_batch("gap", readings, shard_id="gap-shard")
            self.assertEqual(res["accepted_count"], 1)
            self.assertEqual(res["mask_counts"].get("nip_gap_out_of_range"), 1)
        finally:
            pipe.close()

    def test_out_of_range_gap_excluded_on_legacy_path(self) -> None:
        pipe = CalenderPipeline(":memory:", recipe_version=1)
        try:
            pipe.submit_batch("open", [_row(1, "OLD", 1, 1000)], shard_id="open")
            _cut_over(pipe, 2)
            res = pipe.submit_batch("late-bad-gap", [_row(99, "OLD", 1, 9000, nip=0.1)])
            legacy = res["legacy_evaluations"][0]
            self.assertEqual(legacy["mask_counts"].get("nip_gap_out_of_range"), 1)
            self.assertEqual(legacy["accepted_count"], 0)
        finally:
            pipe.close()


class TestRollbackReproducibility(unittest.TestCase):
    def test_rollback_restores_exact_digest_and_replay_matches(self) -> None:
        batch_a = [_row(i, "RB-A", 1, 1000 + i * 10) for i in range(1, 5)]
        batch_b = [_row(i, "RB-B", 1, 2000 + i * 10) for i in range(1, 5)]
        batch_c = [_row(i, "RB-C", 1, 3000 + i * 10) for i in range(1, 5)]

        reference = CalenderPipeline(":memory:", recipe_version=1)
        reference.submit_batch("a", batch_a, shard_id="sa")
        ref_b = reference.submit_batch("b", batch_b, shard_id="sb")
        ref_digest, ref_weights = ref_b["digest_hash"], tuple(ref_b["weights"])
        reference.close()

        trial = CalenderPipeline(":memory:", recipe_version=1)
        ta = trial.submit_batch("a", batch_a, shard_id="sa")
        tb = trial.submit_batch("b", batch_b, shard_id="sb")
        trial.submit_batch("c", batch_c, shard_id="sc")
        trial.rollback_version(tb["version_id"])
        restored = trial.get_ledger_state()
        trial.close()

        self.assertEqual(restored["digest_hash"], ref_digest)
        self.assertEqual(tuple(restored["weights"]), ref_weights)
        self.assertEqual(restored["pending_samples"], 0)
        self.assertEqual(restored["active_sample_count"], 8)

        replay = CalenderPipeline(":memory:", recipe_version=1)
        replay.submit_batch("a", batch_a, shard_id="sa")
        replay_b = replay.submit_batch("b", batch_b, shard_id="sb")
        replay.close()
        self.assertEqual(replay_b["digest_hash"], ref_digest)
        self.assertEqual(tuple(replay_b["weights"]), ref_weights)

    def test_rollback_then_roll_forward_rebuilds_consistent_digest(self) -> None:
        batch_a = [_row(i, "FWD-A", 1, 1000 + i * 10) for i in range(1, 4)]
        batch_b = [_row(i, "FWD-B", 1, 2000 + i * 10) for i in range(1, 4)]

        pipe = CalenderPipeline(":memory:", recipe_version=1)
        try:
            ra = pipe.submit_batch("a", batch_a, shard_id="sa")
            rb = pipe.submit_batch("b", batch_b, shard_id="sb")
            # Roll back to A, then re-commit B: the rebuilt global digest must equal
            # the originally committed B digest exactly.
            pipe.rollback_version(ra["version_id"])
            rb_again = pipe.submit_batch("b-replay", batch_b, shard_id="sb2")
            self.assertEqual(rb_again["digest_hash"], rb["digest_hash"])
            self.assertEqual(rb_again["weighted_mean_peel"], rb["weighted_mean_peel"])
        finally:
            pipe.close()

    def test_lot_registry_survives_snapshot_restore(self) -> None:
        pipe = CalenderPipeline(":memory:", recipe_version=1)
        try:
            pipe.submit_batch("a", [_row(1, "PERSIST-LOT", 1, 1000)], shard_id="sa")
            rb = pipe.submit_batch("b", [_row(2, "PERSIST-LOT", 1, 1010)], shard_id="sb")
            pipe.rollback_version(rb["version_id"])
            self.assertEqual(pipe._lot_versions.get("PERSIST-LOT"), 1)
        finally:
            pipe.close()


if __name__ == "__main__":
    unittest.main()
