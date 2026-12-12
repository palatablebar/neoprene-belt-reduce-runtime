"""Unit tests for delam_drift_fence reliability weighting, quarantine, and version fencing."""

from __future__ import annotations

import math
import unittest

from neoprene_belt_reduce.calender_roll_slice import (
    CalenderReading,
    CalenderRollSliceService,
)
from neoprene_belt_reduce.delam_drift_fence import (
    DelamDriftFenceService,
    DriftFenceConfig,
    DriftSnapshot,
    DriftVersionMismatchError,
)
from neoprene_belt_reduce.peel_force_norm import PeelForceNormService
from neoprene_belt_reduce.tooth_shard_reduce import ToothShardReduceService


def _digest_for_rollers(roller_peels: dict[str, float], version: int = 1):
    readings = []
    seq = 1
    for rid, peel in sorted(roller_peels.items()):
        for rep in range(3):
            readings.append(
                CalenderReading(
                    roller_line="CAL-LINE-01",
                    belt_lot="CR-DRIFT",
                    gauge_seq=seq,
                    roller_id=rid,
                    sample_ts_ms=10_000 + seq * 50,
                    cord_tension_n=240.0 + rep,
                    compound_mooney=48.0,
                    nip_gap_mm=1.45,
                    roll_temp_c=78.0,
                    peel_force_n_mm=peel,
                    recipe_version=version,
                )
            )
            seq += 1
    slices = CalenderRollSliceService().ingest_batch(readings).accepted
    norm = PeelForceNormService(recipe_version=version)
    snap = norm.fit_slices(slices)
    normed = norm.transform_slices(slices, snapshot=snap)
    return ToothShardReduceService(recipe_version=version).reduce_slices(
        normed, shard_id="drift-shard", recipe_version=version
    )


class TestDelamDriftFence(unittest.TestCase):
    def test_extreme_positive_scores_prevent_exp_overflow(self) -> None:
        svc = DelamDriftFenceService()
        weights = svc.normalize_reliability_scores(
            {"TOP-NIP-A": 1200.0, "MID-CAL-B": 1201.0, "BOT-FRIC-C": 1199.0}
        )
        self.assertAlmostEqual(sum(weights.values()), 1.0, places=9)
        self.assertTrue(all(math.isfinite(w) and w > 0.0 for w in weights.values()))
        self.assertGreater(weights["MID-CAL-B"], weights["TOP-NIP-A"])

    def test_extreme_negative_scores_prevent_underflow_zero_division(self) -> None:
        svc = DelamDriftFenceService()
        weights = svc.normalize_reliability_scores(
            {"TOP-NIP-A": -1500.0, "MID-CAL-B": -1500.5, "BOT-FRIC-C": -1502.0}
        )
        self.assertAlmostEqual(sum(weights.values()), 1.0, places=9)
        self.assertTrue(all(math.isfinite(w) and w > 0.0 for w in weights.values()))

    def test_outlier_roller_quarantined_without_corrupting_weights(self) -> None:
        dig = _digest_for_rollers(
            {
                "TOP-NIP-A": 18.4,
                "MID-CAL-B": 18.6,
                "BOT-FRIC-C": 18.5,
                "SCORCHED-ROLL-D": 4.1,
            }
        )
        svc = DelamDriftFenceService(
            config=DriftFenceConfig(quarantine_z_limit=3.5, baseline_peel_n_mm=18.5)
        )
        decision = svc.evaluate_digest(dig)
        self.assertIn("SCORCHED-ROLL-D", decision.quarantined_rollers)
        self.assertNotIn("SCORCHED-ROLL-D", decision.active_weights)
        self.assertAlmostEqual(sum(decision.active_weights.values()), 1.0, places=6)
        self.assertAlmostEqual(decision.weighted_cohort_peel, 18.5, places=1)
        self.assertTrue(decision.alert_triggered)

    def test_recipe_version_mismatch_rejected(self) -> None:
        dig_v2 = _digest_for_rollers({"TOP-NIP-A": 18.5, "MID-CAL-B": 18.4}, version=2)
        svc = DelamDriftFenceService(recipe_version=1)
        with self.assertRaises(DriftVersionMismatchError):
            svc.evaluate_digest(dig_v2)

    def test_empty_and_identical_roller_cohort_safe(self) -> None:
        svc = DelamDriftFenceService(recipe_version=1)
        empty = ToothShardReduceService(recipe_version=1).reduce_slices([], shard_id="empty")
        empty_dec = svc.evaluate_digest(empty)
        self.assertFalse(empty_dec.alert_triggered)
        self.assertEqual(empty_dec.active_weights, {})

        flat = _digest_for_rollers({"R1": 18.0, "R2": 18.0, "R3": 18.0})
        flat_dec = svc.evaluate_digest(flat)
        self.assertEqual(flat_dec.quarantined_rollers, ())
        self.assertAlmostEqual(sum(flat_dec.active_weights.values()), 1.0, places=6)

    def test_snapshot_export_restore_and_reset(self) -> None:
        svc = DelamDriftFenceService(recipe_version=1)
        dig = _digest_for_rollers({"R1": 18.5, "R2": 18.4, "R3": 18.6, "BAD": 2.0})
        svc.evaluate_digest(dig)
        snap = svc.export_snapshot()
        self.assertIn("BAD", snap.quarantined_rollers)

        svc.reset_for_version(2, baseline_peel_n_mm=20.0)
        self.assertEqual(svc.recipe_version, 2)
        self.assertEqual(svc.quarantined_rollers, ())

        restored = DriftSnapshot.from_dict(snap.to_dict())
        svc.restore_snapshot(restored)
        self.assertEqual(svc.recipe_version, 1)
        self.assertEqual(svc.quarantined_rollers, snap.quarantined_rollers)


if __name__ == "__main__":
    unittest.main()
