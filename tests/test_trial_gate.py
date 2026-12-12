"""Tests for the bounded calibration trial gate and its ramp/hold verdict."""

from __future__ import annotations

import unittest

from neoprene_belt_reduce.trial_gate import CalibrationTrialGate
from neoprene_belt_reduce.trial_gate.contracts import GateCheck


class TestCalibrationTrialGate(unittest.TestCase):
    def setUp(self) -> None:
        self.gate = CalibrationTrialGate(seed=42)

    def test_healthy_trial_passes_all_critical_gates_and_ramps_candidate(self) -> None:
        report = self.gate.run()
        self.assertTrue(all(g.passed for g in report.gates))
        self.assertEqual(report.verdict, "ramp_new_calibration")
        self.assertEqual(report.selected_recipe_version, report.candidate_version)
        names = {g.name for g in report.gates}
        self.assertIn("nip_gap_out_of_range_excluded", names)
        self.assertIn("late_retest_evaluated_at_open_reel_version", names)
        self.assertIn("rollback_same_input_reproduces_old_version", names)
        self.assertIn("critical_batch_outlier_fenced", names)
        self.assertIn("within_time_and_memory_budget", names)

    def test_resource_budget_within_memory_ceiling(self) -> None:
        report = self.gate.run()
        self.assertTrue(report.resource_budget.within_memory_budget)
        self.assertLess(report.resource_budget.peak_memory_kib, 64_000.0)
        self.assertGreater(report.resource_budget.items_per_sec, 0.0)

    def test_critical_failure_forces_hold_on_incumbent(self) -> None:
        def broken_rollback() -> GateCheck:
            return GateCheck(
                "rollback_same_input_reproduces_old_version", False, True, "simulated drift"
            )

        self.gate._gate_rollback_reproducibility = broken_rollback  # type: ignore[method-assign]
        report = self.gate.run()
        self.assertEqual(report.verdict, "hold_incumbent_calibration")
        self.assertEqual(report.selected_recipe_version, report.incumbent_version)
        self.assertIn("rollback_same_input_reproduces_old_version", report.to_dict()["critical_failures"])

    def test_quality_regression_forces_hold(self) -> None:
        def broken_quality(inc, cand) -> GateCheck:  # noqa: ANN001
            return GateCheck("candidate_quality_non_inferior", False, True, "candidate alert")

        self.gate._gate_quality_comparison = broken_quality  # type: ignore[method-assign]
        report = self.gate.run()
        self.assertEqual(report.verdict, "hold_incumbent_calibration")
        self.assertEqual(report.selected_recipe_version, 1)

    def test_non_critical_gate_failure_does_not_block_ramp(self) -> None:
        def spurious_quarantine(inc, cand) -> GateCheck:  # noqa: ANN001
            return GateCheck("no_spurious_roller_quarantine", False, False, "advisory only")

        self.gate._gate_no_spurious_quarantine = spurious_quarantine  # type: ignore[method-assign]
        report = self.gate.run()
        self.assertEqual(report.verdict, "ramp_new_calibration")
        self.assertFalse(report.to_dict()["critical_failures"])

    def test_report_serializes_to_json_ready_dict(self) -> None:
        report = self.gate.run().to_dict()
        for key in (
            "verdict", "decision_label_zh", "selected_recipe_version", "gates",
            "incumbent_quality", "candidate_quality", "resource_budget", "rationale",
        ):
            self.assertIn(key, report)


if __name__ == "__main__":
    unittest.main()
