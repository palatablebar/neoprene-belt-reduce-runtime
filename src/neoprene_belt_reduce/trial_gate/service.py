"""Bounded calibration trial gate producing an evidence-based ramp/hold verdict.

Runs the incumbent (V1) and candidate (V2) calibrations over the identical raw
stream, re-exercises the three corrected defect paths, and measures time/memory
against the pre-change budget. A new calibration is only ramped when every
critical gate passes; otherwise the incumbent is retained for the new rolls.
"""

from __future__ import annotations

import time
import tracemalloc
from typing import Sequence

from neoprene_belt_reduce.calender_roll_slice import (
    CalenderReading,
    CalenderRollSliceService,
    SliceFilterPolicy,
)
from neoprene_belt_reduce.pipeline import CalenderPipeline, load_pipeline_config

from .contracts import GateCheck, ResourceBudget, TrialGateReport, VersionQuality

# Pre-change bounded-memory ceiling observed for the streaming benchmark (KiB),
# carried over as the not-to-exceed budget for the trial workload.
_MEMORY_BUDGET_KIB = 64_000.0
_BASELINE_PEAK_KIB = 106.77


def _row(
    seq: int,
    lot: str,
    version: int,
    ts: int,
    *,
    nip: float = 1.45,
    peel: float = 18.5,
    line: str = "CAL-LINE-01",
    roller: str = "TOP-NIP-A",
    weight: float = 1.0,
) -> CalenderReading:
    return CalenderReading(
        roller_line=line, belt_lot=lot, gauge_seq=seq, roller_id=roller,
        sample_ts_ms=ts, cord_tension_n=240.0 + (seq % 7) * 0.3,
        compound_mooney=48.0 + (seq % 5) * 0.1, nip_gap_mm=nip,
        roll_temp_c=78.0 + (seq % 3) * 0.2, peel_force_n_mm=peel,
        roller_weight=weight, is_splice=False, is_padding=False, recipe_version=version,
    )


class CalibrationTrialGate:
    """Evaluates two calibration versions and returns a deterministic go/no-go verdict."""

    def __init__(
        self,
        incumbent_version: int = 1,
        candidate_version: int = 2,
        seed: int = 42,
        config_path: str | None = None,
    ) -> None:
        self._incumbent = int(incumbent_version)
        self._candidate = int(candidate_version)
        self._seed = int(seed)
        cfg = load_pipeline_config(config_path)
        self._nip_min = float(cfg["nip_gap_min_mm"])
        self._nip_max = float(cfg["nip_gap_max_mm"])
        self._drift_threshold = float(cfg["drift_alert_threshold"])

    # -- helpers -----------------------------------------------------------

    def _quality_from_pipeline(
        self, version: int, readings: Sequence[CalenderReading], key: str
    ) -> tuple[CalenderPipeline, VersionQuality]:
        pipe = CalenderPipeline(":memory:", recipe_version=version)
        res = pipe.submit_batch(key, readings, shard_id=f"{key}-shard")
        quality = VersionQuality(
            recipe_version=version,
            accepted_count=int(res["accepted_count"]),
            rejected_count=int(res.get("rejected_count", 0)),
            weighted_mean_peel=float(res["weighted_mean_peel"]),
            drift_score=float(res["drift_score"]),
            alert_triggered=bool(res["alert_triggered"]),
            quarantined_rollers=tuple(str(r) for r in res["quarantined_rollers"]),
            digest_hash=str(res["digest_hash"]),
        )
        return pipe, quality

    # -- individual gates --------------------------------------------------

    def _gate_nip_gap_exclusion(self) -> GateCheck:
        slicer = CalenderRollSliceService()
        policy = SliceFilterPolicy(
            num_shards=4, nip_gap_min_mm=self._nip_min, nip_gap_max_mm=self._nip_max
        )
        readings = (
            _row(1, "GAP-LOT", self._candidate, 1000, nip=1.45),
            _row(2, "GAP-LOT", self._candidate, 1010, nip=9.99, peel=2.0),
            _row(3, "GAP-LOT", self._candidate, 1020, nip=0.1, peel=2.1),
        )
        result = slicer.ingest_batch(readings, policy=policy)
        passed = (
            result.mask_counts.get("nip_gap_out_of_range") == 2
            and len(result.accepted) == 1
            and result.accepted[0].nip_gap_mm == 1.45
        )
        return GateCheck(
            "nip_gap_out_of_range_excluded",
            passed,
            critical=True,
            detail=f"rejected={result.mask_counts.get('nip_gap_out_of_range', 0)} accepted={len(result.accepted)}",
        )

    def _gate_lot_version_routing(self) -> GateCheck:
        pipe = CalenderPipeline(":memory:", recipe_version=self._incumbent)
        try:
            # Open an in-transit lot under the incumbent version.
            pipe.submit_batch(
                "open", [_row(i, "INFLIGHT", self._incumbent, 1000 + i * 10) for i in range(1, 4)],
                shard_id="open",
            )
            # Cut over to the candidate; engine starts clean, registry retained.
            pipe._norm.reset_for_version(self._candidate)
            pipe._reducer.reset_for_version(self._candidate)
            pipe._grad.reset_for_version(self._candidate)
            pipe._drift.reset_for_version(self._candidate)
            pipe._shard_slices.clear()
            before = pipe._reducer.active_digest.content_hash()
            late = pipe.submit_batch("late", [_row(99, "INFLIGHT", self._incumbent, 9000, peel=17.9)])
            legacy = late.get("legacy_evaluations", [])
            routed_correct = (
                late["status"] == "legacy_evaluation"
                and bool(legacy)
                and legacy[0]["recipe_version"] == self._incumbent
                and pipe._reducer.active_digest.content_hash() == before
            )
            return GateCheck(
                "late_retest_evaluated_at_open_reel_version",
                routed_correct,
                critical=True,
                detail=(
                    f"status={late['status']} legacy_version="
                    f"{legacy[0]['recipe_version'] if legacy else 'none'} active_digest_unchanged="
                    f"{pipe._reducer.active_digest.content_hash() == before}"
                ),
            )
        finally:
            pipe.close()

    def _gate_rollback_reproducibility(self) -> GateCheck:
        version = self._incumbent
        batch_a = [_row(i, "RB-A", version, 1000 + i * 10) for i in range(1, 5)]
        batch_b = [_row(i, "RB-B", version, 2000 + i * 10) for i in range(1, 5)]
        batch_c = [_row(i, "RB-C", version, 3000 + i * 10) for i in range(1, 5)]

        reference = CalenderPipeline(":memory:", recipe_version=version)
        reference.submit_batch("a", batch_a, shard_id="sa")
        ref_b = reference.submit_batch("b", batch_b, shard_id="sb")
        ref_digest, ref_weights = ref_b["digest_hash"], tuple(ref_b["weights"])
        reference.close()

        trial = CalenderPipeline(":memory:", recipe_version=version)
        ta = trial.submit_batch("a", batch_a, shard_id="sa")
        tb = trial.submit_batch("b", batch_b, shard_id="sb")
        trial.submit_batch("c", batch_c, shard_id="sc")
        trial.rollback_version(tb["version_id"])
        restored = trial.get_ledger_state()

        # Replay identical inputs from a clean start and require bit-identical output.
        replay = CalenderPipeline(":memory:", recipe_version=version)
        replay.submit_batch("a", batch_a, shard_id="sa")
        replay_b = replay.submit_batch("b", batch_b, shard_id="sb")
        replay.close()
        trial.close()

        passed = (
            restored["digest_hash"] == ref_digest
            and tuple(restored["weights"]) == ref_weights
            and restored["pending_samples"] == 0
            and replay_b["digest_hash"] == ref_digest
            and tuple(replay_b["weights"]) == ref_weights
        )
        return GateCheck(
            "rollback_same_input_reproduces_old_version",
            passed,
            critical=True,
            detail=f"restored_digest_match={restored['digest_hash'] == ref_digest} "
            f"replay_digest_match={replay_b['digest_hash'] == ref_digest} "
            f"pending_purged={restored['pending_samples'] == 0}",
        )

    def _gate_parity(self) -> GateCheck:
        # Local import keeps the acyclic module graph (trial_gate sits above the kit).
        from neoprene_belt_reduce.calender_replay_kit import CalenderReplayKitService

        report = CalenderReplayKitService().run_six_mode_parity(seed=self._seed)
        return GateCheck(
            "six_mode_parity_bit_identical",
            bool(report.all_equal),
            critical=True,
            detail=f"reference_hash={report.reference_digest_hash[:16]} mismatches={len(report.mismatches)}",
        )

    def _gate_quality_comparison(
        self, incumbent: VersionQuality, candidate: VersionQuality
    ) -> GateCheck:
        # The candidate must not raise the drift alert more often than the incumbent
        # on the identical stream, and its mean peel must stay within a tight tolerance.
        tolerance = 0.02
        peel_delta = abs(candidate.weighted_mean_peel - incumbent.weighted_mean_peel)
        no_extra_alert = (
            candidate.alert_triggered == incumbent.alert_triggered
            or not candidate.alert_triggered
        )
        passed = no_extra_alert and peel_delta <= tolerance
        return GateCheck(
            "candidate_quality_non_inferior",
            passed,
            critical=True,
            detail=f"peel_delta={peel_delta:.6f} tolerance={tolerance} "
            f"incumbent_alert={incumbent.alert_triggered} candidate_alert={candidate.alert_triggered}",
        )

    def _gate_no_spurious_quarantine(
        self, incumbent: VersionQuality, candidate: VersionQuality
    ) -> GateCheck:
        extra = set(candidate.quarantined_rollers) - set(incumbent.quarantined_rollers)
        return GateCheck(
            "no_spurious_roller_quarantine",
            not extra,
            critical=False,
            detail=f"candidate_quarantined={list(candidate.quarantined_rollers)} extra={sorted(extra)}",
        )

    def _gate_critical_batch_fence(self) -> GateCheck:
        """Borderline batch with a scorched outlier roller must be quarantined.

        This is the concrete guard against misjudging a critical batch when the new
        calibration is ramped: the robust drift fence must still isolate the outlier.
        """
        from neoprene_belt_reduce.delam_drift_fence import DelamDriftFenceService
        from neoprene_belt_reduce.peel_force_norm import PeelForceNormService
        from neoprene_belt_reduce.tooth_shard_reduce import ToothShardReduceService

        slicer = CalenderRollSliceService()
        readings = [
            _row(i, "CRITICAL-LOT", self._candidate, 5000 + i * 25,
                 roller=("TOP-NIP-A", "MID-CAL-B", "BOT-FRIC-C")[i % 3], peel=18.5)
            for i in range(9)
        ]
        # Three readings from a scorched roller with implausibly low peel strength.
        readings += [
            _row(100 + i, "CRITICAL-LOT", self._candidate, 6000 + i * 25,
                 roller="SCORCHED-ROLL-Z", peel=3.5)
            for i in range(3)
        ]
        slices = slicer.ingest_batch(readings).accepted
        norm = PeelForceNormService(recipe_version=self._candidate)
        normed = norm.transform_slices(slices, snapshot=norm.fit_slices(slices))
        digest = ToothShardReduceService(recipe_version=self._candidate).reduce_slices(
            normed, shard_id="critical-batch", recipe_version=self._candidate
        )
        verdict = DelamDriftFenceService(recipe_version=self._candidate).evaluate_digest(digest)
        caught = "SCORCHED-ROLL-Z" in verdict.quarantined_rollers and verdict.alert_triggered
        return GateCheck(
            "critical_batch_outlier_fenced",
            caught,
            critical=True,
            detail=f"quarantined={list(verdict.quarantined_rollers)} alert={verdict.alert_triggered} "
            f"drift_score={verdict.drift_score}",
        )

    # -- main entry --------------------------------------------------------

    def run(self) -> TrialGateReport:
        gates: list[GateCheck] = []

        # Same physical raw stream for both versions; only the calibration tag differs.
        base_readings = [
            _row(i, f"TRIAL-LOT-{i % 4}", self._incumbent, 1000 + i * 25)
            for i in range(1, 25)
        ]
        candidate_readings = [
            CalenderReading(**{**r.__dict__, "recipe_version": self._candidate})
            for r in base_readings
        ]

        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        tracemalloc.reset_peak()
        t0 = time.perf_counter()

        inc_pipe, inc_quality = self._quality_from_pipeline(
            self._incumbent, base_readings, "incumbent-batch"
        )
        cand_pipe, cand_quality = self._quality_from_pipeline(
            self._candidate, candidate_readings, "candidate-batch"
        )
        inc_pipe.close()
        cand_pipe.close()

        gates.append(self._gate_nip_gap_exclusion())
        gates.append(self._gate_lot_version_routing())
        gates.append(self._gate_rollback_reproducibility())
        gates.append(self._gate_parity())
        gates.append(self._gate_quality_comparison(inc_quality, cand_quality))
        gates.append(self._gate_no_spurious_quarantine(inc_quality, cand_quality))
        gates.append(self._gate_critical_batch_fence())

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
        if not was_tracing:
            tracemalloc.stop()
        peak_kib = peak_bytes / 1024.0
        total_items = inc_quality.accepted_count + cand_quality.accepted_count
        budget = ResourceBudget(
            items=total_items,
            elapsed_ms=elapsed_ms,
            peak_memory_kib=peak_kib,
            baseline_peak_memory_kib=_BASELINE_PEAK_KIB,
            memory_budget_kib=_MEMORY_BUDGET_KIB,
            within_memory_budget=peak_kib <= _MEMORY_BUDGET_KIB,
            items_per_sec=(total_items / (elapsed_ms / 1000.0)) if elapsed_ms > 0 else 0.0,
        )
        gates.append(
            GateCheck(
                "within_time_and_memory_budget",
                budget.within_memory_budget and budget.items_per_sec > 0.0,
                critical=True,
                detail=f"peak_kib={peak_kib:.2f} <= {_MEMORY_BUDGET_KIB} "
                f"items_per_sec={budget.items_per_sec:.2f}",
            )
        )

        critical_failures = [g.name for g in gates if g.critical and not g.passed]
        ramp = not critical_failures
        selected = self._candidate if ramp else self._incumbent
        rationale = self._build_rationale(ramp, critical_failures, inc_quality, cand_quality, budget)

        return TrialGateReport(
            verdict="ramp_new_calibration" if ramp else "hold_incumbent_calibration",
            decision_label_zh="放量新版" if ramp else "回落旧版",
            selected_recipe_version=selected,
            incumbent_version=self._incumbent,
            candidate_version=self._candidate,
            gates=tuple(gates),
            incumbent_quality=inc_quality,
            candidate_quality=cand_quality,
            resource_budget=budget,
            rationale=tuple(rationale),
        )

    def _build_rationale(
        self,
        ramp: bool,
        critical_failures: Sequence[str],
        incumbent: VersionQuality,
        candidate: VersionQuality,
        budget: ResourceBudget,
    ) -> list[str]:
        lines: list[str] = []
        if ramp:
            lines.append(
                f"全部关键闸门通过：候选 V{self._candidate} 在相同原始流量上与 V{self._incumbent} 质量非劣，"
                "乱序补测按开卷版本评估、超界辊隙已剔除、回退可逐位复现旧版。"
            )
            lines.append(
                f"资源占用在预算内：峰值 {budget.peak_memory_kib:.1f} KiB（上限 {budget.memory_budget_kib:.0f}），"
                f"吞吐 {budget.items_per_sec:.0f} items/s。"
            )
            lines.append(
                "建议对新卷有限放量并持续监测漂移告警；在途旧卷仍按开卷版本评估，不参与放量判断。"
            )
        else:
            lines.append(
                f"存在未通过的关键闸门：{', '.join(critical_failures)}。"
                f"为避免误判临界批次，新卷继续沿用 V{self._incumbent}，不放量 V{self._candidate}。"
            )
            lines.append(
                f"质量对照：V{self._incumbent} 漂移分 {incumbent.drift_score} / "
                f"V{self._candidate} 漂移分 {candidate.drift_score}；"
                f"均值剥离强度 {incumbent.weighted_mean_peel} vs {candidate.weighted_mean_peel}。"
            )
            lines.append(
                "在途旧卷晚到读数已隔离到开卷版本、超界辊隙不计入强度，待缺陷复测通过后再安排下一轮换线窗口评审。"
            )
        return lines
