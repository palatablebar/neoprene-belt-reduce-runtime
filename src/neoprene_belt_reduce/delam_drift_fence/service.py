"""Delamination drift fence with max-shifted score normalization and roller quarantine."""

from __future__ import annotations

import math
from decimal import Decimal, ROUND_HALF_EVEN
from typing import Mapping, Sequence

from neoprene_belt_reduce.tooth_shard_reduce.contracts import ToothShardDigest

from .contracts import (
    DriftFenceConfig,
    DriftGateDecision,
    DriftSnapshot,
    DriftVersionMismatchError,
    RollerHealthReport,
)

_QUANT_DEC = Decimal("0.000000000001")


def _quant(value: float) -> float:
    return float(Decimal(str(value)).quantize(_QUANT_DEC, rounding=ROUND_HALF_EVEN))


def _median(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


class DelamDriftFenceService:
    """Monitors roller-level peel-strength drift and quarantines outlier rollers."""

    def __init__(
        self,
        config: DriftFenceConfig | None = None,
        recipe_version: int = 1,
    ) -> None:
        cfg = config or DriftFenceConfig()
        if cfg.temperature <= 0.0 or not math.isfinite(cfg.temperature):
            raise ValueError("temperature must be positive and finite")
        if cfg.quarantine_z_limit <= 0.0 or cfg.min_robust_scale <= 0.0:
            raise ValueError("quarantine_z_limit and min_robust_scale must be > 0")
        self._config = cfg
        self._recipe_version = recipe_version
        self._baseline_peel = float(cfg.baseline_peel_n_mm)
        self._eval_count = 0
        self._quarantined: set[str] = set()
        self._last_drift_score = 0.0

    @property
    def recipe_version(self) -> int:
        return self._recipe_version

    @property
    def quarantined_rollers(self) -> tuple[str, ...]:
        return tuple(sorted(self._quarantined))

    def normalize_reliability_scores(
        self,
        raw_scores: Mapping[str, float],
        temperature: float | None = None,
    ) -> dict[str, float]:
        """Compute overflow/underflow-safe normalized roller reliability weights."""
        if not raw_scores:
            return {}
        temp = self._config.temperature if temperature is None else float(temperature)
        if temp <= 0.0 or not math.isfinite(temp):
            raise ValueError("temperature must be positive and finite")

        ordered_keys = sorted(raw_scores.keys())
        scaled: dict[str, float] = {}
        for key in ordered_keys:
            val = float(raw_scores[key])
            if not math.isfinite(val):
                raise ValueError(f"Non-finite reliability score for roller {key}: {val!r}")
            scaled[key] = val / temp

        max_score = max(scaled.values())
        shifted_exp: dict[str, float] = {}
        for key in ordered_keys:
            delta = scaled[key] - max_score
            # Clamping large negative deltas prevents denormal underflow noise.
            shifted_exp[key] = 0.0 if delta < -745.0 else math.exp(delta)

        denom = sum(shifted_exp.values())
        if denom <= 0.0 or not math.isfinite(denom):
            uniform = 1.0 / len(ordered_keys)
            return {key: _quant(uniform) for key in ordered_keys}
        return {key: _quant(shifted_exp[key] / denom) for key in ordered_keys}

    def evaluate_digest(
        self,
        digest: ToothShardDigest,
        external_scores: Mapping[str, float] | None = None,
    ) -> DriftGateDecision:
        """Evaluate delamination drift across rollers and quarantine outlier shards."""
        if digest.recipe_version != self._recipe_version:
            raise DriftVersionMismatchError(
                f"Digest version {digest.recipe_version} != drift fence version {self._recipe_version}"
            )
        if not digest.roller_totals or digest.active_count <= 0:
            self._eval_count += 1
            self._last_drift_score = 0.0
            return DriftGateDecision(
                recipe_version=self._recipe_version,
                cohort_median_peel=self._baseline_peel,
                weighted_cohort_peel=self._baseline_peel,
                drift_score=0.0,
                alert_triggered=False,
                quarantined_rollers=tuple(sorted(self._quarantined)),
                active_weights={},
                roller_reports=(),
            )

        roller_means: dict[str, float] = {}
        roller_counts: dict[str, int] = {}
        for rid, count, weight_fp, peel_fp in digest.roller_totals:
            if count <= 0 or weight_fp <= 0:
                continue
            mean_peel = float(
                (Decimal(peel_fp) / Decimal(weight_fp)).quantize(
                    _QUANT_DEC, rounding=ROUND_HALF_EVEN
                )
            )
            roller_means[rid] = mean_peel
            roller_counts[rid] = count

        if not roller_means:
            return DriftGateDecision(
                recipe_version=self._recipe_version,
                cohort_median_peel=self._baseline_peel,
                weighted_cohort_peel=self._baseline_peel,
                drift_score=0.0,
                alert_triggered=False,
                quarantined_rollers=tuple(sorted(self._quarantined)),
                active_weights={},
                roller_reports=(),
            )

        sorted_rollers = sorted(roller_means.keys())
        cohort_median = _quant(_median([roller_means[r] for r in sorted_rollers]))
        abs_devs = [abs(roller_means[r] - cohort_median) for r in sorted_rollers]
        mad_scale = max(1.4826 * _median(abs_devs), self._config.min_robust_scale)

        deviations: dict[str, float] = {}
        batch_quarantined: set[str] = set()
        for rid in sorted_rollers:
            dev = abs(roller_means[rid] - cohort_median) / mad_scale
            deviations[rid] = _quant(dev)
            if dev > self._config.quarantine_z_limit:
                batch_quarantined.add(rid)

        self._quarantined.update(batch_quarantined)

        eligible_scores: dict[str, float] = {}
        for rid in sorted_rollers:
            if rid in batch_quarantined:
                continue
            if external_scores is not None and rid in external_scores:
                eligible_scores[rid] = float(external_scores[rid])
            else:
                eligible_scores[rid] = -deviations[rid]

        active_weights = self.normalize_reliability_scores(eligible_scores)
        if active_weights:
            weighted_peel = _quant(
                sum(active_weights[rid] * roller_means[rid] for rid in active_weights)
            )
        else:
            weighted_peel = cohort_median

        denom_base = max(abs(self._baseline_peel), 1e-6)
        drift_score = _quant(abs(weighted_peel - self._baseline_peel) / denom_base)
        alert_triggered = (
            drift_score >= self._config.drift_alert_threshold
            or len(batch_quarantined) > 0
        )

        reports = tuple(
            RollerHealthReport(
                roller_id=rid,
                sample_count=roller_counts[rid],
                mean_peel_n_mm=roller_means[rid],
                robust_deviation=deviations[rid],
                reliability_weight=active_weights.get(rid, 0.0),
                quarantined=rid in batch_quarantined,
            )
            for rid in sorted_rollers
        )

        self._eval_count += 1
        self._last_drift_score = drift_score
        return DriftGateDecision(
            recipe_version=self._recipe_version,
            cohort_median_peel=cohort_median,
            weighted_cohort_peel=weighted_peel,
            drift_score=drift_score,
            alert_triggered=alert_triggered,
            quarantined_rollers=tuple(sorted(self._quarantined)),
            active_weights=active_weights,
            roller_reports=reports,
        )

    def export_snapshot(self) -> DriftSnapshot:
        """Export drift fence state for durable version snapshots."""
        return DriftSnapshot(
            recipe_version=self._recipe_version,
            baseline_peel_n_mm=self._baseline_peel,
            eval_count=self._eval_count,
            quarantined_rollers=tuple(sorted(self._quarantined)),
            last_drift_score=self._last_drift_score,
        )

    def restore_snapshot(self, snapshot: DriftSnapshot) -> None:
        """Restore quarantined roller set and baseline upon version rollback."""
        self._recipe_version = snapshot.recipe_version
        self._baseline_peel = float(snapshot.baseline_peel_n_mm)
        self._eval_count = snapshot.eval_count
        self._quarantined = set(snapshot.quarantined_rollers)
        self._last_drift_score = float(snapshot.last_drift_score)

    def reset_for_version(
        self,
        new_version: int,
        baseline_peel_n_mm: float | None = None,
    ) -> DriftSnapshot:
        """Clear quarantine state and counters for a new recipe version."""
        self._recipe_version = new_version
        if baseline_peel_n_mm is not None:
            self._baseline_peel = float(baseline_peel_n_mm)
        self._eval_count = 0
        self._quarantined.clear()
        self._last_drift_score = 0.0
        return self.export_snapshot()
