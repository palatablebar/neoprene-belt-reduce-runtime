"""Contracts for the bounded calibration trial gate and ramp/hold verdict."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GateCheck:
    """Single deterministic pass/fail gate with machine-readable evidence."""

    name: str
    passed: bool
    critical: bool
    detail: str

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "passed": self.passed,
            "critical": self.critical,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class VersionQuality:
    """Comparable quality telemetry for one calibration version over the same raw data."""

    recipe_version: int
    accepted_count: int
    rejected_count: int
    weighted_mean_peel: float
    drift_score: float
    alert_triggered: bool
    quarantined_rollers: tuple[str, ...]
    digest_hash: str

    def to_dict(self) -> dict[str, object]:
        return {
            "recipe_version": self.recipe_version,
            "accepted_count": self.accepted_count,
            "rejected_count": self.rejected_count,
            "weighted_mean_peel": self.weighted_mean_peel,
            "drift_score": self.drift_score,
            "alert_triggered": self.alert_triggered,
            "quarantined_rollers": list(self.quarantined_rollers),
            "digest_hash": self.digest_hash,
        }


@dataclass(frozen=True)
class ResourceBudget:
    """Observed time and memory usage measured against the pre-change budget."""

    items: int
    elapsed_ms: float
    peak_memory_kib: float
    baseline_peak_memory_kib: float
    memory_budget_kib: float
    within_memory_budget: bool
    items_per_sec: float

    def to_dict(self) -> dict[str, object]:
        return {
            "items": self.items,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "peak_memory_kib": round(self.peak_memory_kib, 3),
            "baseline_peak_memory_kib": round(self.baseline_peak_memory_kib, 3),
            "memory_budget_kib": self.memory_budget_kib,
            "within_memory_budget": self.within_memory_budget,
            "items_per_sec": round(self.items_per_sec, 2),
        }


@dataclass(frozen=True)
class TrialGateReport:
    """Full evidence package backing the ramp (go) versus hold (fall-back) decision."""

    verdict: str
    decision_label_zh: str
    selected_recipe_version: int
    incumbent_version: int
    candidate_version: int
    gates: tuple[GateCheck, ...]
    incumbent_quality: VersionQuality
    candidate_quality: VersionQuality
    resource_budget: ResourceBudget
    rationale: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "verdict": self.verdict,
            "decision_label_zh": self.decision_label_zh,
            "selected_recipe_version": self.selected_recipe_version,
            "incumbent_version": self.incumbent_version,
            "candidate_version": self.candidate_version,
            "all_gates_passed": all(g.passed for g in self.gates),
            "critical_failures": [g.name for g in self.gates if g.critical and not g.passed],
            "gates": [g.to_dict() for g in self.gates],
            "incumbent_quality": self.incumbent_quality.to_dict(),
            "candidate_quality": self.candidate_quality.to_dict(),
            "resource_budget": self.resource_budget.to_dict(),
            "rationale": list(self.rationale),
        }
