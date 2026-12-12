"""Contracts for roller delamination drift monitoring and version fencing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping


class DriftVersionMismatchError(ValueError):
    """Raised when drift evaluation receives a digest from a mismatched recipe version."""


@dataclass(frozen=True)
class DriftFenceConfig:
    """Thresholds for delamination drift alerts and outlier roller quarantine."""

    quarantine_z_limit: float = 3.5
    drift_alert_threshold: float = 0.65
    baseline_peel_n_mm: float = 18.0
    temperature: float = 1.0
    min_robust_scale: float = 0.25


@dataclass(frozen=True)
class RollerHealthReport:
    """Per-roller delamination statistics and quarantine status."""

    roller_id: str
    sample_count: int
    mean_peel_n_mm: float
    robust_deviation: float
    reliability_weight: float
    quarantined: bool


@dataclass(frozen=True)
class DriftGateDecision:
    """Cohort-level delamination gate verdict across calender rollers."""

    recipe_version: int
    cohort_median_peel: float
    weighted_cohort_peel: float
    drift_score: float
    alert_triggered: bool
    quarantined_rollers: tuple[str, ...]
    active_weights: dict[str, float]
    roller_reports: tuple[RollerHealthReport, ...]


@dataclass(frozen=True)
class DriftSnapshot:
    """Serializable drift fence state bound to a recipe version."""

    recipe_version: int
    baseline_peel_n_mm: float
    eval_count: int
    quarantined_rollers: tuple[str, ...]
    last_drift_score: float

    def to_dict(self) -> dict[str, object]:
        return {
            "recipe_version": self.recipe_version,
            "baseline_peel_n_mm": self.baseline_peel_n_mm,
            "eval_count": self.eval_count,
            "quarantined_rollers": list(self.quarantined_rollers),
            "last_drift_score": self.last_drift_score,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> DriftSnapshot:
        raw_q = data["quarantined_rollers"]
        assert isinstance(raw_q, list)
        return cls(
            recipe_version=int(data["recipe_version"]),
            baseline_peel_n_mm=float(data["baseline_peel_n_mm"]),
            eval_count=int(data["eval_count"]),
            quarantined_rollers=tuple(str(r) for r in raw_q),
            last_drift_score=float(data["last_drift_score"]),
        )
