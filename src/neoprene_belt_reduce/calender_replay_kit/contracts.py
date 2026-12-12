"""Contracts for parity audits, fault replay scenarios, and streaming benchmarks."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModeOutcome:
    """Deterministic output fingerprint for one execution partitioning mode."""

    mode: str
    accepted_count: int
    digest_hash: str
    weighted_mean_peel: float
    weights: tuple[float, float, float, float]
    bias: float
    drift_score: float
    channel_means: dict[str, float]
    channel_stds: dict[str, float]

    def to_dict(self) -> dict[str, object]:
        return {
            "mode": self.mode,
            "accepted_count": self.accepted_count,
            "digest_hash": self.digest_hash,
            "weighted_mean_peel": self.weighted_mean_peel,
            "weights": list(self.weights),
            "bias": self.bias,
            "drift_score": self.drift_score,
            "channel_means": dict(self.channel_means),
            "channel_stds": dict(self.channel_stds),
        }


@dataclass(frozen=True)
class SixModeParityReport:
    """Comparison across single, micro, full, shuffled, sharded, and padded modes."""

    all_equal: bool
    reference_mode: str
    reference_digest_hash: str
    mismatches: tuple[str, ...]
    modes: dict[str, ModeOutcome]

    def to_dict(self) -> dict[str, object]:
        return {
            "all_equal": self.all_equal,
            "reference_mode": self.reference_mode,
            "reference_digest_hash": self.reference_digest_hash,
            "mismatches": list(self.mismatches),
            "modes": {k: v.to_dict() for k, v in sorted(self.modes.items())},
        }


@dataclass(frozen=True)
class FaultScenarioResult:
    """Pass/fail evidence for a single fault-injection replay scenario."""

    name: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class FaultReplayReport:
    """Aggregate report for parity, idempotency, retraction, rollback, and quarantine."""

    all_passed: bool
    scenarios: tuple[FaultScenarioResult, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "all_passed": self.all_passed,
            "scenarios": [
                {"name": s.name, "passed": s.passed, "detail": s.detail}
                for s in self.scenarios
            ],
        }


@dataclass(frozen=True)
class BenchmarkReport:
    """Throughput, P95 latency, and tracemalloc peak memory telemetry."""

    items: int
    batches: int
    total_ms: float
    items_per_sec: float
    p95_latency_ms: float
    peak_memory_kib: float
    final_digest_hash: str

    def to_dict(self) -> dict[str, object]:
        return {
            "items": self.items,
            "batches": self.batches,
            "total_ms": self.total_ms,
            "items_per_sec": self.items_per_sec,
            "p95_latency_ms": self.p95_latency_ms,
            "peak_memory_kib": self.peak_memory_kib,
            "final_digest_hash": self.final_digest_hash,
        }
